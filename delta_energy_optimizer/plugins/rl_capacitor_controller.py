# -*- coding: utf-8 -*-
"""
RL Capacitor Controller Plugin
=======================================
Deep Q-Network (DQN) agent that learns optimal capacitor bank switching
strategies through reinforcement learning.

Details
-------
No published research applies RL to power-factor correction via capacitor
bank switching.  This plugin defines:

- **CapacitorSwitchingEnv**: a self-contained RL environment (no OpenAI Gym
  dependency) where each *episode* is a 24-hour factory day.
- **DQNAgent**: a 3-layer MLP Q-network with epsilon-greedy exploration,
  experience replay, and a target network.

The trained policy is compared against the static rule-based approach from
the ``PowerFactorOptimizer`` plugin to quantify improvement.
"""

from __future__ import annotations

import math
import random
from collections import deque
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from delta_energy_optimizer.core.plugin_base import PluginBase
from delta_energy_optimizer.utils.logging import Logger

# ── PyTorch imports (lazy) ──────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ═════════════════════════════════════════════════════════════════════════════
#  RL Environment
# ═════════════════════════════════════════════════════════════════════════════

class CapacitorSwitchingEnv:
    """
    Custom RL environment for capacitor bank switching.

    State  : [ActivePower_kW, PowerFactor, Hour, IsWeekend,
              RenewablePenetration, CurrentCapStep_kVAR]
    Actions: {0: no-op, 1: +50kVAR, 2: +100kVAR, 3: -50kVAR, 4: -100kVAR}
    Reward : PF_improvement - switching_cost - overcorrection_penalty
    Episode: one full 24-hour day
    """

    ACTION_DELTAS = {0: 0, 1: 50, 2: 100, 3: -50, 4: -100}
    N_ACTIONS = 5

    def __init__(self, DayData: pd.DataFrame, TargetPF: float = 0.98,
                 CapStep: float = 50.0, MaxCap: float = 500.0):
        self.DayData = DayData.reset_index(drop=True)
        self.TargetPF = TargetPF
        self.CapStep = CapStep
        self.MaxCap = MaxCap
        self.StepIdx = 0
        self.CurrentCap = 0.0  # kVAR currently deployed

    @property
    def StateSize(self) -> int:
        return 6

    def Reset(self) -> np.ndarray:
        self.StepIdx = 0
        self.CurrentCap = 0.0
        return self._GetState()

    def _GetState(self) -> np.ndarray:
        Row = self.DayData.iloc[self.StepIdx]
        RenPen = Row.get("RenewablePenetration", 0.0)
        Hour = Row["Timestamp"].hour if hasattr(Row["Timestamp"], "hour") else 0
        IsWeekend = 1.0 if (hasattr(Row["Timestamp"], "weekday") and
                            Row["Timestamp"].weekday() >= 5) else 0.0
        return np.array([
            Row["ActivePower_kW"] / 1000.0,   # normalise
            Row["PowerFactor"],
            Hour / 24.0,
            IsWeekend,
            RenPen,
            self.CurrentCap / self.MaxCap,
        ], dtype=np.float32)

    def Step(self, Action: int) -> Tuple[np.ndarray, float, bool]:
        """Execute one time-step.  Returns (next_state, reward, done)."""
        Delta = self.ACTION_DELTAS[Action]
        OldCap = self.CurrentCap
        self.CurrentCap = np.clip(self.CurrentCap + Delta, 0, self.MaxCap)

        Row = self.DayData.iloc[self.StepIdx]
        ActivePower = Row["ActivePower_kW"]
        OrigPF = Row["PowerFactor"]

        # ── Calculate corrected PF ──────────────────────────────────────
        if OrigPF >= 1.0:
            CorrectedPF = 1.0
        else:
            ThetaOrig = math.acos(min(OrigPF, 0.9999))
            OrigQ = ActivePower * math.tan(ThetaOrig)
            NewQ = max(0.0, OrigQ - self.CurrentCap)
            NewS = math.sqrt(ActivePower**2 + NewQ**2)
            CorrectedPF = min(ActivePower / max(NewS, 1e-6), 1.0)

        # ── Reward calculation ──────────────────────────────────────────
        PFImprovement = (CorrectedPF - OrigPF) * 10.0  # scale up

        # Penalty for switching (wear on contactors)
        SwitchPenalty = 0.1 if Delta != 0 else 0.0

        # Penalty for overcorrection (leading PF)
        OverPenalty = 0.0
        if CorrectedPF > self.TargetPF + 0.01:
            OverPenalty = (CorrectedPF - self.TargetPF) * 5.0

        # Bonus for being close to target
        TargetBonus = 0.0
        if abs(CorrectedPF - self.TargetPF) < 0.02:
            TargetBonus = 1.0

        Reward = PFImprovement - SwitchPenalty - OverPenalty + TargetBonus

        # ── Advance step ────────────────────────────────────────────────
        self.StepIdx += 1
        Done = self.StepIdx >= len(self.DayData)

        NextState = self._GetState() if not Done else np.zeros(self.StateSize, dtype=np.float32)
        return NextState, Reward, Done


# ═════════════════════════════════════════════════════════════════════════════
#  DQN Agent
# ═════════════════════════════════════════════════════════════════════════════

class _QNetwork(nn.Module):
    """Simple 3-layer MLP Q-network."""

    def __init__(self, StateSize: int, ActionSize: int, Hidden: int = 128):
        super().__init__()
        self.Net = nn.Sequential(
            nn.Linear(StateSize, Hidden),
            nn.ReLU(),
            nn.Linear(Hidden, Hidden),
            nn.ReLU(),
            nn.Linear(Hidden, ActionSize),
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.Net(X)


class DQNAgent:
    """
    Deep Q-Network agent with experience replay and target network.
    """

    def __init__(self, StateSize: int, ActionSize: int,
                 Gamma: float = 0.99,
                 EpsilonStart: float = 1.0,
                 EpsilonEnd: float = 0.05,
                 EpsilonDecay: float = 0.995,
                 LR: float = 0.001,
                 BufferSize: int = 10000,
                 BatchSize: int = 64):
        self.StateSize = StateSize
        self.ActionSize = ActionSize
        self.Gamma = Gamma
        self.Epsilon = EpsilonStart
        self.EpsilonEnd = EpsilonEnd
        self.EpsilonDecay = EpsilonDecay
        self.BatchSize = BatchSize

        self.QNet = _QNetwork(StateSize, ActionSize)
        self.TargetNet = _QNetwork(StateSize, ActionSize)
        self.TargetNet.load_state_dict(self.QNet.state_dict())

        self.Optimizer = optim.Adam(self.QNet.parameters(), lr=LR)
        self.Criterion = nn.MSELoss()
        self.ReplayBuffer: deque = deque(maxlen=BufferSize)

    def SelectAction(self, State: np.ndarray) -> int:
        """Epsilon-greedy action selection."""
        if random.random() < self.Epsilon:
            return random.randrange(self.ActionSize)
        with torch.no_grad():
            QVals = self.QNet(torch.tensor(State, dtype=torch.float32).unsqueeze(0))
            return int(QVals.argmax(dim=1).item())

    def Store(self, State, Action, Reward, NextState, Done):
        self.ReplayBuffer.append((State, Action, Reward, NextState, Done))

    def Train(self) -> float:
        """Sample a mini-batch and update the Q-network. Returns loss."""
        if len(self.ReplayBuffer) < self.BatchSize:
            return 0.0

        Batch = random.sample(self.ReplayBuffer, self.BatchSize)
        States, Actions, Rewards, NextStates, Dones = zip(*Batch)

        States = torch.tensor(np.array(States), dtype=torch.float32)
        Actions = torch.tensor(Actions, dtype=torch.long).unsqueeze(1)
        Rewards = torch.tensor(Rewards, dtype=torch.float32)
        NextStates = torch.tensor(np.array(NextStates), dtype=torch.float32)
        Dones = torch.tensor(Dones, dtype=torch.float32)

        # Current Q values
        QCurrent = self.QNet(States).gather(1, Actions).squeeze(1)

        # Target Q values
        with torch.no_grad():
            QNext = self.TargetNet(NextStates).max(dim=1)[0]
            QTarget = Rewards + self.Gamma * QNext * (1 - Dones)

        Loss = self.Criterion(QCurrent, QTarget)
        self.Optimizer.zero_grad()
        Loss.backward()
        self.Optimizer.step()

        return Loss.item()

    def UpdateTarget(self):
        """Copy weights from Q-network to target network."""
        self.TargetNet.load_state_dict(self.QNet.state_dict())

    def DecayEpsilon(self):
        self.Epsilon = max(self.EpsilonEnd, self.Epsilon * self.EpsilonDecay)


# ═════════════════════════════════════════════════════════════════════════════
#  Static baseline for comparison
# ═════════════════════════════════════════════════════════════════════════════

def _StaticPolicyEvaluate(DayData: pd.DataFrame, TargetPF: float) -> Dict[str, float]:
    """Evaluate the static rule-based PFC (always set cap for target PF)."""
    PFs = []
    TotalSwitches = 0
    for _, Row in DayData.iterrows():
        PF = Row["PowerFactor"]
        AP = Row["ActivePower_kW"]
        if PF < TargetPF:
            Theta = math.acos(min(PF, 0.9999))
            ThetaT = math.acos(TargetPF)
            Q = AP * (math.tan(Theta) - math.tan(ThetaT))
            NewS = math.sqrt(AP**2 + (AP * math.tan(ThetaT))**2)
            NewPF = min(AP / max(NewS, 1e-6), 1.0)
            PFs.append(NewPF)
            TotalSwitches += 1
        else:
            PFs.append(PF)
    return {
        "AvgPF": np.mean(PFs),
        "MinPF": np.min(PFs),
        "Switches": TotalSwitches,
    }


# ═════════════════════════════════════════════════════════════════════════════
#  Plugin
# ═════════════════════════════════════════════════════════════════════════════

class RLCapacitorControllerPlugin(PluginBase):
    """
    Pipeline plugin: RL-based capacitor bank switching controller.

    Trains a DQN agent over multiple simulated days to learn optimal
    capacitor switching strategies, then compares against the static baseline.
    """

    _Log = Logger(Prefix="RL")

    @property
    def Name(self) -> str:
        return "RLCapacitorController"

    @property
    def Version(self) -> str:
        return "1.0.0"

    @property
    def Description(self) -> str:
        return "DQN-based RL agent for adaptive capacitor switching"

    def Validate(self, Context: Dict[str, Any]) -> bool:
        if not HAS_TORCH:
            self._Log.Info("PyTorch not installed — skipping RL controller.")
            return True
        return "PowerData" in Context and "OptimizedData" in Context

    def Execute(self, Context: Dict[str, Any]) -> Dict[str, Any]:
        if not HAS_TORCH:
            self._Log.Info("Skipped (PyTorch unavailable).")
            self._Log.Blank()
            return Context

        Config = Context["Config"]
        TargetPF = Config.TargetPowerFactor
        PowerData = Context["PowerData"]

        RLCfg = getattr(Config, "RLController", None)
        Episodes   = getattr(RLCfg, "Episodes", 200) if RLCfg else 200
        Gamma      = getattr(RLCfg, "Gamma", 0.99) if RLCfg else 0.99
        EpsStart   = getattr(RLCfg, "EpsilonStart", 1.0) if RLCfg else 1.0
        EpsEnd     = getattr(RLCfg, "EpsilonEnd", 0.05) if RLCfg else 0.05
        EpsDecay   = getattr(RLCfg, "EpsilonDecay", 0.995) if RLCfg else 0.995
        LR         = getattr(RLCfg, "LearningRate", 0.001) if RLCfg else 0.001
        BufferSize = getattr(RLCfg, "ReplayBufferSize", 10000) if RLCfg else 10000
        BatchSize  = getattr(RLCfg, "BatchSize", 64) if RLCfg else 64
        CapStep    = getattr(RLCfg, "CapacitorStep_kVAR", 50) if RLCfg else 50
        MaxCap     = getattr(RLCfg, "MaxCapacitor_kVAR", 500) if RLCfg else 500

        # ── Prepare daily episodes from data ────────────────────────────
        PowerData = PowerData.copy()
        PowerData["_Day"] = PowerData["Timestamp"].dt.date
        Days = [Group for _, Group in PowerData.groupby("_Day") if len(Group) >= 12]

        if len(Days) < 3:
            self._Log.Info("Not enough complete days for RL training. Skipped.")
            self._Log.Blank()
            return Context

        # ── Create agent ────────────────────────────────────────────────
        StateSize = CapacitorSwitchingEnv.N_ACTIONS + 1  # 6 from env
        StateSize = 6  # fixed by env
        Agent = DQNAgent(
            StateSize=StateSize,
            ActionSize=CapacitorSwitchingEnv.N_ACTIONS,
            Gamma=Gamma, EpsilonStart=EpsStart, EpsilonEnd=EpsEnd,
            EpsilonDecay=EpsDecay, LR=LR, BufferSize=BufferSize,
            BatchSize=BatchSize,
        )

        # ── Training loop ───────────────────────────────────────────────
        self._Log.Info(f"Training DQN agent ({Episodes} episodes)...")
        EpisodeRewards: List[float] = []
        EpisodePFs: List[float] = []

        for Ep in range(Episodes):
            # Pick a random day
            DayData = Days[Ep % len(Days)]
            Env = CapacitorSwitchingEnv(DayData, TargetPF, CapStep, MaxCap)
            State = Env.Reset()
            TotalReward = 0.0
            PFAccum = []

            while True:
                Action = Agent.SelectAction(State)
                NextState, Reward, Done = Env.Step(Action)
                Agent.Store(State, Action, Reward, NextState, Done)
                Agent.Train()
                State = NextState
                TotalReward += Reward

                # Track PF achieved
                if Env.StepIdx < len(Env.DayData):
                    PFAccum.append(Env.DayData.iloc[Env.StepIdx - 1]["PowerFactor"])

                if Done:
                    break

            Agent.DecayEpsilon()
            if Ep % 10 == 0:
                Agent.UpdateTarget()

            EpisodeRewards.append(TotalReward)
            EpisodePFs.append(np.mean(PFAccum) if PFAccum else 0.0)

            if (Ep + 1) % 50 == 0:
                AvgR = np.mean(EpisodeRewards[-50:])
                self._Log.Detail(
                    f"Episode {Ep+1:4d}/{Episodes} | "
                    f"Avg Reward: {AvgR:7.2f} | ε: {Agent.Epsilon:.3f}"
                )

        # ── Evaluate learned policy ─────────────────────────────────────
        self._Log.Info("Evaluating learned policy vs static baseline...")
        Agent.Epsilon = 0.0  # greedy
        EvalDay = Days[-1]  # evaluate on last day

        # RL policy evaluation
        Env = CapacitorSwitchingEnv(EvalDay, TargetPF, CapStep, MaxCap)
        State = Env.Reset()
        RLPFs = []
        RLActions = []
        while True:
            Action = Agent.SelectAction(State)
            RLActions.append(Action)
            NextState, _, Done = Env.Step(Action)
            # Calculate achieved PF
            Row = Env.DayData.iloc[Env.StepIdx - 1]
            AP = Row["ActivePower_kW"]
            OrigPF = Row["PowerFactor"]
            if OrigPF < 1.0:
                ThetaO = math.acos(min(OrigPF, 0.9999))
                OrigQ = AP * math.tan(ThetaO)
                NewQ = max(0.0, OrigQ - Env.CurrentCap)
                NewS = math.sqrt(AP**2 + NewQ**2)
                AchievedPF = min(AP / max(NewS, 1e-6), 1.0)
            else:
                AchievedPF = 1.0
            RLPFs.append(AchievedPF)
            State = NextState
            if Done:
                break

        # Static policy evaluation
        StaticResult = _StaticPolicyEvaluate(EvalDay, TargetPF)
        RLSwitches = sum(1 for a in RLActions if a != 0)

        # ── Results ─────────────────────────────────────────────────────
        RLAvgPF = np.mean(RLPFs)
        RLMinPF = np.min(RLPFs)

        self._Log.Blank()
        self._Log.Info("RL vs Static Comparison:")
        print(f"     {'Metric':30s} | {'RL Agent':>10s} | {'Static':>10s}")
        print(f"     {'-'*30}-+-{'-'*10}-+-{'-'*10}")
        print(f"     {'Average PF Achieved':30s} | {RLAvgPF:10.4f} | {StaticResult['AvgPF']:10.4f}")
        print(f"     {'Minimum PF':30s} | {RLMinPF:10.4f} | {StaticResult['MinPF']:10.4f}")
        print(f"     {'Switching Operations':30s} | {RLSwitches:10d} | {StaticResult['Switches']:10d}")
        self._Log.Blank()

        # ── Store in context ────────────────────────────────────────────
        Context["RLResults"] = {
            "EpisodeRewards": EpisodeRewards,
            "EpisodePFs": EpisodePFs,
            "EvalRLPFs": RLPFs,
            "EvalRLActions": RLActions,
        }
        Context["RLvsStatic"] = pd.DataFrame({
            "Metric": ["Average PF", "Minimum PF", "Switching Ops", "Target PF"],
            "RL_Agent": [f"{RLAvgPF:.4f}", f"{RLMinPF:.4f}", str(RLSwitches), f"{TargetPF}"],
            "Static_Rule": [f"{StaticResult['AvgPF']:.4f}", f"{StaticResult['MinPF']:.4f}",
                            str(StaticResult['Switches']), f"{TargetPF}"],
        })

        return Context


# ── Module-level registration list ──────────────────────────────────────────
PLUGINS = [RLCapacitorControllerPlugin()]

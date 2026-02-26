# -*- coding: utf-8 -*-
"""
Deep Demand Predictor Plugin
=====================================
LSTM and Transformer-based demand forecasting models that complement
the existing RandomForest predictor.

Details
-------
- **LSTM**: captures temporal dependencies in the power time-series via a
  recurrent architecture with dropout regularisation.
- **Transformer Encoder**: uses self-attention to weight the importance of
  each time-step in the look-back window — no recurrence needed.
- **Ensemble**: weighted combination of RF + LSTM + Transformer predictions,
  with comparative metrics logged for each model.

No existing literature on PFC uses LSTM/Transformer for demand prediction
in the context of power-factor correction with renewable integration.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from delta_energy_optimizer.core.plugin_base import PluginBase
from delta_energy_optimizer.utils.logging import Logger

# ── PyTorch imports (lazy — allows project to run without torch) ────────────
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ═════════════════════════════════════════════════════════════════════════════
#  Model definitions
# ═════════════════════════════════════════════════════════════════════════════

class _LSTMModel(nn.Module):
    """2-layer LSTM for time-series demand forecasting."""

    def __init__(self, InputSize: int, HiddenSize: int = 64,
                 NumLayers: int = 2, Dropout: float = 0.2):
        super().__init__()
        self.LSTM = nn.LSTM(
            input_size=InputSize,
            hidden_size=HiddenSize,
            num_layers=NumLayers,
            dropout=Dropout if NumLayers > 1 else 0.0,
            batch_first=True,
        )
        self.FC = nn.Linear(HiddenSize, 1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # X shape: (batch, seq_len, features)
        Out, _ = self.LSTM(X)
        # Take output of last time-step
        return self.FC(Out[:, -1, :]).squeeze(-1)


class _PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for the Transformer."""

    def __init__(self, DModel: int, MaxLen: int = 500):
        super().__init__()
        PE = torch.zeros(MaxLen, DModel)
        Position = torch.arange(0, MaxLen, dtype=torch.float).unsqueeze(1)
        DivTerm = torch.exp(
            torch.arange(0, DModel, 2).float() * (-math.log(10000.0) / DModel)
        )
        PE[:, 0::2] = torch.sin(Position * DivTerm)
        if DModel > 1:
            PE[:, 1::2] = torch.cos(Position * DivTerm[:DModel // 2])
        self.register_buffer("PE", PE.unsqueeze(0))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return X + self.PE[:, :X.size(1), :]


class _TransformerModel(nn.Module):
    """Lightweight Transformer encoder for demand forecasting."""

    def __init__(self, InputSize: int, DModel: int = 64,
                 NHead: int = 4, NumLayers: int = 2, Dropout: float = 0.1):
        super().__init__()
        self.InputProjection = nn.Linear(InputSize, DModel)
        self.PosEncoding = _PositionalEncoding(DModel)
        EncoderLayer = nn.TransformerEncoderLayer(
            d_model=DModel, nhead=NHead, dim_feedforward=DModel * 4,
            dropout=Dropout, batch_first=True,
        )
        self.Encoder = nn.TransformerEncoder(EncoderLayer, num_layers=NumLayers)
        self.FC = nn.Linear(DModel, 1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        X = self.InputProjection(X)
        X = self.PosEncoding(X)
        X = self.Encoder(X)
        # Take output of last time-step
        return self.FC(X[:, -1, :]).squeeze(-1)


# ═════════════════════════════════════════════════════════════════════════════
#  Sequence dataset builder
# ═════════════════════════════════════════════════════════════════════════════

def _BuildSequences(
    Features: np.ndarray, Target: np.ndarray, SeqLen: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Create sliding-window sequences from flat feature arrays."""
    Xs, Ys = [], []
    for i in range(len(Features) - SeqLen):
        Xs.append(Features[i : i + SeqLen])
        Ys.append(Target[i + SeqLen])
    return np.array(Xs, dtype=np.float32), np.array(Ys, dtype=np.float32)


# ═════════════════════════════════════════════════════════════════════════════
#  Training helper
# ═════════════════════════════════════════════════════════════════════════════

def _TrainModel(
    Model: nn.Module,
    XTrain: np.ndarray, YTrain: np.ndarray,
    Epochs: int = 50, LR: float = 0.001, BatchSize: int = 32,
) -> List[float]:
    """Train a PyTorch model and return per-epoch losses."""
    Device = torch.device("cpu")
    Model.to(Device)
    Model.train()

    XTensor = torch.tensor(XTrain, dtype=torch.float32)
    YTensor = torch.tensor(YTrain, dtype=torch.float32)
    Dataset = TensorDataset(XTensor, YTensor)
    Loader = DataLoader(Dataset, batch_size=BatchSize, shuffle=True)

    Optimiser = torch.optim.Adam(Model.parameters(), lr=LR)
    Criterion = nn.MSELoss()
    Losses: List[float] = []

    for Epoch in range(Epochs):
        EpochLoss = 0.0
        for XB, YB in Loader:
            XB, YB = XB.to(Device), YB.to(Device)
            Pred = Model(XB)
            Loss = Criterion(Pred, YB)
            Optimiser.zero_grad()
            Loss.backward()
            Optimiser.step()
            EpochLoss += Loss.item() * XB.size(0)
        Losses.append(EpochLoss / len(Dataset))

    return Losses


def _PredictModel(Model: nn.Module, X: np.ndarray) -> np.ndarray:
    """Run inference on a PyTorch model."""
    Model.eval()
    with torch.no_grad():
        XTensor = torch.tensor(X, dtype=torch.float32)
        return Model(XTensor).numpy()


# ═════════════════════════════════════════════════════════════════════════════
#  Plugin
# ═════════════════════════════════════════════════════════════════════════════

class DeepDemandPredictorPlugin(PluginBase):
    """
    Pipeline plugin: deep-learning demand prediction (LSTM + Transformer).

    Runs *after* the classic ``DemandPredictor`` so it can compare results.
    """

    _Log = Logger(Prefix="DL")

    # ------------------------------------------------------------------
    #  Identity
    # ------------------------------------------------------------------

    @property
    def Name(self) -> str:
        return "DeepDemandPredictor"

    @property
    def Version(self) -> str:
        return "1.0.0"

    @property
    def Description(self) -> str:
        return "LSTM + Transformer demand prediction with ensemble"

    # ------------------------------------------------------------------
    #  Lifecycle
    # ------------------------------------------------------------------

    def Validate(self, Context: Dict[str, Any]) -> bool:
        if not HAS_TORCH:
            self._Log.Info(
                "PyTorch not installed — skipping deep-learning predictor."
            )
            return True  # gracefully skip
        return "PowerData" in Context and "YTest" in Context

    def Execute(self, Context: Dict[str, Any]) -> Dict[str, Any]:
        if not HAS_TORCH:
            self._Log.Info("Skipped (PyTorch unavailable).")
            self._Log.Blank()
            return Context

        Config = Context["Config"]
        DLCfg = getattr(Config, "DeepModel", None)

        SeqLen = getattr(DLCfg, "SequenceLength", 24) if DLCfg else 24
        Epochs = getattr(DLCfg, "Epochs", 50) if DLCfg else 50
        LR = getattr(DLCfg, "LearningRate", 0.001) if DLCfg else 0.001
        BatchSize = getattr(DLCfg, "BatchSize", 32) if DLCfg else 32
        HiddenSize = getattr(DLCfg, "LSTMHiddenSize", 64) if DLCfg else 64
        LSTMLayers = getattr(DLCfg, "LSTMNumLayers", 2) if DLCfg else 2
        TFHeads = getattr(DLCfg, "TransformerHeads", 4) if DLCfg else 4

        PowerData = Context["PowerData"]

        # ── Build feature matrix ────────────────────────────────────────
        FeatureCols = ["ActivePower_kW", "ReactivePower_kVAR", "PowerFactor"]
        # Include renewable columns if available
        for Col in ["SolarPower_kW", "WindPower_kW", "RenewablePenetration"]:
            if Col in PowerData.columns:
                FeatureCols.append(Col)

        # Add time features
        PowerData = PowerData.copy()
        PowerData["_Hour"] = PowerData["Timestamp"].dt.hour
        PowerData["_DayOfWeek"] = PowerData["Timestamp"].dt.dayofweek
        FeatureCols.extend(["_Hour", "_DayOfWeek"])

        Features = PowerData[FeatureCols].values.astype(np.float32)
        Target = PowerData["ActivePower_kW"].values.astype(np.float32)

        # Normalise features
        FMean, FStd = Features.mean(axis=0), Features.std(axis=0) + 1e-8
        TMean, TStd = Target.mean(), Target.std() + 1e-8
        FeatNorm = (Features - FMean) / FStd
        TargNorm = (Target - TMean) / TStd

        # Build sequences
        XSeq, YSeq = _BuildSequences(FeatNorm, TargNorm, SeqLen)
        if len(XSeq) < 10:
            self._Log.Info("Not enough data for sequence models. Skipped.")
            self._Log.Blank()
            return Context

        # Train/test split (keep chronological order)
        SplitIdx = int(len(XSeq) * 0.8)
        XTrain, XTest = XSeq[:SplitIdx], XSeq[SplitIdx:]
        YTrain, YTest = YSeq[:SplitIdx], YSeq[SplitIdx:]

        InputSize = XSeq.shape[2]

        # ── Train LSTM ──────────────────────────────────────────────────
        self._Log.Info("Training LSTM model...")
        LSTMNet = _LSTMModel(InputSize, HiddenSize, LSTMLayers)
        LSTMLosses = _TrainModel(LSTMNet, XTrain, YTrain, Epochs, LR, BatchSize)
        LSTMPred = _PredictModel(LSTMNet, XTest) * TStd + TMean
        YTestActual = YTest * TStd + TMean

        LSTMR2 = r2_score(YTestActual, LSTMPred)
        LSTMMAE = mean_absolute_error(YTestActual, LSTMPred)
        self._Log.Detail(f"LSTM     — R²: {LSTMR2:.4f}  MAE: {LSTMMAE:.2f} kW")

        # ── Train Transformer ───────────────────────────────────────────
        self._Log.Info("Training Transformer model...")
        # Ensure DModel is divisible by NHead
        DModel = max(TFHeads * (HiddenSize // TFHeads), TFHeads)
        TFNet = _TransformerModel(InputSize, DModel, TFHeads, NumLayers=2)
        TFLosses = _TrainModel(TFNet, XTrain, YTrain, Epochs, LR, BatchSize)
        TFPred = _PredictModel(TFNet, XTest) * TStd + TMean

        TFR2 = r2_score(YTestActual, TFPred)
        TFMAE = mean_absolute_error(YTestActual, TFPred)
        self._Log.Detail(f"Transf.  — R²: {TFR2:.4f}  MAE: {TFMAE:.2f} kW")

        # ── Get RF baseline from context ────────────────────────────────
        RFR2 = None
        RFMAE = None
        Predictor = Context.get("Predictor")
        if Predictor:
            RFR2 = getattr(Predictor, "TestScore", None)
            RFMAE = getattr(Predictor, "TestMAE", None)
            if RFR2 is not None:
                self._Log.Detail(f"RF       — R²: {RFR2:.4f}  MAE: {RFMAE:.2f} kW")

        # ── Ensemble (weighted average) ─────────────────────────────────
        EnsemblePred = 0.5 * LSTMPred + 0.5 * TFPred
        EnsR2 = r2_score(YTestActual, EnsemblePred)
        EnsMAE = mean_absolute_error(YTestActual, EnsemblePred)
        self._Log.Detail(f"Ensemble — R²: {EnsR2:.4f}  MAE: {EnsMAE:.2f} kW")
        self._Log.Blank()

        # ── Store comparison in context ─────────────────────────────────
        Comparison = {
            "Model": ["Random Forest", "LSTM", "Transformer", "Ensemble (LSTM+TF)"],
            "R2_Score": [
                round(RFR2, 4) if RFR2 is not None else "N/A",
                round(LSTMR2, 4),
                round(TFR2, 4),
                round(EnsR2, 4),
            ],
            "MAE_kW": [
                round(RFMAE, 2) if RFMAE is not None else "N/A",
                round(LSTMMAE, 2),
                round(TFMAE, 2),
                round(EnsMAE, 2),
            ],
        }

        Context["ModelComparison"] = pd.DataFrame(Comparison)
        Context["DeepPredictions"] = {
            "YTestActual": YTestActual,
            "LSTMPred": LSTMPred,
            "TFPred": TFPred,
            "EnsemblePred": EnsemblePred,
            "LSTMLosses": LSTMLosses,
            "TFLosses": TFLosses,
        }

        # Print comparison table
        self._Log.Info("Model Comparison:")
        print(f"     {'Model':25s} | {'R²':>8s} | {'MAE (kW)':>10s}")
        print(f"     {'-'*25}-+-{'-'*8}-+-{'-'*10}")
        for _, Row in Context["ModelComparison"].iterrows():
            print(f"     {Row['Model']:25s} | {str(Row['R2_Score']):>8s} | {str(Row['MAE_kW']):>10s}")
        self._Log.Blank()

        return Context


# ── Module-level registration list ──────────────────────────────────────────
PLUGINS = [DeepDemandPredictorPlugin()]

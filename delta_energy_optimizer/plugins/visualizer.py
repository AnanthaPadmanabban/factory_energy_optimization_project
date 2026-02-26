# -*- coding: utf-8 -*-
"""
Visualizer Plugin
=================
Generates matplotlib charts for demand prediction diagnostics,
power factor correction results, **model comparison**, **RL training**,
and **renewable energy generation**.
"""

from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score

from delta_energy_optimizer.core.plugin_base import PluginBase
from delta_energy_optimizer.utils.logging import Logger


def PlotDemandPrediction(YActual, YPredicted, SavePath: str) -> None:
    """Plot actual vs predicted demand with model accuracy visualization."""
    Fig, Axes = plt.subplots(1, 2, figsize=(16, 6))
    Fig.suptitle(
        "DemandPredictor — Active Power Forecasting",
        fontsize=16, fontweight="bold",
    )

    # ── Scatter: Actual vs Predicted ────────────────────────────────────
    Ax1 = Axes[0]
    Ax1.scatter(
        YActual, YPredicted, alpha=0.5, s=20, c="#0078D4", edgecolors="none"
    )
    MinVal = min(YActual.min(), YPredicted.min())
    MaxVal = max(YActual.max(), YPredicted.max())
    Ax1.plot(
        [MinVal, MaxVal], [MinVal, MaxVal], "r--", linewidth=2,
        label="Perfect Prediction",
    )
    Ax1.set_xlabel("Actual Active Power (kW)", fontsize=12)
    Ax1.set_ylabel("Predicted Active Power (kW)", fontsize=12)
    Ax1.set_title("Actual vs Predicted", fontsize=14)
    Ax1.legend(fontsize=11)
    Ax1.grid(True, alpha=0.3)

    R2 = r2_score(YActual, YPredicted)
    MAE = mean_absolute_error(YActual, YPredicted)
    Ax1.text(
        0.05, 0.92, f"R² = {R2:.4f}\nMAE = {MAE:.2f} kW",
        transform=Ax1.transAxes, fontsize=12,
        verticalalignment="top",
        bbox=dict(
            boxstyle="round,pad=0.4", facecolor="#E8F5E9", edgecolor="#4CAF50"
        ),
    )

    # ── Residuals Distribution ──────────────────────────────────────────
    Ax2 = Axes[1]
    Residuals = YActual - YPredicted
    Ax2.hist(Residuals, bins=40, color="#FF6B35", edgecolor="white", alpha=0.85)
    Ax2.axvline(x=0, color="black", linestyle="--", linewidth=1.5)
    Ax2.set_xlabel("Prediction Error (kW)", fontsize=12)
    Ax2.set_ylabel("Frequency", fontsize=12)
    Ax2.set_title("Residuals Distribution", fontsize=14)
    Ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    Fig.savefig(SavePath, dpi=150, bbox_inches="tight")


def PlotPowerFactorOptimization(
    OptimizedDf, TargetPowerFactor: float, SavePath: str
) -> None:
    """Plot power factor before and after correction."""
    Fig, Axes = plt.subplots(2, 2, figsize=(16, 10))
    Fig.suptitle(
        "Power Factor Correction — Capacitor Bank Optimization",
        fontsize=16, fontweight="bold",
    )

    SampleDf = OptimizedDf.head(200)

    # ── Power Factor Before vs After ────────────────────────────────────
    Ax1 = Axes[0, 0]
    Ax1.plot(
        SampleDf.index, SampleDf["CurrentPowerFactor"],
        color="#E53935", alpha=0.7, linewidth=1, label="Before Correction",
    )
    Ax1.axhline(
        y=TargetPowerFactor, color="#43A047", linestyle="--",
        linewidth=2, label=f"Target PF = {TargetPowerFactor}",
    )
    Ax1.fill_between(
        SampleDf.index, SampleDf["CurrentPowerFactor"], TargetPowerFactor,
        alpha=0.15, color="#E53935",
    )
    Ax1.set_ylabel("Power Factor", fontsize=12)
    Ax1.set_title("Power Factor: Before vs Target", fontsize=13)
    Ax1.legend(fontsize=10)
    Ax1.set_ylim(0.6, 1.05)
    Ax1.grid(True, alpha=0.3)

    # ── Capacitor Required ──────────────────────────────────────────────
    Ax2 = Axes[0, 1]
    Ax2.bar(
        SampleDf.index, SampleDf["CapacitorRequired_kVAR"],
        color="#1E88E5", alpha=0.7, width=1.0,
    )
    Ax2.set_ylabel("Capacitor Required (kVAR)", fontsize=12)
    Ax2.set_title("Capacitor Compensation per Interval", fontsize=13)
    Ax2.grid(True, alpha=0.3)

    # ── Apparent Power Saved ────────────────────────────────────────────
    Ax3 = Axes[1, 0]
    Ax3.fill_between(
        SampleDf.index, SampleDf["ApparentPowerSaved_kVA"],
        alpha=0.6, color="#FF8F00", label="kVA Saved",
    )
    Ax3.set_xlabel("Time Interval", fontsize=12)
    Ax3.set_ylabel("Apparent Power Saved (kVA)", fontsize=12)
    Ax3.set_title("Demand Reduction from PF Correction", fontsize=13)
    Ax3.legend(fontsize=10)
    Ax3.grid(True, alpha=0.3)

    # ── Demand Profile: Before vs After ─────────────────────────────────
    Ax4 = Axes[1, 1]
    Ax4.plot(
        SampleDf.index, SampleDf["CurrentApparentPower_kVA"],
        color="#E53935", alpha=0.7, linewidth=1, label="Before (kVA)",
    )
    Ax4.plot(
        SampleDf.index, SampleDf["NewApparentPower_kVA"],
        color="#43A047", alpha=0.7, linewidth=1, label="After  (kVA)",
    )
    Ax4.fill_between(
        SampleDf.index,
        SampleDf["CurrentApparentPower_kVA"],
        SampleDf["NewApparentPower_kVA"],
        alpha=0.15, color="#43A047",
    )
    Ax4.set_xlabel("Time Interval", fontsize=12)
    Ax4.set_ylabel("Apparent Power (kVA)", fontsize=12)
    Ax4.set_title("Apparent Power: Before vs After Correction", fontsize=13)
    Ax4.legend(fontsize=10)
    Ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    Fig.savefig(SavePath, dpi=150, bbox_inches="tight")


# ═════════════════════════════════════════════════════════════════════════════
#  NEW: Additional Visualization Functions
# ═════════════════════════════════════════════════════════════════════════════

def PlotModelComparison(ComparisonDf, DeepPredictions: dict, SavePath: str) -> None:
    """Bar chart comparing R² and MAE across RF, LSTM, Transformer, Ensemble."""
    Fig, Axes = plt.subplots(1, 3, figsize=(18, 5))
    Fig.suptitle(
        "Deep Learning Model Comparison",
        fontsize=16, fontweight="bold",
    )

    Models = ComparisonDf["Model"].tolist()
    Colors = ["#1E88E5", "#E53935", "#FF8F00", "#43A047"]

    # ── R² Comparison ───────────────────────────────────────────────────
    Ax1 = Axes[0]
    R2Values = []
    for v in ComparisonDf["R2_Score"]:
        R2Values.append(float(v) if v != "N/A" else 0.0)
    Bars = Ax1.bar(Models, R2Values, color=Colors, alpha=0.85, edgecolor="white")
    Ax1.set_ylabel("R² Score", fontsize=12)
    Ax1.set_title("R² Score Comparison", fontsize=13)
    Ax1.set_ylim(0, 1.05)
    Ax1.grid(True, alpha=0.3, axis="y")
    for Bar, Val in zip(Bars, R2Values):
        Ax1.text(Bar.get_x() + Bar.get_width()/2, Bar.get_height() + 0.02,
                 f"{Val:.3f}", ha="center", fontsize=10, fontweight="bold")
    Ax1.tick_params(axis="x", rotation=15)

    # ── MAE Comparison ──────────────────────────────────────────────────
    Ax2 = Axes[1]
    MAEValues = []
    for v in ComparisonDf["MAE_kW"]:
        MAEValues.append(float(v) if v != "N/A" else 0.0)
    Bars = Ax2.bar(Models, MAEValues, color=Colors, alpha=0.85, edgecolor="white")
    Ax2.set_ylabel("MAE (kW)", fontsize=12)
    Ax2.set_title("Mean Absolute Error Comparison", fontsize=13)
    Ax2.grid(True, alpha=0.3, axis="y")
    for Bar, Val in zip(Bars, MAEValues):
        Ax2.text(Bar.get_x() + Bar.get_width()/2, Bar.get_height() + 0.5,
                 f"{Val:.1f}", ha="center", fontsize=10, fontweight="bold")
    Ax2.tick_params(axis="x", rotation=15)

    # ── Training Loss Curves ────────────────────────────────────────────
    Ax3 = Axes[2]
    if "LSTMLosses" in DeepPredictions:
        Ax3.plot(DeepPredictions["LSTMLosses"], color="#E53935",
                 alpha=0.8, label="LSTM Loss")
    if "TFLosses" in DeepPredictions:
        Ax3.plot(DeepPredictions["TFLosses"], color="#FF8F00",
                 alpha=0.8, label="Transformer Loss")
    Ax3.set_xlabel("Epoch", fontsize=12)
    Ax3.set_ylabel("MSE Loss", fontsize=12)
    Ax3.set_title("Training Loss Curves", fontsize=13)
    Ax3.legend(fontsize=10)
    Ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    Fig.savefig(SavePath, dpi=150, bbox_inches="tight")


def PlotRLTraining(RLResults: dict, SavePath: str) -> None:
    """RL training reward curve and policy evaluation."""
    Rewards = RLResults["EpisodeRewards"]
    Fig, Axes = plt.subplots(1, 2, figsize=(16, 5))
    Fig.suptitle(
        "Reinforcement Learning — Capacitor Switching Agent",
        fontsize=16, fontweight="bold",
    )

    # ── Reward Curve ────────────────────────────────────────────────────
    Ax1 = Axes[0]
    Ax1.plot(Rewards, alpha=0.3, color="#1E88E5", linewidth=0.8)
    # Smoothed moving average
    Window = min(20, len(Rewards) // 5 + 1)
    if Window > 1:
        Smoothed = np.convolve(Rewards, np.ones(Window)/Window, mode="valid")
        Ax1.plot(range(Window - 1, len(Rewards)), Smoothed,
                 color="#E53935", linewidth=2, label=f"Moving Avg ({Window} ep)")
    Ax1.set_xlabel("Episode", fontsize=12)
    Ax1.set_ylabel("Total Reward", fontsize=12)
    Ax1.set_title("DQN Training: Episode Rewards", fontsize=13)
    Ax1.legend(fontsize=10)
    Ax1.grid(True, alpha=0.3)

    # ── Evaluation Day PF Profile ───────────────────────────────────────
    Ax2 = Axes[1]
    EvalPFs = RLResults.get("EvalRLPFs", [])
    Actions = RLResults.get("EvalRLActions", [])
    if EvalPFs:
        Hours = list(range(len(EvalPFs)))
        Ax2.plot(Hours, EvalPFs, color="#43A047", linewidth=2,
                 marker="o", markersize=4, label="RL Policy PF")
        Ax2.axhline(y=0.98, color="#FF8F00", linestyle="--",
                    linewidth=1.5, label="Target PF (0.98)")
        # Mark switching actions
        SwitchHours = [h for h, a in zip(Hours, Actions) if a != 0]
        SwitchPFs = [EvalPFs[h] for h in SwitchHours]
        if SwitchHours:
            Ax2.scatter(SwitchHours, SwitchPFs, color="#E53935", s=60,
                        zorder=5, marker="v", label="Cap Switch")
    Ax2.set_xlabel("Hour of Day", fontsize=12)
    Ax2.set_ylabel("Power Factor", fontsize=12)
    Ax2.set_title("RL Agent: Evaluation Day Performance", fontsize=13)
    Ax2.set_ylim(0.6, 1.05)
    Ax2.legend(fontsize=10)
    Ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    Fig.savefig(SavePath, dpi=150, bbox_inches="tight")


def PlotRenewableGeneration(PowerData, SavePath: str) -> None:
    """Overlay solar + wind generation with demand curve."""
    Fig, Axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    Fig.suptitle(
        "Renewable Energy Integration",
        fontsize=16, fontweight="bold",
    )

    SampleDf = PowerData.head(168)  # First week (7 × 24 hours)
    X = range(len(SampleDf))

    # ── Generation vs Demand ────────────────────────────────────────────
    Ax1 = Axes[0]
    Ax1.plot(X, SampleDf["ActivePower_kW"], color="#424242",
             linewidth=1.5, label="Factory Demand", alpha=0.8)
    Ax1.fill_between(X, SampleDf["SolarPower_kW"], alpha=0.5,
                     color="#FFC107", label="Solar Generation")
    Ax1.fill_between(X, SampleDf["SolarPower_kW"],
                     SampleDf["SolarPower_kW"] + SampleDf["WindPower_kW"],
                     alpha=0.5, color="#42A5F5", label="Wind Generation")
    if "NetLoad_kW" in SampleDf.columns:
        Ax1.plot(X, SampleDf["NetLoad_kW"], color="#E53935",
                 linewidth=1.2, linestyle="--", label="Net Load", alpha=0.8)
    Ax1.set_ylabel("Power (kW)", fontsize=12)
    Ax1.set_title("Factory Demand vs Renewable Generation (First Week)", fontsize=13)
    Ax1.legend(fontsize=10, loc="upper right")
    Ax1.grid(True, alpha=0.3)

    # ── Renewable Penetration + PF Impact ───────────────────────────────
    Ax2 = Axes[1]
    Ax2Color = "#7B1FA2"
    Ax2.fill_between(X, SampleDf["RenewablePenetration"] * 100,
                     alpha=0.4, color=Ax2Color, label="Renewable Penetration")
    Ax2.set_ylabel("Renewable Penetration (%)", fontsize=12, color=Ax2Color)
    Ax2.set_xlabel("Hour", fontsize=12)
    Ax2.tick_params(axis="y", labelcolor=Ax2Color)

    Ax2b = Ax2.twinx()
    Ax2b.plot(X, SampleDf["PowerFactor"], color="#E53935",
              linewidth=1.2, alpha=0.8, label="Power Factor")
    Ax2b.set_ylabel("Power Factor", fontsize=12, color="#E53935")
    Ax2b.tick_params(axis="y", labelcolor="#E53935")
    Ax2b.set_ylim(0.55, 1.0)

    Ax2.set_title("Renewable Penetration & Power Factor Degradation", fontsize=13)

    # Combined legend
    Lines1, Labels1 = Ax2.get_legend_handles_labels()
    Lines2, Labels2 = Ax2b.get_legend_handles_labels()
    Ax2.legend(Lines1 + Lines2, Labels1 + Labels2, fontsize=10, loc="upper right")
    Ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    Fig.savefig(SavePath, dpi=150, bbox_inches="tight")


# ═════════════════════════════════════════════════════════════════════════════
#  Plugin
# ═════════════════════════════════════════════════════════════════════════════

class VisualizerPlugin(PluginBase):
    """Pipeline plugin for generating all matplotlib charts."""

    _Log = Logger(Prefix="CHART")

    @property
    def Name(self) -> str:
        return "Visualizer"

    @property
    def Version(self) -> str:
        return "2.0.0"

    @property
    def Description(self) -> str:
        return "Demand prediction, PF correction, DL comparison, RL, and renewable visualization"

    def Validate(self, Context: Dict[str, Any]) -> bool:
        Required = {"YTest", "YPredicted", "OptimizedData", "Config"}
        return Required.issubset(Context.keys())

    def Execute(self, Context: Dict[str, Any]) -> Dict[str, Any]:
        Config = Context["Config"]
        OutputDir = Config.OutputDir
        ChartPaths: Dict[str, str] = {}

        # ── 1. Demand Prediction Chart ──────────────────────────────────
        DemandPath = os.path.join(OutputDir, "DemandPrediction.png")
        PlotDemandPrediction(
            Context["YTest"], Context["YPredicted"], SavePath=DemandPath
        )
        self._Log.Info(f"Demand prediction chart saved: {DemandPath}")
        ChartPaths["DemandPrediction"] = DemandPath

        # ── 2. Power Factor Optimization Chart ──────────────────────────
        PFPath = os.path.join(OutputDir, "PowerFactorOptimization.png")
        PlotPowerFactorOptimization(
            Context["OptimizedData"],
            TargetPowerFactor=Config.TargetPowerFactor,
            SavePath=PFPath,
        )
        self._Log.Info(f"Power factor optimization chart saved: {PFPath}")
        ChartPaths["PowerFactorOptimization"] = PFPath

        # ── 3. Model Comparison Chart ────────────────────────────────
        if "ModelComparison" in Context and "DeepPredictions" in Context:
            MCPath = os.path.join(OutputDir, "ModelComparison.png")
            PlotModelComparison(
                Context["ModelComparison"],
                Context["DeepPredictions"],
                SavePath=MCPath,
            )
            self._Log.Info(f"Model comparison chart saved: {MCPath}")
            ChartPaths["ModelComparison"] = MCPath

        # ── 4. RL Training Chart ─────────────────────────────────────
        if "RLResults" in Context:
            RLPath = os.path.join(OutputDir, "RLTraining.png")
            PlotRLTraining(Context["RLResults"], SavePath=RLPath)
            self._Log.Info(f"RL training chart saved: {RLPath}")
            ChartPaths["RLTraining"] = RLPath

        # ── 5. Renewable Energy Chart ────────────────────────────────
        PowerData = Context.get("PowerData")
        if PowerData is not None and "SolarPower_kW" in PowerData.columns:
            RenPath = os.path.join(OutputDir, "RenewableGeneration.png")
            PlotRenewableGeneration(PowerData, SavePath=RenPath)
            self._Log.Info(f"Renewable generation chart saved: {RenPath}")
            ChartPaths["RenewableGeneration"] = RenPath

        Context["ChartPaths"] = ChartPaths
        return Context


# ── Module-level registration list ──────────────────────────────────────────
PLUGINS = [VisualizerPlugin()]

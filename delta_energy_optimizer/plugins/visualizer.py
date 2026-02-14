# -*- coding: utf-8 -*-
"""
Visualizer Plugin
=================
Generates matplotlib charts for demand prediction diagnostics and
power factor correction results.

This is a direct extraction of the original ``PlotDemandPrediction()`` and
``PlotPowerFactorOptimization()`` functions — no logic has been changed.
"""

from __future__ import annotations

import os
from typing import Any, Dict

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

    SampleDf = OptimizedDf.head(200)  # Use first 200 points for clarity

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


class VisualizerPlugin(PluginBase):
    """Pipeline plugin for generating all matplotlib charts."""

    _Log = Logger(Prefix="CHART")

    # ------------------------------------------------------------------
    #  Identity
    # ------------------------------------------------------------------

    @property
    def Name(self) -> str:
        return "Visualizer"

    @property
    def Version(self) -> str:
        return "1.0.0"

    @property
    def Description(self) -> str:
        return "Demand prediction and PF correction visualization"

    # ------------------------------------------------------------------
    #  Lifecycle
    # ------------------------------------------------------------------

    def Validate(self, Context: Dict[str, Any]) -> bool:
        Required = {"YTest", "YPredicted", "OptimizedData", "Config"}
        return Required.issubset(Context.keys())

    def Execute(self, Context: Dict[str, Any]) -> Dict[str, Any]:
        Config = Context["Config"]
        OutputDir = Config.OutputDir

        # ── Demand Prediction Chart ─────────────────────────────────────
        DemandPath = os.path.join(OutputDir, "DemandPrediction.png")
        PlotDemandPrediction(
            Context["YTest"], Context["YPredicted"], SavePath=DemandPath
        )
        self._Log.Info(f"Demand prediction chart saved: {DemandPath}")

        # ── Power Factor Optimization Chart ─────────────────────────────
        PFPath = os.path.join(OutputDir, "PowerFactorOptimization.png")
        PlotPowerFactorOptimization(
            Context["OptimizedData"],
            TargetPowerFactor=Config.TargetPowerFactor,
            SavePath=PFPath,
        )
        self._Log.Info(f"Power factor optimization chart saved: {PFPath}")

        Context["ChartPaths"] = {
            "DemandPrediction": DemandPath,
            "PowerFactorOptimization": PFPath,
        }
        return Context


# ── Module-level registration list ──────────────────────────────────────────
PLUGINS = [VisualizerPlugin()]

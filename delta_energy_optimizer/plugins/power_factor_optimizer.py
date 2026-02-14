# -*- coding: utf-8 -*-
"""
Power Factor Optimizer Plugin
==============================
Calculates capacitor bank sizing for power factor correction and applies
the compensation to every row in the dataset.

This is a direct extraction of the original ``CalculateCapacitorRequired()``
and ``OptimizeAllRows()`` functions — no logic has been changed.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import pandas as pd

from delta_energy_optimizer.core.plugin_base import PluginBase
from delta_energy_optimizer.utils.logging import Logger


# ─── Pure computation functions (unchanged from original) ────────────────────


def CalculateCapacitorRequired(
    ActivePower_kW: float,
    CurrentPowerFactor: float,
    TargetPowerFactor: float = 0.98,
) -> dict:
    """
    Calculate the capacitor bank size (kVAR) needed to improve power factor.

    Uses the power triangle:
        Q = P × (tan(θ_current) - tan(θ_target))

    Args:
        ActivePower_kW       : Real power consumed (kW)
        CurrentPowerFactor   : Current PF (0 < PF < 1)
        TargetPowerFactor    : Desired PF (default 0.98)

    Returns:
        Dict with compensation details
    """
    if CurrentPowerFactor >= TargetPowerFactor:
        return {
            "CapacitorRequired_kVAR": 0.0,
            "CurrentApparentPower_kVA": ActivePower_kW / CurrentPowerFactor,
            "NewApparentPower_kVA": ActivePower_kW / CurrentPowerFactor,
            "ApparentPowerSaved_kVA": 0.0,
            "CurrentPowerFactor": CurrentPowerFactor,
            "NewPowerFactor": CurrentPowerFactor,
        }

    ThetaCurrent = math.acos(CurrentPowerFactor)
    ThetaTarget = math.acos(TargetPowerFactor)

    QCompensation = ActivePower_kW * (
        math.tan(ThetaCurrent) - math.tan(ThetaTarget)
    )

    CurrentApparentPower = ActivePower_kW / CurrentPowerFactor
    NewApparentPower = ActivePower_kW / TargetPowerFactor
    ApparentPowerSaved = CurrentApparentPower - NewApparentPower

    return {
        "CapacitorRequired_kVAR": round(QCompensation, 2),
        "CurrentApparentPower_kVA": round(CurrentApparentPower, 2),
        "NewApparentPower_kVA": round(NewApparentPower, 2),
        "ApparentPowerSaved_kVA": round(ApparentPowerSaved, 2),
        "CurrentPowerFactor": round(CurrentPowerFactor, 4),
        "NewPowerFactor": TargetPowerFactor,
    }


def OptimizeAllRows(
    DataFrame: pd.DataFrame, TargetPowerFactor: float = 0.98
) -> pd.DataFrame:
    """Apply capacitor compensation calculation to every row in the dataset."""
    Results = []
    for _, Row in DataFrame.iterrows():
        Compensation = CalculateCapacitorRequired(
            ActivePower_kW=Row["ActivePower_kW"],
            CurrentPowerFactor=Row["PowerFactor"],
            TargetPowerFactor=TargetPowerFactor,
        )
        Compensation["Timestamp"] = Row["Timestamp"]
        Compensation["ActivePower_kW"] = Row["ActivePower_kW"]
        Results.append(Compensation)

    OptimizedDf = pd.DataFrame(Results)

    # Reorder columns
    ColumnOrder = [
        "Timestamp", "ActivePower_kW", "CurrentPowerFactor",
        "CapacitorRequired_kVAR", "CurrentApparentPower_kVA",
        "NewApparentPower_kVA", "ApparentPowerSaved_kVA", "NewPowerFactor",
    ]
    OptimizedDf = OptimizedDf[ColumnOrder]
    return OptimizedDf


# ─── Plugin wrapper ─────────────────────────────────────────────────────────


class PowerFactorOptimizerPlugin(PluginBase):
    """Pipeline plugin for capacitor bank sizing and PF correction."""

    _Log = Logger(Prefix="OK")

    # ------------------------------------------------------------------
    #  Identity
    # ------------------------------------------------------------------

    @property
    def Name(self) -> str:
        return "PowerFactorOptimizer"

    @property
    def Version(self) -> str:
        return "1.0.0"

    @property
    def Description(self) -> str:
        return "Capacitor bank sizing for power factor correction"

    # ------------------------------------------------------------------
    #  Lifecycle
    # ------------------------------------------------------------------

    def Validate(self, Context: Dict[str, Any]) -> bool:
        return "PowerData" in Context

    def Execute(self, Context: Dict[str, Any]) -> Dict[str, Any]:
        Config = Context["Config"]
        TargetPF = Config.TargetPowerFactor

        PowerData = Context["PowerData"]
        OptimizedData = OptimizeAllRows(PowerData, TargetPowerFactor=TargetPF)

        # Show a sample calculation (Row 50 — matches original)
        SampleRow = PowerData.iloc[50]
        SampleResult = CalculateCapacitorRequired(
            ActivePower_kW=SampleRow["ActivePower_kW"],
            CurrentPowerFactor=SampleRow["PowerFactor"],
            TargetPowerFactor=TargetPF,
        )
        print(f"   [SAMPLE] Calculation (Row 50):")
        print(f"      Active Power     = {SampleRow['ActivePower_kW']:.2f} kW")
        print(f"      Current PF       = {SampleRow['PowerFactor']:.4f}")
        print(f"      Capacitor Needed = {SampleResult['CapacitorRequired_kVAR']:.2f} kVAR")
        print(f"      Old Demand (kVA) = {SampleResult['CurrentApparentPower_kVA']:.2f}")
        print(f"      New Demand (kVA) = {SampleResult['NewApparentPower_kVA']:.2f}")
        print(f"      Demand Saved     = {SampleResult['ApparentPowerSaved_kVA']:.2f} kVA")
        self._Log.Blank()

        Context["OptimizedData"] = OptimizedData
        return Context


# ── Module-level registration list ──────────────────────────────────────────
PLUGINS = [PowerFactorOptimizerPlugin()]

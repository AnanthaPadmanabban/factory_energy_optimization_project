# -*- coding: utf-8 -*-
"""
THD Estimator Plugin
==============================
Total Harmonic Distortion estimation from renewable inverters and its
impact on power factor.

Details
-------
No published PFC paper models the harmonic-PF coupling in the context
of ML-based power factor correction with renewables.  This plugin:

- **THD Estimation Model**: estimates voltage and current THD based on
  inverter loading and renewable penetration levels.
- **True PF vs Displacement PF**: computes true power factor (which
  includes harmonic effects) vs displacement power factor.
- **Capacitor Derating**: calculates derating factor needed for capacitor
  banks operating under harmonic conditions.
- **Filter Recommendation**: suggests passive harmonic filter sizing.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
import pandas as pd

from delta_energy_optimizer.core.plugin_base import PluginBase
from delta_energy_optimizer.utils.logging import Logger


# ════════════════════════════════════════════════════════════════════════════
#  THD Models
# ════════════════════════════════════════════════════════════════════════════

def _EstimateCurrentTHD(RenewablePenetration: float, BaseLoad_kW: float) -> float:
    """
    Estimate current THD (%) based on renewable penetration.

    At high penetration, inverters inject more harmonic current.
    Typical THDi for grid-tied inverters: 3-8% at rated, higher at low load.

    Model: THDi = BaseTHD + PenetrationFactor × Penetration + Noise
    """
    BaseTHD = 2.5  # % — baseline grid THD
    InverterTHD = 5.0  # % — max inverter contribution
    LoadFactor = min(BaseLoad_kW / 1000.0, 1.0)

    # Low load increases THD; high penetration increases THD
    LoadEffect = 1.0 + 0.5 * (1.0 - LoadFactor)
    PenetrationEffect = RenewablePenetration * InverterTHD * LoadEffect

    Noise = np.random.normal(0, 0.3)
    return max(0.5, BaseTHD + PenetrationEffect + Noise)


def _EstimateVoltageTHD(CurrentTHD: float, SystemImpedance: float = 0.05) -> float:
    """
    Estimate voltage THD from current THD and system impedance.

    THDv ≈ THDi × Z_system (simplified model)
    Typical THDv should be < 5% (IEEE 519 standard).
    """
    THDv = CurrentTHD * SystemImpedance * 10  # scaling factor
    return max(0.2, min(THDv, 12.0))  # cap at realistic range


def _TruePowerFactor(DisplacementPF: float, THDi_percent: float) -> float:
    """
    Calculate true (distortion) power factor.

    True PF = Displacement PF × Distortion Factor
    Distortion Factor = 1 / sqrt(1 + THDi²)

    where THDi is in per-unit (not percent).
    """
    THDi_pu = THDi_percent / 100.0
    DistortionFactor = 1.0 / math.sqrt(1.0 + THDi_pu ** 2)
    return DisplacementPF * DistortionFactor


def _CapacitorDeratingFactor(THDv_percent: float) -> float:
    """
    Calculate capacitor derating factor due to harmonics.

    Capacitors draw more current under harmonic voltages.
    Derating = 1 / (1 + THDv_pu²) approximately.
    IEEE Std 18 recommends derating when THDv > 5%.
    """
    THDv_pu = THDv_percent / 100.0
    return 1.0 / (1.0 + THDv_pu ** 2)


def _RecommendFilterSize(
    AvgTHDi: float, AvgActivePower: float, TargetTHDi: float = 5.0
) -> float:
    """
    Recommend passive harmonic filter size (kVAR).

    Simple sizing: Filter_kVAR ≈ P × (THDi_current - THDi_target) / 100
    Real sizing requires detailed harmonic spectrum analysis.
    """
    if AvgTHDi <= TargetTHDi:
        return 0.0
    return AvgActivePower * (AvgTHDi - TargetTHDi) / 100.0


# ════════════════════════════════════════════════════════════════════════════
#  Plugin
# ════════════════════════════════════════════════════════════════════════════

class THDEstimatorPlugin(PluginBase):
    """
    Pipeline plugin: THD estimation and true power factor analysis.

    Estimates harmonic distortion from renewable inverters and quantifies
    the difference between displacement PF and true PF.
    """

    _Log = Logger(Prefix="THD")

    @property
    def Name(self) -> str:
        return "THDEstimator"

    @property
    def Version(self) -> str:
        return "1.0.0"

    @property
    def Description(self) -> str:
        return "Total Harmonic Distortion estimation and true power factor analysis"

    def Validate(self, Context: Dict[str, Any]) -> bool:
        return "PowerData" in Context

    def Execute(self, Context: Dict[str, Any]) -> Dict[str, Any]:
        Config = Context["Config"]
        PowerData = Context["PowerData"].copy()

        # ── Config ─────────────────────────────────────────────────────
        THDCfg = getattr(Config, "THDEstimator", None)
        SystemImpedance = getattr(THDCfg, "SystemImpedance_pu", 0.05) if THDCfg else 0.05
        TargetTHDi = getattr(THDCfg, "TargetTHDi_percent", 5.0) if THDCfg else 5.0
        IEEE519_THDv_Limit = getattr(THDCfg, "IEEE519_THDv_Limit", 5.0) if THDCfg else 5.0

        self._Log.Info("Estimating Total Harmonic Distortion...")

        np.random.seed(99)  # reproducibility for THD noise

        # ── Compute THD for each row ───────────────────────────────────
        RenPenetration = PowerData.get("RenewablePenetration",
                                       pd.Series(np.zeros(len(PowerData))))

        THDi_list = []
        THDv_list = []
        TruePF_list = []
        DeratingFactor_list = []

        for Idx in range(len(PowerData)):
            RenPen = RenPenetration.iloc[Idx] if Idx < len(RenPenetration) else 0.0
            ActiveP = PowerData["ActivePower_kW"].iloc[Idx]
            DispPF = PowerData["PowerFactor"].iloc[Idx]

            THDi = _EstimateCurrentTHD(RenPen, ActiveP)
            THDv = _EstimateVoltageTHD(THDi, SystemImpedance)
            TruePF = _TruePowerFactor(DispPF, THDi)
            Derating = _CapacitorDeratingFactor(THDv)

            THDi_list.append(round(THDi, 2))
            THDv_list.append(round(THDv, 2))
            TruePF_list.append(round(TruePF, 4))
            DeratingFactor_list.append(round(Derating, 4))

        PowerData["THDi_percent"] = THDi_list
        PowerData["THDv_percent"] = THDv_list
        PowerData["TruePowerFactor"] = TruePF_list
        PowerData["CapDeratingFactor"] = DeratingFactor_list
        PowerData["PFGapFromHarmonics"] = (
            PowerData["PowerFactor"] - PowerData["TruePowerFactor"]
        ).round(4)

        # ── Aggregate statistics ───────────────────────────────────────
        AvgTHDi = np.mean(THDi_list)
        MaxTHDi = np.max(THDi_list)
        AvgTHDv = np.mean(THDv_list)
        MaxTHDv = np.max(THDv_list)
        AvgPFGap = PowerData["PFGapFromHarmonics"].mean()
        MaxPFGap = PowerData["PFGapFromHarmonics"].max()
        AvgDerating = np.mean(DeratingFactor_list)

        THDvViolations = sum(1 for v in THDv_list if v > IEEE519_THDv_Limit)
        THDiViolations = sum(1 for v in THDi_list if v > TargetTHDi)

        # Filter recommendation
        AvgActivePower = PowerData["ActivePower_kW"].mean()
        FilterSize = _RecommendFilterSize(AvgTHDi, AvgActivePower, TargetTHDi)

        # ── Correlation analysis ──────────────────────────────────────
        RenCorr = "N/A"
        if "RenewablePenetration" in PowerData.columns:
            Corr = PowerData["RenewablePenetration"].corr(
                PowerData["THDi_percent"]
            )
            RenCorr = f"{Corr:.4f}"

        # ── Log results ───────────────────────────────────────────────
        self._Log.Info("THD Analysis Results:")
        self._Log.Detail(f"Avg Current THD (THDi)    : {AvgTHDi:.2f}%")
        self._Log.Detail(f"Max Current THD (THDi)    : {MaxTHDi:.2f}%")
        self._Log.Detail(f"Avg Voltage THD (THDv)    : {AvgTHDv:.2f}%")
        self._Log.Detail(f"Max Voltage THD (THDv)    : {MaxTHDv:.2f}%")
        self._Log.Detail(f"IEEE 519 THDv violations  : {THDvViolations} / {len(PowerData)}")
        self._Log.Detail(f"THDi above target ({TargetTHDi}%)  : {THDiViolations} / {len(PowerData)}")
        self._Log.Blank()
        self._Log.Info("True PF vs Displacement PF:")
        self._Log.Detail(f"Avg PF gap from harmonics : {AvgPFGap:.4f}")
        self._Log.Detail(f"Max PF gap from harmonics : {MaxPFGap:.4f}")
        self._Log.Detail(f"Avg capacitor derating    : {AvgDerating:.4f}")
        self._Log.Detail(f"Renewable–THDi correlation: {RenCorr}")
        if FilterSize > 0:
            self._Log.Detail(f"Recommended filter size   : {FilterSize:.1f} kVAR")
        else:
            self._Log.Detail(f"Harmonic filter           : Not required (THDi ≤ target)")
        self._Log.Blank()

        # ── Summary for report ────────────────────────────────────────
        SummaryDf = pd.DataFrame({
            "Metric": [
                "Average Current THD (%)",
                "Maximum Current THD (%)",
                "Average Voltage THD (%)",
                "Maximum Voltage THD (%)",
                "IEEE 519 THDv Violations",
                "THDi Above Target Count",
                "Average PF Gap (Harmonics)",
                "Max PF Gap (Harmonics)",
                "Average Cap Derating Factor",
                "Renewable–THDi Correlation",
                "Recommended Filter (kVAR)",
                "System Impedance (pu)",
                "Target THDi (%)",
            ],
            "Value": [
                f"{AvgTHDi:.2f}",
                f"{MaxTHDi:.2f}",
                f"{AvgTHDv:.2f}",
                f"{MaxTHDv:.2f}",
                str(THDvViolations),
                str(THDiViolations),
                f"{AvgPFGap:.4f}",
                f"{MaxPFGap:.4f}",
                f"{AvgDerating:.4f}",
                RenCorr,
                f"{FilterSize:.1f}",
                str(SystemImpedance),
                str(TargetTHDi),
            ],
        })

        # ── Store in context ─────────────────────────────────────────
        Context["THDResults"] = {
            "SummaryDf": SummaryDf,
            "PowerDataWithTHD": PowerData,
            "AvgTHDi": AvgTHDi,
            "MaxTHDi": MaxTHDi,
            "FilterSize_kVAR": FilterSize,
        }

        return Context


# ── Module-level registration list ──────────────────────────────────────────
PLUGINS = [THDEstimatorPlugin()]

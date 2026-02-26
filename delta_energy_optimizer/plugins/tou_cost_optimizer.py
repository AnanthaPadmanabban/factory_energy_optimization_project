# -*- coding: utf-8 -*-
"""
TOU Cost Optimizer Plugin
===================================
Time-of-Use tariff-aware power factor correction scheduling.

Details
-------
No published paper on PFC optimises capacitor switching schedules based on
electricity tariff structures.  This plugin:

- **TOU Tariff Model**: defines Peak / Off-Peak / Shoulder rate periods.
- **Cost-Aware PFC**: adjusts target PF dynamically — corrects more
  aggressively during peak-rate hours when demand charges are highest.
- **ROI Calculator**: estimates payback period for capacitor bank investment.
- **Comparative Analysis**: cost savings with vs without TOU-aware scheduling.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
import pandas as pd

from delta_energy_optimizer.core.plugin_base import PluginBase
from delta_energy_optimizer.utils.logging import Logger


# ════════════════════════════════════════════════════════════════════════════
#  TOU Tariff Model
# ════════════════════════════════════════════════════════════════════════════

def _GetTariffPeriod(Hour: int) -> str:
    """Classify hour into TOU tariff period."""
    if 9 <= Hour <= 14 or 18 <= Hour <= 21:
        return "Peak"
    elif 7 <= Hour <= 9 or 14 <= Hour <= 18 or 21 <= Hour <= 23:
        return "Shoulder"
    else:
        return "OffPeak"


def _GetTariffRate(
    Period: str, PeakRate: float, ShoulderRate: float, OffPeakRate: float
) -> float:
    """Return the demand charge rate for a given tariff period."""
    if Period == "Peak":
        return PeakRate
    elif Period == "Shoulder":
        return ShoulderRate
    else:
        return OffPeakRate


def _GetDynamicTargetPF(Period: str, BasePF: float) -> float:
    """
    Compute dynamic target PF based on tariff period.

    During peak hours, push PF higher (e.g., 0.99) to maximise savings.
    During off-peak, relax target (e.g., 0.95) to reduce switching wear.
    """
    if Period == "Peak":
        return min(BasePF + 0.01, 0.99)
    elif Period == "Shoulder":
        return BasePF
    else:
        return max(BasePF - 0.03, 0.92)


# ════════════════════════════════════════════════════════════════════════════
#  Cost Calculation
# ════════════════════════════════════════════════════════════════════════════

def _CalculateCostRow(
    ActivePower: float, CurrentPF: float, TargetPF: float,
    Rate: float, ElecRate: float,
) -> Dict[str, float]:
    """Calculate cost savings for a single row with PFC."""
    if CurrentPF >= TargetPF:
        return {
            "CostBefore": ActivePower / CurrentPF * Rate,
            "CostAfter": ActivePower / CurrentPF * Rate,
            "Saving": 0.0,
            "CapRequired_kVAR": 0.0,
        }

    ApparentBefore = ActivePower / CurrentPF
    ApparentAfter = ActivePower / TargetPF

    CostBefore = ApparentBefore * Rate
    CostAfter = ApparentAfter * Rate

    # Capacitor required
    ThetaCur = math.acos(min(CurrentPF, 0.9999))
    ThetaTgt = math.acos(TargetPF)
    CapRequired = ActivePower * (math.tan(ThetaCur) - math.tan(ThetaTgt))

    # Energy loss reduction savings
    EnergyLossReduction = CapRequired * 0.04 * ElecRate

    return {
        "CostBefore": CostBefore,
        "CostAfter": CostAfter,
        "Saving": (CostBefore - CostAfter) + EnergyLossReduction,
        "CapRequired_kVAR": CapRequired,
    }


# ════════════════════════════════════════════════════════════════════════════
#  Plugin
# ════════════════════════════════════════════════════════════════════════════

class TOUCostOptimizerPlugin(PluginBase):
    """
    Pipeline plugin: TOU tariff-aware PFC cost optimisation.

    Computes cost savings under uniform vs TOU-aware scheduling, with an
    ROI estimate for the capacitor bank investment.
    """

    _Log = Logger(Prefix="TOU")

    @property
    def Name(self) -> str:
        return "TOUCostOptimizer"

    @property
    def Version(self) -> str:
        return "1.0.0"

    @property
    def Description(self) -> str:
        return "Time-of-Use tariff-aware PFC cost optimisation"

    def Validate(self, Context: Dict[str, Any]) -> bool:
        return "PowerData" in Context and "OptimizedData" in Context

    def Execute(self, Context: Dict[str, Any]) -> Dict[str, Any]:
        Config = Context["Config"]
        PowerData = Context["PowerData"].copy()
        TargetPF = Config.TargetPowerFactor

        # ── TOU config ──────────────────────────────────────────────────
        TOUCfg = getattr(Config, "TOUOptimizer", None)
        PeakRate = getattr(TOUCfg, "PeakRate_per_kVA", 22.0) if TOUCfg else 22.0
        ShoulderRate = getattr(TOUCfg, "ShoulderRate_per_kVA", 15.0) if TOUCfg else 15.0
        OffPeakRate = getattr(TOUCfg, "OffPeakRate_per_kVA", 8.0) if TOUCfg else 8.0
        CapCost_per_kVAR = getattr(TOUCfg, "CapacitorCost_per_kVAR", 25.0) if TOUCfg else 25.0
        ElecRate = Config.ElectricityRatePerKwh

        self._Log.Info("Running TOU cost-aware PFC optimisation...")

        # ── Add tariff period to each row ───────────────────────────────
        Hours = PowerData["Timestamp"].dt.hour
        PowerData["TariffPeriod"] = Hours.apply(_GetTariffPeriod)
        PowerData["TariffRate"] = PowerData["TariffPeriod"].apply(
            lambda p: _GetTariffRate(p, PeakRate, ShoulderRate, OffPeakRate)
        )
        PowerData["DynamicTargetPF"] = PowerData["TariffPeriod"].apply(
            lambda p: _GetDynamicTargetPF(p, TargetPF)
        )

        # ── Uniform PFC cost (same target PF always) ───────────────────
        UniformResults = []
        for _, Row in PowerData.iterrows():
            UniformResults.append(_CalculateCostRow(
                Row["ActivePower_kW"], Row["PowerFactor"], TargetPF,
                Row["TariffRate"], ElecRate,
            ))
        UniformDf = pd.DataFrame(UniformResults)

        # ── TOU-aware PFC cost (dynamic target PF) ─────────────────────
        TOUResults = []
        for _, Row in PowerData.iterrows():
            TOUResults.append(_CalculateCostRow(
                Row["ActivePower_kW"], Row["PowerFactor"],
                Row["DynamicTargetPF"], Row["TariffRate"], ElecRate,
            ))
        TOUDf = pd.DataFrame(TOUResults)

        # ── Aggregated results ─────────────────────────────────────────
        UniformTotalSaving = UniformDf["Saving"].sum()
        TOUTotalSaving = TOUDf["Saving"].sum()
        AdditionalSaving = TOUTotalSaving - UniformTotalSaving

        UniformCapTotal = UniformDf["CapRequired_kVAR"].sum()
        TOUCapTotal = TOUDf["CapRequired_kVAR"].sum()

        MaxCapRequired = max(UniformDf["CapRequired_kVAR"].max(),
                            TOUDf["CapRequired_kVAR"].max())
        CapInvestment = MaxCapRequired * CapCost_per_kVAR

        # Monthly savings estimate (scale from simulation period)
        HoursInData = len(PowerData)
        MonthlyScale = 720 / max(HoursInData, 1)
        MonthlyUniform = UniformTotalSaving * MonthlyScale
        MonthlyTOU = TOUTotalSaving * MonthlyScale

        PaybackMonths = CapInvestment / max(MonthlyTOU, 0.01)

        # ── Per-Period breakdown ────────────────────────────────────────
        PowerData["UniformSaving"] = UniformDf["Saving"]
        PowerData["TOUSaving"] = TOUDf["Saving"]

        PeriodBreakdown = PowerData.groupby("TariffPeriod").agg(
            AvgPF=("PowerFactor", "mean"),
            AvgTargetPF=("DynamicTargetPF", "mean"),
            TotalUniformSaving=("UniformSaving", "sum"),
            TotalTOUSaving=("TOUSaving", "sum"),
            Hours=("TariffPeriod", "count"),
        ).reset_index()

        # ── Log results ─────────────────────────────────────────────────
        self._Log.Info("TOU Cost Analysis Results:")
        print(f"     {'Strategy':20s} | {'Total Saving':>14s} | {'Monthly Est.':>14s}")
        print(f"     {'-'*20}-+-{'-'*14}-+-{'-'*14}")
        print(f"     {'Uniform PFC':20s} | ${UniformTotalSaving:>12,.2f} | ${MonthlyUniform:>12,.2f}")
        print(f"     {'TOU-Aware PFC':20s} | ${TOUTotalSaving:>12,.2f} | ${MonthlyTOU:>12,.2f}")
        print(f"     {'Additional Saving':20s} | ${AdditionalSaving:>12,.2f} |")
        self._Log.Blank()
        self._Log.Detail(f"Capacitor Investment   : ${CapInvestment:,.2f}")
        self._Log.Detail(f"Payback Period (TOU)   : {PaybackMonths:.1f} months")
        self._Log.Blank()

        self._Log.Info("Per-Period Breakdown:")
        print(f"     {'Period':10s} | {'Avg PF':>8s} | {'Target PF':>10s} | {'Uniform $':>12s} | {'TOU $':>12s}")
        print(f"     {'-'*10}-+-{'-'*8}-+-{'-'*10}-+-{'-'*12}-+-{'-'*12}")
        for _, Row in PeriodBreakdown.iterrows():
            print(f"     {Row['TariffPeriod']:10s} | {Row['AvgPF']:8.4f} | "
                  f"{Row['AvgTargetPF']:10.4f} | "
                  f"${Row['TotalUniformSaving']:>10,.2f} | "
                  f"${Row['TotalTOUSaving']:>10,.2f}")
        self._Log.Blank()

        # ── Summary for report ──────────────────────────────────────────
        SummaryDf = pd.DataFrame({
            "Metric": [
                "Uniform PFC Total Saving ($)",
                "TOU-Aware PFC Total Saving ($)",
                "Additional Saving from TOU ($)",
                "Monthly Uniform Saving ($)",
                "Monthly TOU Saving ($)",
                "Capacitor Investment ($)",
                "Payback Period (months)",
                "Peak Rate ($/kVA)",
                "Shoulder Rate ($/kVA)",
                "Off-Peak Rate ($/kVA)",
            ],
            "Value": [
                f"${UniformTotalSaving:,.2f}",
                f"${TOUTotalSaving:,.2f}",
                f"${AdditionalSaving:,.2f}",
                f"${MonthlyUniform:,.2f}",
                f"${MonthlyTOU:,.2f}",
                f"${CapInvestment:,.2f}",
                f"{PaybackMonths:.1f}",
                f"${PeakRate}",
                f"${ShoulderRate}",
                f"${OffPeakRate}",
            ],
        })

        # ── Store in context ────────────────────────────────────────────
        Context["TOUResults"] = {
            "SummaryDf": SummaryDf,
            "PeriodBreakdown": PeriodBreakdown,
            "PowerDataWithTOU": PowerData,
            "UniformSaving": UniformTotalSaving,
            "TOUSaving": TOUTotalSaving,
            "PaybackMonths": PaybackMonths,
        }

        return Context


# ── Module-level registration list ──────────────────────────────────────────
PLUGINS = [TOUCostOptimizerPlugin()]

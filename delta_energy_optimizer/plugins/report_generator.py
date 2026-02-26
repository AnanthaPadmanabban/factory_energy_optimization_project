# -*- coding: utf-8 -*-
"""
Report Generator Plugin
=======================
Calculates energy savings and exports all results to a multi-sheet Excel
workbook.  Extended with **Model Comparison**, **RL Results**, and
**Renewable Generation** sheets.
"""

from __future__ import annotations

import os
from typing import Any, Dict

import pandas as pd

from delta_energy_optimizer.core.plugin_base import PluginBase
from delta_energy_optimizer.utils.logging import Logger


# ─── Pure computation functions ──────────────────────────────────────────────

def CalculateEnergySavings(
    OptimizedDf: pd.DataFrame,
    DemandChargePerKva: float = 15.0,
    ElectricityRatePerKwh: float = 0.12,
    TargetPowerFactor: float = 0.98,
) -> dict:
    """Calculate total energy and cost savings from power factor correction."""
    TotalApparentPowerBefore = OptimizedDf["CurrentApparentPower_kVA"].sum()
    TotalApparentPowerAfter = OptimizedDf["NewApparentPower_kVA"].sum()
    TotalApparentPowerSaved = OptimizedDf["ApparentPowerSaved_kVA"].sum()
    TotalCapacitorNeeded = OptimizedDf["CapacitorRequired_kVAR"].sum()

    AvgPFBefore = OptimizedDf["CurrentPowerFactor"].mean()
    AvgPFAfter = OptimizedDf["NewPowerFactor"].mean()

    # Peak demand reduction
    PeakDemandBefore = OptimizedDf["CurrentApparentPower_kVA"].max()
    PeakDemandAfter = OptimizedDf["NewApparentPower_kVA"].max()
    PeakDemandReduction = PeakDemandBefore - PeakDemandAfter

    # Cost savings estimation (monthly)
    MonthlyDemandSaving = PeakDemandReduction * DemandChargePerKva
    # Reduced I²R losses (approx 3-5% of reactive power saved)
    EnergyLossReduction_kWh = TotalCapacitorNeeded * 0.04
    MonthlyEnergySaving = EnergyLossReduction_kWh * ElectricityRatePerKwh
    TotalMonthlySaving = MonthlyDemandSaving + MonthlyEnergySaving
    AnnualSaving = TotalMonthlySaving * 12

    Summary = {
        "Metric": [
            "Average Power Factor (Before)",
            "Average Power Factor (After)",
            "Peak Demand Before (kVA)",
            "Peak Demand After (kVA)",
            "Peak Demand Reduction (kVA)",
            "Total Capacitor Required (kVAR)",
            "Total Apparent Power Saved (kVA)",
            "Monthly Demand Charge Savings ($)",
            "Monthly Energy Loss Savings ($)",
            "Total Monthly Savings ($)",
            "Projected Annual Savings ($)",
            "Target Power Factor",
            "Data Points Analyzed",
        ],
        "Value": [
            f"{AvgPFBefore:.4f}",
            f"{AvgPFAfter:.4f}",
            f"{PeakDemandBefore:.2f}",
            f"{PeakDemandAfter:.2f}",
            f"{PeakDemandReduction:.2f}",
            f"{TotalCapacitorNeeded:.2f}",
            f"{TotalApparentPowerSaved:.2f}",
            f"${MonthlyDemandSaving:,.2f}",
            f"${MonthlyEnergySaving:,.2f}",
            f"${TotalMonthlySaving:,.2f}",
            f"${AnnualSaving:,.2f}",
            f"{TargetPowerFactor}",
            f"{len(OptimizedDf)}",
        ],
    }

    return Summary


def GenerateReport(
    RawData: pd.DataFrame,
    OptimizedData: pd.DataFrame,
    SavingsSummary: dict,
    FilePath: str = "EnergySavingsReport.xlsx",
    ModelComparison: pd.DataFrame | None = None,
    RLvsStatic: pd.DataFrame | None = None,
) -> str:
    """Export all results to a multi-sheet Excel workbook."""
    SummaryDf = pd.DataFrame(SavingsSummary)

    # Prepare raw data — drop internal columns for clean export
    ExportRaw = RawData.copy()
    DropCols = [c for c in ExportRaw.columns if c.startswith("_")]
    ExportRaw = ExportRaw.drop(columns=DropCols, errors="ignore")

    with pd.ExcelWriter(FilePath, engine="openpyxl") as Writer:
        # Sheet 1: Raw Sensor Data (with renewables)
        ExportRaw.to_excel(Writer, sheet_name="Raw Power Data", index=False)

        # Sheet 2: Optimization Results
        OptimizedData.to_excel(
            Writer, sheet_name="Capacitor Compensation", index=False
        )

        # Sheet 3: Summary
        SummaryDf.to_excel(
            Writer, sheet_name="Energy Savings Summary", index=False
        )

        # Sheet 4: Model Comparison
        if ModelComparison is not None:
            ModelComparison.to_excel(
                Writer, sheet_name="Model Comparison", index=False
            )

        # Sheet 5: RL Results
        if RLvsStatic is not None:
            RLvsStatic.to_excel(
                Writer, sheet_name="RL vs Static", index=False
            )

        # Sheet 6: Renewable Generation Summary
        RenCols = ["SolarPower_kW", "WindPower_kW", "RenewablePenetration"]
        if all(c in RawData.columns for c in RenCols):
            RenSummary = pd.DataFrame({
                "Metric": [
                    "Total Solar Generation (kWh)",
                    "Total Wind Generation (kWh)",
                    "Peak Solar Output (kW)",
                    "Peak Wind Output (kW)",
                    "Avg Renewable Penetration",
                    "Max Renewable Penetration",
                ],
                "Value": [
                    f"{RawData['SolarPower_kW'].sum():.1f}",
                    f"{RawData['WindPower_kW'].sum():.1f}",
                    f"{RawData['SolarPower_kW'].max():.1f}",
                    f"{RawData['WindPower_kW'].max():.1f}",
                    f"{RawData['RenewablePenetration'].mean():.2%}",
                    f"{RawData['RenewablePenetration'].max():.2%}",
                ],
            })
            RenSummary.to_excel(
                Writer, sheet_name="Renewable Summary", index=False
            )

        # Adjust column widths
        for SheetName in Writer.sheets:
            Worksheet = Writer.sheets[SheetName]
            for Column in Worksheet.columns:
                MaxLength = 0
                ColumnLetter = Column[0].column_letter
                for Cell in Column:
                    try:
                        if len(str(Cell.value)) > MaxLength:
                            MaxLength = len(str(Cell.value))
                    except Exception:
                        pass
                AdjustedWidth = min(MaxLength + 4, 40)
                Worksheet.column_dimensions[ColumnLetter].width = AdjustedWidth

    return FilePath


# ─── Plugin wrapper ─────────────────────────────────────────────────────────

class ReportGeneratorPlugin(PluginBase):
    """Pipeline plugin for energy savings calculation and Excel export."""

    _Log = Logger(Prefix="REPORT")

    @property
    def Name(self) -> str:
        return "ReportGenerator"

    @property
    def Version(self) -> str:
        return "2.0.0"

    @property
    def Description(self) -> str:
        return "Energy savings report and Excel export with DL/RL/renewable sheets"

    def Validate(self, Context: Dict[str, Any]) -> bool:
        Required = {"PowerData", "OptimizedData", "Config"}
        return Required.issubset(Context.keys())

    def Execute(self, Context: Dict[str, Any]) -> Dict[str, Any]:
        Config = Context["Config"]
        OutputDir = Config.OutputDir

        SavingsSummary = CalculateEnergySavings(
            Context["OptimizedData"],
            DemandChargePerKva=Config.DemandChargePerKva,
            ElectricityRatePerKwh=Config.ElectricityRatePerKwh,
            TargetPowerFactor=Config.TargetPowerFactor,
        )

        FilePath = os.path.join(OutputDir, "EnergySavingsReport.xlsx")
        GenerateReport(
            RawData=Context["PowerData"],
            OptimizedData=Context["OptimizedData"],
            SavingsSummary=SavingsSummary,
            FilePath=FilePath,
            ModelComparison=Context.get("ModelComparison"),
            RLvsStatic=Context.get("RLvsStatic"),
        )
        self._Log.Info(f"Report exported to: {FilePath}")
        self._Log.Blank()

        # ── Final Summary ───────────────────────────────────────────────
        SummaryDf = pd.DataFrame(SavingsSummary)

        _SummaryLog = Logger(Prefix="=")
        _SummaryLog.Banner([
            "ENERGY SAVINGS SUMMARY",
        ])
        for _, Row in SummaryDf.iterrows():
            print(f"   {Row['Metric']:45s} | {Row['Value']}")
        print("=" * 72)
        print()
        print("  [OK] ALL OUTPUTS GENERATED SUCCESSFULLY")
        print(f"     [FILE] Excel Report : EnergySavingsReport.xlsx")

        # Add chart file names if available
        ChartPaths = Context.get("ChartPaths", {})
        for ChartName, ChartPath in ChartPaths.items():
            print(f"     [FILE] {ChartName:13s}: {os.path.basename(ChartPath)}")
        print("=" * 72)

        Context["SavingsSummary"] = SavingsSummary
        Context["ReportPath"] = FilePath
        return Context


# ── Module-level registration list ──────────────────────────────────────────
PLUGINS = [ReportGeneratorPlugin()]

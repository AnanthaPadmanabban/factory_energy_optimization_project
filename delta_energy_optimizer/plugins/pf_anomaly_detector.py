# -*- coding: utf-8 -*-
"""
PF Anomaly Detector Plugin
====================================
Detects abnormal power factor degradation events using a combination of
Isolation Forest (unsupervised ML) and statistical Z-score analysis.

Details
-------
No published research applies anomaly detection to power factor time-series
in the context of PFC with renewable integration.  This plugin:

- **Isolation Forest**: multivariate anomaly detection across
  (ActivePower, ReactivePower, PowerFactor, RenewablePenetration).
- **Z-Score Analysis**: statistical threshold detection for sudden PF drops.
- **Severity Scoring**: classifies events as *Warning* or *Critical*.
- **Root-Cause Hints**: correlates anomalies with renewable penetration
  and time-of-day patterns.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from delta_energy_optimizer.core.plugin_base import PluginBase
from delta_energy_optimizer.utils.logging import Logger


# ════════════════════════════════════════════════════════════════════════════
#  Core detection functions
# ════════════════════════════════════════════════════════════════════════════

def _IsolationForestDetect(
    Data: pd.DataFrame, FeatureCols: list, Contamination: float = 0.05,
    RandomState: int = 42,
) -> np.ndarray:
    """Run Isolation Forest anomaly detection. Returns -1 for anomalies."""
    Scaler = StandardScaler()
    Features = Scaler.fit_transform(Data[FeatureCols].values)
    Model = IsolationForest(
        contamination=Contamination,
        random_state=RandomState,
        n_estimators=100,
        n_jobs=-1,
    )
    return Model.fit_predict(Features)


def _ZScoreDetect(
    Values: np.ndarray, Threshold: float = 2.5
) -> np.ndarray:
    """Detect anomalies using Z-score. Returns boolean array (True = anomaly)."""
    Mean = np.mean(Values)
    Std = np.std(Values)
    if Std < 1e-8:
        return np.zeros(len(Values), dtype=bool)
    ZScores = np.abs((Values - Mean) / Std)
    return ZScores > Threshold


def _ClassifySeverity(Row: pd.Series) -> str:
    """Classify anomaly severity based on PF deviation."""
    PF = Row["PowerFactor"]
    if PF < 0.65:
        return "Critical"
    elif PF < 0.72:
        return "Warning"
    else:
        return "Minor"


def _InferRootCause(Row: pd.Series) -> str:
    """Provide a root-cause hint based on feature values."""
    Causes = []
    RenPen = Row.get("RenewablePenetration", 0.0)
    Hour = Row["Timestamp"].hour if hasattr(Row["Timestamp"], "hour") else 0

    if RenPen > 0.25:
        Causes.append(f"High renewable penetration ({RenPen:.0%})")
    if 8 <= Hour <= 17:
        Causes.append("Peak production hours — motor inrush")
    if Row["PowerFactor"] < 0.65:
        Causes.append("Severe PF drop — possible capacitor bank failure")
    if Row.get("ReactivePower_kVAR", 0) > 800:
        Causes.append("Excessive reactive power draw")

    return "; ".join(Causes) if Causes else "Unclassified"


# ════════════════════════════════════════════════════════════════════════════
#  Plugin
# ════════════════════════════════════════════════════════════════════════════

class PFAnomalyDetectorPlugin(PluginBase):
    """
    Pipeline plugin: PF anomaly detection using Isolation Forest + Z-score.

    Detects abnormal power factor degradation events and classifies them
    by severity.  Correlates anomalies with renewable penetration and
    time-of-day to provide root-cause hints.
    """

    _Log = Logger(Prefix="ANOMALY")

    @property
    def Name(self) -> str:
        return "PFAnomalyDetector"

    @property
    def Version(self) -> str:
        return "1.0.0"

    @property
    def Description(self) -> str:
        return "Anomaly detection for power factor degradation (Isolation Forest + Z-score)"

    def Validate(self, Context: Dict[str, Any]) -> bool:
        return "PowerData" in Context

    def Execute(self, Context: Dict[str, Any]) -> Dict[str, Any]:
        Config = Context["Config"]
        PowerData = Context["PowerData"].copy()

        # ── Config ──────────────────────────────────────────────────────
        AnomCfg = getattr(Config, "AnomalyDetector", None)
        Contamination = getattr(AnomCfg, "Contamination", 0.05) if AnomCfg else 0.05
        ZThreshold = getattr(AnomCfg, "ZScoreThreshold", 2.5) if AnomCfg else 2.5

        # ── Feature columns ────────────────────────────────────────────
        FeatureCols = ["ActivePower_kW", "ReactivePower_kVAR", "PowerFactor"]
        if "RenewablePenetration" in PowerData.columns:
            FeatureCols.append("RenewablePenetration")

        # ── Isolation Forest ───────────────────────────────────────────
        self._Log.Info("Running Isolation Forest anomaly detection...")
        IFLabels = _IsolationForestDetect(
            PowerData, FeatureCols, Contamination=Contamination
        )
        PowerData["IF_Anomaly"] = (IFLabels == -1)

        # ── Z-Score on PowerFactor ────────────────────────────────────
        self._Log.Info("Running Z-score analysis on PowerFactor...")
        ZAnomalies = _ZScoreDetect(
            PowerData["PowerFactor"].values, Threshold=ZThreshold
        )
        PowerData["ZScore_Anomaly"] = ZAnomalies

        # ── Combined: anomaly if either method flags it ───────────────
        PowerData["IsAnomaly"] = PowerData["IF_Anomaly"] | PowerData["ZScore_Anomaly"]
        AnomalyDf = PowerData[PowerData["IsAnomaly"]].copy()

        # ── Severity & Root Cause ────────────────────────────────────
        if len(AnomalyDf) > 0:
            AnomalyDf["Severity"] = AnomalyDf.apply(_ClassifySeverity, axis=1)
            AnomalyDf["RootCauseHint"] = AnomalyDf.apply(_InferRootCause, axis=1)

            CriticalCount = (AnomalyDf["Severity"] == "Critical").sum()
            WarningCount = (AnomalyDf["Severity"] == "Warning").sum()
            MinorCount = (AnomalyDf["Severity"] == "Minor").sum()
        else:
            CriticalCount = WarningCount = MinorCount = 0

        TotalAnomalies = len(AnomalyDf)
        IFCount = PowerData["IF_Anomaly"].sum()
        ZCount = PowerData["ZScore_Anomaly"].sum()

        # ── Temporal pattern analysis ────────────────────────────────
        if TotalAnomalies > 0 and hasattr(AnomalyDf["Timestamp"].iloc[0], "hour"):
            HourDist = AnomalyDf["Timestamp"].dt.hour.value_counts().sort_index()
            PeakHour = HourDist.idxmax()
        else:
            PeakHour = "N/A"

        # ── Renewable correlation ────────────────────────────────────
        RenCorrelation = "N/A"
        if "RenewablePenetration" in PowerData.columns and TotalAnomalies > 0:
            AvgRenAnomaly = AnomalyDf["RenewablePenetration"].mean()
            AvgRenNormal = PowerData[~PowerData["IsAnomaly"]]["RenewablePenetration"].mean()
            RenCorrelation = f"{AvgRenAnomaly:.2%} (anomaly) vs {AvgRenNormal:.2%} (normal)"

        # ── Log results ──────────────────────────────────────────────
        self._Log.Info(f"Anomaly Detection Results:")
        self._Log.Detail(f"Total anomalies detected : {TotalAnomalies}")
        self._Log.Detail(f"  Isolation Forest flagged: {IFCount}")
        self._Log.Detail(f"  Z-Score flagged         : {ZCount}")
        self._Log.Detail(f"  Critical                : {CriticalCount}")
        self._Log.Detail(f"  Warning                 : {WarningCount}")
        self._Log.Detail(f"  Minor                   : {MinorCount}")
        self._Log.Detail(f"Peak anomaly hour         : {PeakHour}")
        self._Log.Detail(f"Renewable correlation     : {RenCorrelation}")
        self._Log.Blank()

        # ── Summary DataFrame ───────────────────────────────────────
        SummaryDf = pd.DataFrame({
            "Metric": [
                "Total Anomalies Detected",
                "Isolation Forest Detections",
                "Z-Score Detections",
                "Critical Severity",
                "Warning Severity",
                "Minor Severity",
                "Peak Anomaly Hour",
                "Renewable Penetration Correlation",
                "Contamination Parameter",
                "Z-Score Threshold",
            ],
            "Value": [
                str(TotalAnomalies),
                str(IFCount),
                str(ZCount),
                str(CriticalCount),
                str(WarningCount),
                str(MinorCount),
                str(PeakHour),
                RenCorrelation,
                str(Contamination),
                str(ZThreshold),
            ],
        })

        # ── Store in context ────────────────────────────────────────
        Context["AnomalyResults"] = {
            "AnomalyDf": AnomalyDf,
            "SummaryDf": SummaryDf,
            "PowerDataWithAnomalies": PowerData,
            "TotalAnomalies": TotalAnomalies,
        }

        return Context


# ── Module-level registration list ──────────────────────────────────────────
PLUGINS = [PFAnomalyDetectorPlugin()]

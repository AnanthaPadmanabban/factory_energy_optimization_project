# -*- coding: utf-8 -*-
"""
Demand Predictor Plugin
=======================
Machine Learning model to forecast ActivePower_kW based on time-of-day
features.  Uses a RandomForestRegressor for robust, non-linear prediction.

This is a direct extraction of the original ``DemandPredictor`` class —
no logic has been changed.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from delta_energy_optimizer.core.plugin_base import PluginBase
from delta_energy_optimizer.utils.logging import Logger


class DemandPredictor:
    """
    Machine Learning model to forecast ActivePower_kW based on time-of-day features.
    Uses a RandomForestRegressor for robust, non-linear prediction.
    """

    def __init__(self, NEstimators: int = 200, MaxDepth: int = 12,
                 MinSamplesSplit: int = 5, RandomState: int = 42):
        self.Model = RandomForestRegressor(
            n_estimators=NEstimators,
            max_depth=MaxDepth,
            min_samples_split=MinSamplesSplit,
            random_state=RandomState,
            n_jobs=-1,
        )
        self.IsTrained = False
        self.TrainScore = None
        self.TestScore = None
        self.TestMAE = None

    def ExtractFeatures(self, DataFrame: pd.DataFrame) -> pd.DataFrame:
        """Extract time-based features from Timestamp column."""
        Features = pd.DataFrame()
        Features["Hour"] = DataFrame["Timestamp"].dt.hour
        Features["DayOfWeek"] = DataFrame["Timestamp"].dt.dayofweek
        Features["IsWeekend"] = (Features["DayOfWeek"] >= 5).astype(int)
        Features["HourSin"] = np.sin(2 * np.pi * Features["Hour"] / 24)
        Features["HourCos"] = np.cos(2 * np.pi * Features["Hour"] / 24)
        Features["IsPeakHour"] = (
            (Features["Hour"] >= 6) & (Features["Hour"] <= 18)
        ).astype(int)
        Features["DayOfMonth"] = DataFrame["Timestamp"].dt.day
        Features["WeekOfYear"] = (
            DataFrame["Timestamp"].dt.isocalendar().week.astype(int)
        )
        return Features

    def Train(self, DataFrame: pd.DataFrame, TestSize: float = 0.2):
        """Train the demand prediction model."""
        Features = self.ExtractFeatures(DataFrame)
        Target = DataFrame["ActivePower_kW"].values

        XTrain, XTest, YTrain, YTest = train_test_split(
            Features, Target, test_size=TestSize, random_state=42
        )

        self.Model.fit(XTrain, YTrain)
        self.IsTrained = True

        # ── Evaluate ────────────────────────────────────────────────────
        TrainPredictions = self.Model.predict(XTrain)
        TestPredictions = self.Model.predict(XTest)

        self.TrainScore = r2_score(YTrain, TrainPredictions)
        self.TestScore = r2_score(YTest, TestPredictions)
        self.TestMAE = mean_absolute_error(YTest, TestPredictions)

        _Log = Logger(Prefix="AI")
        _Log.Info("DemandPredictor - Training Results")
        _Log.Detail(f"Train R² Score : {self.TrainScore:.4f}")
        _Log.Detail(f"Test  R² Score : {self.TestScore:.4f}")
        _Log.Detail(f"Test  MAE      : {self.TestMAE:.2f} kW")
        _Log.Blank()

        # ── Feature Importance ──────────────────────────────────────────
        Importances = self.Model.feature_importances_
        FeatureNames = Features.columns
        _Log.Detail("Feature Importances:")
        ImportanceDf = pd.DataFrame({
            "Feature": FeatureNames,
            "Importance": Importances,
        }).sort_values("Importance", ascending=False)

        for _, Row in ImportanceDf.iterrows():
            Bar = "#" * int(Row["Importance"] * 40)
            print(f"     {Row['Feature']:15s} | {Row['Importance']:.4f} {Bar}")
        _Log.Blank()

        return XTest, YTest, TestPredictions

    def Predict(self, DataFrame: pd.DataFrame) -> np.ndarray:
        """Predict demand for new data."""
        if not self.IsTrained:
            raise RuntimeError(
                "Model has not been trained yet. Call Train() first."
            )
        Features = self.ExtractFeatures(DataFrame)
        return self.Model.predict(Features)


class DemandPredictorPlugin(PluginBase):
    """Pipeline plugin wrapper for the DemandPredictor model."""

    # ------------------------------------------------------------------
    #  Identity
    # ------------------------------------------------------------------

    @property
    def Name(self) -> str:
        return "DemandPredictor"

    @property
    def Version(self) -> str:
        return "1.0.0"

    @property
    def Description(self) -> str:
        return "ML-based demand prediction (Random Forest)"

    # ------------------------------------------------------------------
    #  Lifecycle
    # ------------------------------------------------------------------

    def Validate(self, Context: Dict[str, Any]) -> bool:
        return "PowerData" in Context

    def Execute(self, Context: Dict[str, Any]) -> Dict[str, Any]:
        Config = Context["Config"]
        ModelCfg = Config.Model

        Predictor = DemandPredictor(
            NEstimators=ModelCfg.NEstimators,
            MaxDepth=ModelCfg.MaxDepth,
            MinSamplesSplit=ModelCfg.MinSamplesSplit,
            RandomState=ModelCfg.RandomState,
        )
        XTest, YTest, YPredicted = Predictor.Train(
            Context["PowerData"], TestSize=ModelCfg.TestSize
        )

        Context["Predictor"] = Predictor
        Context["XTest"] = XTest
        Context["YTest"] = YTest
        Context["YPredicted"] = YPredicted
        return Context


# ── Module-level registration list ──────────────────────────────────────────
PLUGINS = [DemandPredictorPlugin()]

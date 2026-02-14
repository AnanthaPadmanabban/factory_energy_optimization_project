# -*- coding: utf-8 -*-
"""
Configuration Loader
====================
Loads settings from ``config.yaml`` into a typed dataclass with sensible
defaults that match the original hardcoded constants.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

import yaml


@dataclass
class ModelConfig:
    """Hyperparameters for the Random Forest demand predictor."""

    NEstimators: int = 200
    MaxDepth: int = 12
    MinSamplesSplit: int = 5
    TestSize: float = 0.2
    RandomState: int = 42


@dataclass
class AppConfig:
    """Top-level application configuration."""

    NumRows: int = 1000
    TargetPowerFactor: float = 0.98
    ElectricityRatePerKwh: float = 0.12
    DemandChargePerKva: float = 15.0
    OutputDir: str = "."
    Model: ModelConfig = field(default_factory=ModelConfig)
    Pipeline: List[str] = field(default_factory=lambda: [
        "DataGenerator",
        "DemandPredictor",
        "PowerFactorOptimizer",
        "Visualizer",
        "ReportGenerator",
    ])


def LoadConfig(ConfigPath: str | None = None) -> AppConfig:
    """
    Load configuration from a YAML file.

    Falls back to defaults if the file is not found.

    Args:
        ConfigPath: Absolute or relative path to ``config.yaml``.
                    When *None*, searches the current working directory and
                    the package root.

    Returns:
        Populated :class:`AppConfig` instance.
    """
    SearchPaths = []
    if ConfigPath is not None:
        SearchPaths.append(ConfigPath)

    # Default search locations
    SearchPaths.append(os.path.join(os.getcwd(), "config.yaml"))
    SearchPaths.append(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")
    )

    RawData: dict = {}
    for Path in SearchPaths:
        if os.path.isfile(Path):
            with open(Path, "r", encoding="utf-8") as Fh:
                RawData = yaml.safe_load(Fh) or {}
            break

    # --- Build ModelConfig ---------------------------------------------------
    ModelRaw = RawData.get("model", {})
    Model = ModelConfig(
        NEstimators=ModelRaw.get("n_estimators", 200),
        MaxDepth=ModelRaw.get("max_depth", 12),
        MinSamplesSplit=ModelRaw.get("min_samples_split", 5),
        TestSize=ModelRaw.get("test_size", 0.2),
        RandomState=ModelRaw.get("random_state", 42),
    )

    # --- Build AppConfig -----------------------------------------------------
    Config = AppConfig(
        NumRows=RawData.get("num_rows", 1000),
        TargetPowerFactor=RawData.get("target_power_factor", 0.98),
        ElectricityRatePerKwh=RawData.get("electricity_rate_per_kwh", 0.12),
        DemandChargePerKva=RawData.get("demand_charge_per_kva", 15.0),
        OutputDir=RawData.get("output_dir", "."),
        Model=Model,
        Pipeline=RawData.get("pipeline", [
            "DataGenerator",
            "DemandPredictor",
            "PowerFactorOptimizer",
            "Visualizer",
            "ReportGenerator",
        ]),
    )

    return Config

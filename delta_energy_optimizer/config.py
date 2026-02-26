# -*- coding: utf-8 -*-
"""
Configuration Loader
====================
Loads settings from ``config.yaml`` into typed dataclasses with sensible
defaults that match the original hardcoded constants.

Extended with:
- ``RenewableConfig`` — solar/wind capacity settings
- ``DeepModelConfig`` — LSTM/Transformer hyperparameters
- ``RLControllerConfig`` — DQN agent hyperparameters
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
class RenewableConfig:
    """Settings for renewable energy generation simulation."""

    SolarCapacity_kW: float = 200.0
    WindCapacity_kW: float = 150.0
    CloudCoverFactor: float = 0.3


@dataclass
class DeepModelConfig:
    """Hyperparameters for LSTM and Transformer demand predictors."""

    LSTMHiddenSize: int = 64
    LSTMNumLayers: int = 2
    TransformerHeads: int = 4
    SequenceLength: int = 24
    Epochs: int = 50
    LearningRate: float = 0.001
    BatchSize: int = 32


@dataclass
class RLControllerConfig:
    """Hyperparameters for the DQN capacitor switching agent."""

    Episodes: int = 200
    Gamma: float = 0.99
    EpsilonStart: float = 1.0
    EpsilonEnd: float = 0.05
    EpsilonDecay: float = 0.995
    LearningRate: float = 0.001
    ReplayBufferSize: int = 10000
    BatchSize: int = 64
    CapacitorStep_kVAR: float = 50.0
    MaxCapacitor_kVAR: float = 500.0


@dataclass
class AppConfig:
    """Top-level application configuration."""

    NumRows: int = 1000
    TargetPowerFactor: float = 0.98
    ElectricityRatePerKwh: float = 0.12
    DemandChargePerKva: float = 15.0
    OutputDir: str = "."
    Model: ModelConfig = field(default_factory=ModelConfig)
    Renewable: RenewableConfig = field(default_factory=RenewableConfig)
    DeepModel: DeepModelConfig = field(default_factory=DeepModelConfig)
    RLController: RLControllerConfig = field(default_factory=RLControllerConfig)
    Pipeline: List[str] = field(default_factory=lambda: [
        "DataGenerator",
        "DemandPredictor",
        "DeepDemandPredictor",
        "PowerFactorOptimizer",
        "RLCapacitorController",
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

    # --- Build RenewableConfig -----------------------------------------------
    RenRaw = RawData.get("renewable", {})
    Renewable = RenewableConfig(
        SolarCapacity_kW=RenRaw.get("solar_capacity_kw", 200.0),
        WindCapacity_kW=RenRaw.get("wind_capacity_kw", 150.0),
        CloudCoverFactor=RenRaw.get("cloud_cover_factor", 0.3),
    )

    # --- Build DeepModelConfig -----------------------------------------------
    DLRaw = RawData.get("deep_model", {})
    DeepModel = DeepModelConfig(
        LSTMHiddenSize=DLRaw.get("lstm_hidden_size", 64),
        LSTMNumLayers=DLRaw.get("lstm_num_layers", 2),
        TransformerHeads=DLRaw.get("transformer_heads", 4),
        SequenceLength=DLRaw.get("sequence_length", 24),
        Epochs=DLRaw.get("epochs", 50),
        LearningRate=DLRaw.get("learning_rate", 0.001),
        BatchSize=DLRaw.get("batch_size", 32),
    )

    # --- Build RLControllerConfig --------------------------------------------
    RLRaw = RawData.get("rl_controller", {})
    RLController = RLControllerConfig(
        Episodes=RLRaw.get("episodes", 200),
        Gamma=RLRaw.get("gamma", 0.99),
        EpsilonStart=RLRaw.get("epsilon_start", 1.0),
        EpsilonEnd=RLRaw.get("epsilon_end", 0.05),
        EpsilonDecay=RLRaw.get("epsilon_decay", 0.995),
        LearningRate=RLRaw.get("learning_rate", 0.001),
        ReplayBufferSize=RLRaw.get("replay_buffer_size", 10000),
        BatchSize=RLRaw.get("batch_size", 64),
        CapacitorStep_kVAR=RLRaw.get("capacitor_step_kvar", 50.0),
        MaxCapacitor_kVAR=RLRaw.get("max_capacitor_kvar", 500.0),
    )

    # --- Build AppConfig -----------------------------------------------------
    Config = AppConfig(
        NumRows=RawData.get("num_rows", 1000),
        TargetPowerFactor=RawData.get("target_power_factor", 0.98),
        ElectricityRatePerKwh=RawData.get("electricity_rate_per_kwh", 0.12),
        DemandChargePerKva=RawData.get("demand_charge_per_kva", 15.0),
        OutputDir=RawData.get("output_dir", "."),
        Model=Model,
        Renewable=Renewable,
        DeepModel=DeepModel,
        RLController=RLController,
        Pipeline=RawData.get("pipeline", [
            "DataGenerator",
            "DemandPredictor",
            "DeepDemandPredictor",
            "PowerFactorOptimizer",
            "RLCapacitorController",
            "Visualizer",
            "ReportGenerator",
        ]),
    )

    return Config

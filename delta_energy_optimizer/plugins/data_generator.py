# -*- coding: utf-8 -*-
"""
Data Generator Plugin
=====================
Generates synthetic factory power consumption data with realistic
day/night variation, weekend reduction, and random fluctuations.

This is a direct extraction of the original ``GenerateSyntheticData()``
function — no logic has been changed.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any, Dict

import numpy as np
import pandas as pd

from delta_energy_optimizer.core.plugin_base import PluginBase
from delta_energy_optimizer.utils.logging import Logger


class DataGeneratorPlugin(PluginBase):
    """Generate realistic factory power consumption data."""

    _Log = Logger(Prefix="OK")

    # ------------------------------------------------------------------
    #  Identity
    # ------------------------------------------------------------------

    @property
    def Name(self) -> str:
        return "DataGenerator"

    @property
    def Version(self) -> str:
        return "1.0.0"

    @property
    def Description(self) -> str:
        return "Synthetic factory power data generation"

    # ------------------------------------------------------------------
    #  Execution
    # ------------------------------------------------------------------

    def Execute(self, Context: Dict[str, Any]) -> Dict[str, Any]:
        Config = Context["Config"]
        NumRows = Config.NumRows

        np.random.seed(42)

        StartTime = datetime(2025, 1, 1, 0, 0, 0)
        Timestamps = [StartTime + timedelta(hours=i) for i in range(NumRows)]

        ActivePowerList = []
        ReactivePowerList = []
        PowerFactorList = []

        for Ts in Timestamps:
            Hour = Ts.hour
            DayOfWeek = Ts.weekday()  # 0=Mon, 6=Sun
            IsWeekend = 1 if DayOfWeek >= 5 else 0

            # ── Base load profile (kW) ──────────────────────────────────
            if 6 <= Hour <= 18:
                # Peak production hours
                BasePower = 800 + 200 * math.sin(math.pi * (Hour - 6) / 12)
            elif 18 < Hour <= 22:
                # Evening wind-down
                BasePower = 600 - 50 * (Hour - 18)
            else:
                # Night / minimal operations
                BasePower = 300 + 50 * math.sin(math.pi * Hour / 6)

            # Weekend reduction (~40% lower)
            if IsWeekend:
                BasePower *= 0.6

            # Random noise (machinery startups, variable loads)
            Noise = np.random.normal(0, 40)
            ActivePower = max(100, BasePower + Noise)

            # ── Power Factor (intentionally sub-optimal) ────────────────
            # Industrial motors typically run at 0.70 – 0.92
            if 8 <= Hour <= 17:
                # Heavy motor loads during production → lower PF
                PowerFactor = np.random.uniform(0.70, 0.85)
            else:
                # Lighter loads → slightly better PF
                PowerFactor = np.random.uniform(0.82, 0.95)

            # ── Reactive Power from power triangle ──────────────────────
            # P = S * PF  →  S = P / PF
            # Q = sqrt(S² - P²)
            ApparentPower = ActivePower / PowerFactor
            ReactivePower = math.sqrt(ApparentPower**2 - ActivePower**2)

            ActivePowerList.append(round(ActivePower, 2))
            ReactivePowerList.append(round(ReactivePower, 2))
            PowerFactorList.append(round(PowerFactor, 4))

        DataDict = {
            "Timestamp": Timestamps,
            "ActivePower_kW": ActivePowerList,
            "ReactivePower_kVAR": ReactivePowerList,
            "PowerFactor": PowerFactorList,
        }

        DataFrame = pd.DataFrame(DataDict)

        self._Log.Info(f"Generated {len(DataFrame)} rows of synthetic power data.")
        self._Log.Detail(
            f"Active Power  : {DataFrame['ActivePower_kW'].min():.1f}"
            f" – {DataFrame['ActivePower_kW'].max():.1f} kW"
        )
        self._Log.Detail(
            f"Reactive Power: {DataFrame['ReactivePower_kVAR'].min():.1f}"
            f" – {DataFrame['ReactivePower_kVAR'].max():.1f} kVAR"
        )
        self._Log.Detail(
            f"Power Factor  : {DataFrame['PowerFactor'].min():.4f}"
            f" – {DataFrame['PowerFactor'].max():.4f}"
        )
        self._Log.Blank()

        Context["PowerData"] = DataFrame
        return Context


# ── Module-level registration list ──────────────────────────────────────────
PLUGINS = [DataGeneratorPlugin()]

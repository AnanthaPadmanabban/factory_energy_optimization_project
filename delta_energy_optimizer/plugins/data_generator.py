# -*- coding: utf-8 -*-
"""
Data Generator Plugin
=====================
Generates synthetic factory power consumption data with realistic
day/night variation, weekend reduction, random fluctuations, and
**renewable energy sources** (solar + wind).

Renewable Integration
-----------------------------
- Solar power follows a sinusoidal irradiance model with cloud-cover noise.
- Wind power uses a Weibull-distributed wind-speed model with cubic power law.
- Inverter-coupled renewables inject harmonics that *degrade* the power factor
  under high renewable-penetration conditions—mirroring real-world behaviour.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any, Dict

import numpy as np
import pandas as pd

from delta_energy_optimizer.core.plugin_base import PluginBase
from delta_energy_optimizer.utils.logging import Logger


# ─── Renewable-energy helper functions ──────────────────────────────────────

def _SolarPower(Hour: int, Capacity_kW: float, CloudFactor: float) -> float:
    """
    Model solar output using a sinusoidal irradiance curve.

    Output is zero at night (before 6 AM / after 18 PM), peaks at noon,
    and is attenuated by a random cloud-cover factor.
    """
    if Hour < 6 or Hour > 18:
        return 0.0
    # Normalised irradiance: sin curve peaking at noon
    Irradiance = math.sin(math.pi * (Hour - 6) / 12)
    # Cloud attenuation + noise
    CloudNoise = 1 - CloudFactor * np.random.uniform(0, 1)
    return max(0.0, Capacity_kW * Irradiance * CloudNoise)


def _WindPower(Capacity_kW: float) -> float:
    """
    Model wind output via Weibull-distributed wind speed + cubic power law.

    Wind speeds are drawn from a Weibull distribution (shape=2, scale=7 m/s).
    Power is proportional to v³ (capped at rated capacity).
    Cut-in speed = 3 m/s, cut-out speed = 25 m/s.
    """
    WindSpeed = np.random.weibull(2) * 7  # scale=7 m/s
    CutIn, CutOut, Rated = 3.0, 25.0, 12.0

    if WindSpeed < CutIn or WindSpeed > CutOut:
        return 0.0
    if WindSpeed >= Rated:
        return Capacity_kW
    # Cubic law normalised to rated speed
    return Capacity_kW * ((WindSpeed - CutIn) / (Rated - CutIn)) ** 3


class DataGeneratorPlugin(PluginBase):
    """Generate realistic factory power consumption data with renewables."""

    _Log = Logger(Prefix="OK")

    # ------------------------------------------------------------------
    #  Identity
    # ------------------------------------------------------------------

    @property
    def Name(self) -> str:
        return "DataGenerator"

    @property
    def Version(self) -> str:
        return "2.0.0"

    @property
    def Description(self) -> str:
        return "Synthetic factory power data generation with renewables"

    # ------------------------------------------------------------------
    #  Execution
    # ------------------------------------------------------------------

    def Execute(self, Context: Dict[str, Any]) -> Dict[str, Any]:
        Config = Context["Config"]
        NumRows = Config.NumRows

        # Renewable config (with safe defaults)
        RenCfg = getattr(Config, "Renewable", None)
        SolarCap = getattr(RenCfg, "SolarCapacity_kW", 200) if RenCfg else 200
        WindCap = getattr(RenCfg, "WindCapacity_kW", 150) if RenCfg else 150
        CloudFactor = getattr(RenCfg, "CloudCoverFactor", 0.3) if RenCfg else 0.3

        np.random.seed(42)

        StartTime = datetime(2025, 1, 1, 0, 0, 0)
        Timestamps = [StartTime + timedelta(hours=i) for i in range(NumRows)]

        ActivePowerList = []
        ReactivePowerList = []
        PowerFactorList = []
        SolarPowerList = []
        WindPowerList = []
        RenewablePenetrationList = []

        for Ts in Timestamps:
            Hour = Ts.hour
            DayOfWeek = Ts.weekday()  # 0=Mon, 6=Sun
            IsWeekend = 1 if DayOfWeek >= 5 else 0

            # ── Base load profile (kW) ──────────────────────────────────
            if 6 <= Hour <= 18:
                BasePower = 800 + 200 * math.sin(math.pi * (Hour - 6) / 12)
            elif 18 < Hour <= 22:
                BasePower = 600 - 50 * (Hour - 18)
            else:
                BasePower = 300 + 50 * math.sin(math.pi * Hour / 6)

            if IsWeekend:
                BasePower *= 0.6

            Noise = np.random.normal(0, 40)
            ActivePower = max(100, BasePower + Noise)

            # ── Renewable Generation ────────────────────────────────────
            Solar = _SolarPower(Hour, SolarCap, CloudFactor)
            Wind = _WindPower(WindCap)
            TotalRenewable = Solar + Wind
            Penetration = min(TotalRenewable / max(ActivePower, 1.0), 1.0)

            # ── Power Factor ────────────────────────────────────────────
            # Base PF from industrial motors
            if 8 <= Hour <= 17:
                BasePF = np.random.uniform(0.70, 0.85)
            else:
                BasePF = np.random.uniform(0.82, 0.95)

            # Renewable inverters inject harmonics → PF degrades under
            # high penetration (up to 0.08 PF drop at 100% penetration)
            InverterPFDrop = 0.08 * Penetration * np.random.uniform(0.5, 1.0)
            PowerFactor = max(0.60, BasePF - InverterPFDrop)

            # ── Reactive Power from power triangle ──────────────────────
            ApparentPower = ActivePower / PowerFactor
            ReactivePower = math.sqrt(ApparentPower**2 - ActivePower**2)

            ActivePowerList.append(round(ActivePower, 2))
            ReactivePowerList.append(round(ReactivePower, 2))
            PowerFactorList.append(round(PowerFactor, 4))
            SolarPowerList.append(round(Solar, 2))
            WindPowerList.append(round(Wind, 2))
            RenewablePenetrationList.append(round(Penetration, 4))

        DataDict = {
            "Timestamp": Timestamps,
            "ActivePower_kW": ActivePowerList,
            "ReactivePower_kVAR": ReactivePowerList,
            "PowerFactor": PowerFactorList,
            "SolarPower_kW": SolarPowerList,
            "WindPower_kW": WindPowerList,
            "RenewablePenetration": RenewablePenetrationList,
        }

        DataFrame = pd.DataFrame(DataDict)
        # Net load = factory demand minus renewable generation
        DataFrame["NetLoad_kW"] = (
            DataFrame["ActivePower_kW"]
            - DataFrame["SolarPower_kW"]
            - DataFrame["WindPower_kW"]
        ).clip(lower=0)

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
        self._Log.Detail(
            f"Solar Output  : {DataFrame['SolarPower_kW'].min():.1f}"
            f" – {DataFrame['SolarPower_kW'].max():.1f} kW  (cap={SolarCap})"
        )
        self._Log.Detail(
            f"Wind Output   : {DataFrame['WindPower_kW'].min():.1f}"
            f" – {DataFrame['WindPower_kW'].max():.1f} kW  (cap={WindCap})"
        )
        self._Log.Detail(
            f"Renewable Pen.: {DataFrame['RenewablePenetration'].min():.2%}"
            f" – {DataFrame['RenewablePenetration'].max():.2%}"
        )
        self._Log.Blank()

        Context["PowerData"] = DataFrame
        return Context


# ── Module-level registration list ──────────────────────────────────────────
PLUGINS = [DataGeneratorPlugin()]

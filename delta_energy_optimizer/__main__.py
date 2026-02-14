# -*- coding: utf-8 -*-
"""
Entry Point
===========
Allows running the optimizer with::

    python -m delta_energy_optimizer

Orchestrates the full pipeline: data generation → demand prediction →
power factor optimization → visualization → reporting.
"""

from __future__ import annotations

import sys
import io
import os
import warnings

import matplotlib.pyplot as plt

from delta_energy_optimizer.config import LoadConfig
from delta_energy_optimizer.core.pipeline import Pipeline
from delta_energy_optimizer.core.registry import PluginRegistry
from delta_energy_optimizer.utils.logging import Logger


# ─── How This Reduces Maximum Demand Charges ────────────────────────────────
EXPLANATION = """


  Utilities charge factories based on APPARENT POWER (kVA), not just 
  real power (kW). When the Power Factor is low (e.g., 0.75), the factory 
  draws more current than necessary, inflating the apparent power (kVA) 
  reading that the utility meter records.

  PROBLEM:
  --------
  A factory consuming 800 kW at PF = 0.75 has:
    Apparent Power = 800 / 0.75 = 1,066.7 kVA
    Reactive Power = sqrt(1066.7² - 800²) = 706.9 kVAR
    
  The utility bills for 1,066.7 kVA — far more than the actual 800 kW 
  being used productively.

  SOLUTION (Capacitor Bank Compensation):
  ---------------------------------------
  By installing capacitor banks to supply reactive power locally, the 
  factory corrects its PF to 0.98:
    New Apparent Power = 800 / 0.98 = 816.3 kVA
    Capacitor Required = 800 × (tan(acos(0.75)) - tan(acos(0.98)))
                       = 800 × (0.8819 - 0.2030) = 543.1 kVAR
    
  SAVINGS:
    Demand Reduction   = 1,066.7 - 816.3 = 250.4 kVA
    Monthly Savings     = 250.4 × $15/kVA = $3,756/month
    Annual Savings     ≈ $45,072/year

  ADDITIONAL BENEFITS:
  - Reduced I²R line losses (lower current = less heat loss)
  - Improved voltage regulation across the plant
  - Extended equipment lifespan (motors, transformers)
  - Avoided utility PF penalty charges
  - Freed-up transformer and cable capacity

  The AI DemandPredictor adds value by forecasting peak demand windows, 
  enabling PROACTIVE capacitor switching rather than reactive corrections. 
  This ensures optimal compensation during high-load production shifts 
  while avoiding over-compensation during light-load periods.
================================================================================
"""


def Main(ConfigPath: str | None = None) -> None:
    """
    Orchestrate the full energy optimization pipeline.

    Args:
        ConfigPath: Optional path to ``config.yaml``. When *None*, the
                    default search logic in :func:`LoadConfig` is used.
    """
    # ── Encoding safety (Windows) ───────────────────────────────────────
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    warnings.filterwarnings("ignore")

    # ── Load Configuration ──────────────────────────────────────────────
    Config = LoadConfig(ConfigPath)

    # Resolve output directory relative to the script location
    if not os.path.isabs(Config.OutputDir):
        Config.OutputDir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            Config.OutputDir,
        )

    Log = Logger(Prefix="MAIN")

    # ── Banner ──────────────────────────────────────────────────────────
    Log.Banner([
        "FACTORY ENERGY LOAD SIMULATOR & OPTIMIZER",
        "Delta Electronics - Power Systems Engineering Demo",
    ])
    Log.Blank()

    # ── Discover & Register Plugins ─────────────────────────────────────
    Registry = PluginRegistry()
    Registry.AutoDiscover()

    # ── Build Pipeline Context ──────────────────────────────────────────
    InitialContext = {"Config": Config}

    def _BeforeStage(PluginName: str, StepIndex: int) -> None:
        Log.Header(f"STEP {StepIndex}: {PluginName}")

    Pipe = Pipeline(
        Registry=Registry,
        InitialContext=InitialContext,
        BeforeStage=_BeforeStage,
    )

    # ── Execute ─────────────────────────────────────────────────────────
    Pipe.Run(Config.Pipeline)

    # ── Display all charts interactively ────────────────────────────────
    print("\n  Displaying charts... Close the plot windows to continue.")
    plt.show()

    # ── Explanation ─────────────────────────────────────────────────────
    print(EXPLANATION)


def main() -> None:
    """Console script entry point (lowercase for setuptools compatibility)."""
    Main()


if __name__ == "__main__":
    main()

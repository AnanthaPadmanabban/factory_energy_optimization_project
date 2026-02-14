# -*- coding: utf-8 -*-
"""
================================================================================
  Factory Energy Load Simulator & Optimizer
  ------------------------------------------
  Delta Electronics — Power Systems & Data Science Demo
  
  This script is a **backward-compatible wrapper** around the refactored
  plugin-based package.  Running ``python FactoryEnergyOptimizer.py``
  produces the same output as the original monolithic script.
  
  For detailed architecture, see the ``delta_energy_optimizer`` package.
================================================================================
"""

from delta_energy_optimizer.__main__ import Main


if __name__ == "__main__":
    Main()

# -*- coding: utf-8 -*-
"""
Pipeline Orchestrator
=====================
Executes an ordered sequence of plugins, threading a shared context
dictionary through each stage.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from delta_energy_optimizer.core.plugin_base import PluginBase
from delta_energy_optimizer.core.registry import PluginRegistry
from delta_energy_optimizer.utils.logging import Logger


class Pipeline:
    """
    Sequential plugin executor.

    Usage::

        Pipe = Pipeline(Registry, Config)
        Pipe.Run(["DataGenerator", "DemandPredictor", ...])
    """

    def __init__(
        self,
        Registry: PluginRegistry,
        InitialContext: Dict[str, Any] | None = None,
        BeforeStage: Optional[Callable[[str, int], None]] = None,
        AfterStage: Optional[Callable[[str, int], None]] = None,
    ) -> None:
        """
        Args:
            Registry:       Plugin registry to resolve names from.
            InitialContext: Optional seed data for the context dictionary.
            BeforeStage:    Optional callback ``(PluginName, StepIndex) → None``
                            invoked *before* each plugin executes.
            AfterStage:     Optional callback ``(PluginName, StepIndex) → None``
                            invoked *after* each plugin executes.
        """
        self.Registry = Registry
        self.Context: Dict[str, Any] = InitialContext or {}
        self._BeforeStage = BeforeStage
        self._AfterStage = AfterStage
        self._Log = Logger(Prefix="PIPELINE")

    # ------------------------------------------------------------------
    #  Execution
    # ------------------------------------------------------------------

    def Run(self, PluginNames: List[str]) -> Dict[str, Any]:
        """
        Execute the listed plugins in order.

        Args:
            PluginNames: Ordered list of registered plugin names.

        Returns:
            The final context dictionary after all stages.

        Raises:
            KeyError:    If a plugin name is not found in the registry.
            RuntimeError: If a plugin's ``Validate`` check fails.
        """
        TotalSteps = len(PluginNames)

        for Idx, Name in enumerate(PluginNames, start=1):
            Plugin: PluginBase | None = self.Registry.GetPlugin(Name)
            if Plugin is None:
                raise KeyError(
                    f"Plugin '{Name}' not found in registry. "
                    f"Available: {self.Registry.ListPluginNames()}"
                )

            # --- Before hook -------------------------------------------------
            if self._BeforeStage:
                self._BeforeStage(Name, Idx)

            # --- Validation --------------------------------------------------
            if not Plugin.Validate(self.Context):
                raise RuntimeError(
                    f"Validation failed for plugin '{Name}'. "
                    f"Check that all required context keys are present."
                )

            # --- Execution ---------------------------------------------------
            self._Log.Info(f"[{Idx}/{TotalSteps}] Running {Plugin!r}")
            self.Context = Plugin.Execute(self.Context)

            # --- After hook --------------------------------------------------
            if self._AfterStage:
                self._AfterStage(Name, Idx)

        self._Log.Info("Pipeline completed successfully.")
        return self.Context

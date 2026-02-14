# -*- coding: utf-8 -*-
"""
Plugin Registry
===============
Central registry for discovering, registering, and retrieving plugins.
Supports both manual registration and automatic discovery from the
``plugins`` sub-package.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Dict, List, Optional

from delta_energy_optimizer.core.plugin_base import PluginBase


class PluginRegistry:
    """
    Maintains an ordered mapping of plugin names → plugin instances.

    Usage::

        Registry = PluginRegistry()
        Registry.AutoDiscover()           # scan plugins/ package
        Registry.Register(MyPlugin())     # or register manually
        Plugin = Registry.GetPlugin("DataGenerator")
    """

    def __init__(self) -> None:
        self._Plugins: Dict[str, PluginBase] = {}

    # ------------------------------------------------------------------
    #  Registration
    # ------------------------------------------------------------------

    def Register(self, Plugin: PluginBase) -> None:
        """
        Add a plugin instance to the registry.

        Raises:
            TypeError:  If *Plugin* does not extend :class:`PluginBase`.
            ValueError: If a plugin with the same name is already registered.
        """
        if not isinstance(Plugin, PluginBase):
            raise TypeError(
                f"Expected a PluginBase subclass, got {type(Plugin).__name__}"
            )
        if Plugin.Name in self._Plugins:
            raise ValueError(
                f"Plugin '{Plugin.Name}' is already registered."
            )
        self._Plugins[Plugin.Name] = Plugin

    # ------------------------------------------------------------------
    #  Lookup
    # ------------------------------------------------------------------

    def GetPlugin(self, Name: str) -> Optional[PluginBase]:
        """Retrieve a plugin by its registered name, or ``None``."""
        return self._Plugins.get(Name)

    def ListPlugins(self) -> List[PluginBase]:
        """Return all registered plugins in insertion order."""
        return list(self._Plugins.values())

    def ListPluginNames(self) -> List[str]:
        """Return all registered plugin names."""
        return list(self._Plugins.keys())

    # ------------------------------------------------------------------
    #  Auto-discovery
    # ------------------------------------------------------------------

    def AutoDiscover(self) -> None:
        """
        Import every module inside ``delta_energy_optimizer.plugins`` and
        register any :class:`PluginBase` subclass found at module level.

        Each plugin module is expected to expose a module-level list named
        ``PLUGINS`` containing instantiated plugin objects.  Example::

            # plugins/data_generator.py
            PLUGINS = [DataGeneratorPlugin()]
        """
        import delta_energy_optimizer.plugins as PluginsPkg

        for Importer, ModuleName, IsPkg in pkgutil.iter_modules(PluginsPkg.__path__):
            Module = importlib.import_module(
                f"delta_energy_optimizer.plugins.{ModuleName}"
            )
            PluginList = getattr(Module, "PLUGINS", [])
            for Plugin in PluginList:
                if isinstance(Plugin, PluginBase) and Plugin.Name not in self._Plugins:
                    self.Register(Plugin)

    # ------------------------------------------------------------------
    #  Dunder helpers
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._Plugins)

    def __contains__(self, Name: str) -> bool:
        return Name in self._Plugins

    def __repr__(self) -> str:
        Names = ", ".join(self._Plugins.keys())
        return f"<PluginRegistry [{Names}]>"

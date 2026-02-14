# -*- coding: utf-8 -*-
"""
Plugin Base Class
=================
Abstract base class that every plugin must implement.
Provides the contract for the plugin lifecycle.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict


class PluginBase(ABC):
    """
    Abstract base class for all pipeline plugins.

    Every plugin receives a shared *Context* dictionary at execution time.
    Plugins read their inputs from the context and write their outputs back
    into it, enabling a clean data-flow between pipeline stages.

    Subclasses **must** implement:
        - ``Name``    (property) — unique human-readable identifier
        - ``Version`` (property) — semantic version string
        - ``Execute`` (method)   — the plugin's core logic
    """

    # ------------------------------------------------------------------
    #  Identity
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def Name(self) -> str:
        """Return the unique name of this plugin (used for registry lookup)."""
        ...

    @property
    @abstractmethod
    def Version(self) -> str:
        """Return the semantic version of this plugin."""
        ...

    @property
    def Description(self) -> str:
        """Optional one-line description shown in logs."""
        return ""

    # ------------------------------------------------------------------
    #  Lifecycle
    # ------------------------------------------------------------------

    def Validate(self, Context: Dict[str, Any]) -> bool:
        """
        Pre-flight check executed before ``Execute``.

        Override this to verify that required keys exist in *Context*
        or that external resources are available.

        Returns:
            ``True`` if the plugin is ready to run.
        """
        return True

    @abstractmethod
    def Execute(self, Context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run the plugin's core logic.

        Args:
            Context: Mutable dictionary shared across all pipeline stages.

        Returns:
            The (potentially modified) *Context* dictionary.
        """
        ...

    # ------------------------------------------------------------------
    #  Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"<Plugin: {self.Name} v{self.Version}>"

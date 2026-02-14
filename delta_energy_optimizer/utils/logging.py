# -*- coding: utf-8 -*-
"""
Centralised Logging
===================
Thin wrapper around ``print()`` that preserves the exact console output
format of the original monolithic script (``[OK]``, ``[AI]``, ``[CHART]``,
``[REPORT]`` prefixes).

A future iteration could swap this for Python's standard ``logging`` module
without touching individual plugins.
"""

from __future__ import annotations


class Logger:
    """
    Simple tagged logger that mirrors the original script's output style.

    Usage::

        Log = Logger(Prefix="AI")
        Log.Info("DemandPredictor - Training Results")
        # prints: [AI] DemandPredictor - Training Results
    """

    def __init__(self, Prefix: str = "INFO") -> None:
        self.Prefix = Prefix

    def Info(self, Message: str) -> None:
        """Print an informational message with the configured prefix."""
        print(f"[{self.Prefix}] {Message}")

    def Detail(self, Message: str) -> None:
        """Print a detail line (indented, no prefix)."""
        print(f"   {Message}")

    def Header(self, Title: str, Char: str = "-", Width: int = 72) -> None:
        """Print a section header matching the original script's style."""
        print(Char * Width)
        print(f"  {Title}")
        print(Char * Width)

    def Banner(self, Lines: list[str], Char: str = "=", Width: int = 72) -> None:
        """Print a multi-line banner (used for opening/closing blocks)."""
        print(Char * Width)
        for Line in Lines:
            print(f"  {Line}")
        print(Char * Width)

    def Blank(self) -> None:
        """Print an empty line."""
        print()

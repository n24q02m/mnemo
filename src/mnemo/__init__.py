"""Mnemo MCP Server - Persistent AI memory with hybrid search."""

from __future__ import annotations

from importlib.metadata import version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mnemo.server import main

try:
    __version__ = version("n24q02m-mnemo")
except Exception:
    __version__ = version("mnemo-mcp")
__all__ = ["main", "__version__"]


def __getattr__(name: str) -> object:
    if name == "main":
        from mnemo.server import main as server_main

        return server_main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

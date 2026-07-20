"""LangGraph ensemble data-labeling Harness demo."""

from __future__ import annotations

import os

# This must be set before LangGraph serialization modules are imported.
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

__all__ = ["__version__"]
__version__ = "0.3.0"

# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Pydantic AI adapter for agent-context-sdk.

Public surface: PydanticAIAdapter (a per-run Pydantic AI capability, plus
``push`` / ``snapshot`` for messages you ingest yourself).
"""
from __future__ import annotations

from agentic_context import CONTEXT_PACK_INSTRUCTION, CONTEXT_PACK_TIMEOUT_S
from agentic_context import __version__ as __version__  # one version for the whole wheel

from .adapter import PydanticAIAdapter, items_from_messages

__all__ = ["CONTEXT_PACK_INSTRUCTION", "CONTEXT_PACK_TIMEOUT_S", "PydanticAIAdapter", "items_from_messages"]

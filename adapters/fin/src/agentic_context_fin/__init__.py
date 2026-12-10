# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Intercom Fin adapter for agent-context-sdk.

Public surface: FinAdapter (``context`` for Fin's data connector, saved as
Fin's tool call,
``verify_signature`` / ``fetch_conversation`` / ``push_conversation`` for
Intercom's webhook).
"""
from __future__ import annotations

from agentic_context import CONTEXT_PACK_INSTRUCTION, CONTEXT_PACK_TIMEOUT_S
from agentic_context import __version__ as __version__  # one version for the whole wheel

from .adapter import (
    LOOKUP_TOOL,
    FinAdapter,
    MemorySavedParts,
    SavedParts,
    conversation_parts,
    items_from_conversation,
    plain_text,
)

__all__ = [
    "CONTEXT_PACK_INSTRUCTION",
    "CONTEXT_PACK_TIMEOUT_S",
    "FinAdapter",
    "LOOKUP_TOOL",
    "MemorySavedParts",
    "SavedParts",
    "conversation_parts",
    "items_from_conversation",
    "plain_text",
]

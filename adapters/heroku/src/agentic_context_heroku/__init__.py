# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Heroku Managed Inference and Agents adapter for agent-context-sdk.

Public surface: HerokuAdapter (``run`` on /v1/agents/heroku, ``chat`` on
/v1/chat/completions with a local tool loop, ``push`` for turns you ran).
"""
from __future__ import annotations

from agentic_context import CONTEXT_PACK_INSTRUCTION, CONTEXT_PACK_TIMEOUT_S
from agentic_context import __version__ as __version__  # one version for the whole wheel

from .adapter import (
    HerokuAdapter,
    HerokuTurn,
    RECALL_FUNCTION,
    items_from_completions,
    new_user_messages,
)

__all__ = [
    "CONTEXT_PACK_INSTRUCTION",
    "CONTEXT_PACK_TIMEOUT_S",
    "HerokuAdapter",
    "HerokuTurn",
    "RECALL_FUNCTION",
    "items_from_completions",
    "new_user_messages",
]

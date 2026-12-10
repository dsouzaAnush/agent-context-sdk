# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Agentforce adapter for agent-context-sdk.

Public surface: AgentforceAdapter (``send`` per turn, ``start`` / ``end`` for
the Agent API session, ``push`` for exchanges you ran yourself).
"""
from __future__ import annotations

from agentic_context import CONTEXT_PACK_INSTRUCTION, CONTEXT_PACK_TIMEOUT_S
from agentic_context import __version__ as __version__  # one version for the whole wheel

from .adapter import (
    AGENT_API,
    AgentforceAdapter,
    AgentforceTurn,
    CONTEXT_VARIABLE,
    items_from_messages,
    reply_text,
)

__all__ = [
    "AGENT_API",
    "AgentforceAdapter",
    "AgentforceTurn",
    "CONTEXT_PACK_INSTRUCTION",
    "CONTEXT_PACK_TIMEOUT_S",
    "CONTEXT_VARIABLE",
    "items_from_messages",
    "reply_text",
]

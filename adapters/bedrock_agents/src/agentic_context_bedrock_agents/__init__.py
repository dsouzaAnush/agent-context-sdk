# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Amazon Bedrock Agents adapter for agent-context-sdk.

Public surface: BedrockAgentsAdapter (``invoke`` per turn, ``action_group``
for the one-time agent setup, ``push`` for ``InvokeAgent`` calls you ran).
"""
from __future__ import annotations

from agentic_context import CONTEXT_PACK_INSTRUCTION, CONTEXT_PACK_TIMEOUT_S
from agentic_context import __version__ as __version__  # one version for the whole wheel

from .adapter import (
    ACTION_GROUP,
    CONTEXT_ATTRIBUTE,
    BedrockAgentsAdapter,
    BedrockAgentTurn,
    items_from_invocations,
    turn_key,
)

__all__ = [
    "ACTION_GROUP",
    "CONTEXT_ATTRIBUTE",
    "CONTEXT_PACK_INSTRUCTION",
    "CONTEXT_PACK_TIMEOUT_S",
    "BedrockAgentTurn",
    "BedrockAgentsAdapter",
    "items_from_invocations",
    "turn_key",
]

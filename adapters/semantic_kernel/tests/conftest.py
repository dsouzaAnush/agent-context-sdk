# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Shared fixtures for the semantic_kernel adapter tests."""
from __future__ import annotations

import importlib.util
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from agentic_context import auth as _auth_module


@pytest.fixture(autouse=True)
def _clear_shared_caches():
    """Process-wide auth caches (shared leg-1 tokens) must not leak between tests."""
    _auth_module._clear_shared_caches()
    yield
    _auth_module._clear_shared_caches()


@pytest.fixture
def mock_async_clients():
    """Patch the async clients + ContextAuth so no network/JWT runs."""
    with patch("agentic_context._connections.AsyncIngestionClient") as MockIng, \
         patch("agentic_context._connections.AsyncRetrievalClient") as MockRet:

        ingestion = MagicMock()
        ingestion.create_conversation = AsyncMock(return_value={})
        ingestion.create_session = AsyncMock(return_value={})
        ingestion.add_participants = AsyncMock(return_value={})
        ingestion.add_entries = AsyncMock(return_value={})
        ingestion.close = AsyncMock(return_value=None)
        MockIng.return_value = ingestion

        retrieval = MagicMock()
        retrieval.get_context = AsyncMock(return_value={"userContext": [{"entry": "x"}]})
        retrieval.get_conversation = AsyncMock(return_value={"entries": []})
        retrieval.list_conversations = AsyncMock(return_value=[{"id": "conv-1"}])
        retrieval.close = AsyncMock(return_value=None)
        MockRet.return_value = retrieval

        yield {"ingestion": ingestion, "retrieval": retrieval}


@pytest.fixture
def mock_sync_clients():
    with patch("agentic_context._connections.IngestionClient") as MockIng, \
         patch("agentic_context._connections.RetrievalClient") as MockRet:

        ingestion = MagicMock()
        ingestion.create_conversation.return_value = {}
        ingestion.create_session.return_value = {}
        ingestion.add_participants.return_value = {}
        ingestion.add_entries.return_value = {}
        ingestion.close.return_value = None
        MockIng.return_value = ingestion

        retrieval = MagicMock()
        retrieval.get_context.return_value = {"userContext": []}
        retrieval.list_conversations.return_value = []
        retrieval.close.return_value = None
        MockRet.return_value = retrieval

        yield {"ingestion": ingestion, "retrieval": retrieval}


# The framework SDK is not in every environment (run in its own env: uv sync --group semantic-kernel).
if importlib.util.find_spec("semantic_kernel") is None:
    collect_ignore_glob = ["test_*.py"]

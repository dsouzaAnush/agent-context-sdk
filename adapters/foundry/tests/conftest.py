# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest


@pytest.fixture
def offline_prompt(monkeypatch):
    """beacon.test doesn't resolve: keep before_run's instruction fetch offline.

    Connections open per auth on first use, so the server prompt is stubbed on
    the client class; a test overrides it on its connection's client.
    """
    from agentic_context.retrieval import AsyncRetrievalClient

    monkeypatch.setattr(AsyncRetrievalClient, "get_system_prompt", AsyncMock(return_value=None))


@pytest.fixture(autouse=True)
def _clear_shared_caches():
    """Leg-1 logins and secret bundles are cached process-wide: start and end
    each test with none, so no test reuses another's exchange."""
    from agentic_context.auth import _clear_shared_caches as clear

    clear()
    yield
    clear()

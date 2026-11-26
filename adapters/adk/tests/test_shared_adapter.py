# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""One GoogleAdkAdapter serves many users (ContextAuth and UserContextAuth)."""
from __future__ import annotations

import warnings

import pytest
from agentic_context_adk import GoogleAdkAdapter

from .test_per_user_auth import _ADK_WARNINGS, turn

pytest.register_assert_rewrite("shared_adapter_contract")
from shared_adapter_contract import AGENT_ID, SharedAdapterContract  # noqa: E402

pytestmark = [pytest.mark.filterwarnings(":".join(w[:2]) + ":" + w[2].__name__)
              for w in _ADK_WARNINGS]


class _Harness:
    adapter_cls = GoogleAdkAdapter

    def __init__(self) -> None:
        self._bound: set[str] = set()

    def make_adapter(self) -> GoogleAdkAdapter:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return GoogleAdkAdapter(AGENT_ID, context_mode="manual")

    async def open(self, adapter: GoogleAdkAdapter) -> None:
        pass

    async def close(self, adapter: GoogleAdkAdapter) -> None:
        await adapter.close()

    async def turn(self, adapter: GoogleAdkAdapter, session_id: str, auth) -> None:
        if session_id not in self._bound:  # ADK binds a session's auth once
            await adapter.bind_auth(session_id, auth)
            self._bound.add(session_id)
        await turn(adapter, session_id)

    def live(self, adapter: GoogleAdkAdapter):
        return adapter._users.live()

    def shared_http(self, adapter: GoogleAdkAdapter):
        return adapter._users._http


class TestAdkSharedAdapter(SharedAdapterContract):
    @pytest.fixture
    def shared_harness(self):
        return _Harness()

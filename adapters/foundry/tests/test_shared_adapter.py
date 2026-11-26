# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""One FoundryAdapter serves many users (ContextAuth and UserContextAuth)."""
from __future__ import annotations

import pytest
from agent_framework import AgentSession

from agentic_context_foundry.adapter import FoundryAdapter

from .test_per_user_auth import _Agent

pytest.register_assert_rewrite("shared_adapter_contract")
from shared_adapter_contract import AGENT_ID, SharedAdapterContract  # noqa: E402


class _Harness:
    adapter_cls = FoundryAdapter

    def make_adapter(self) -> FoundryAdapter:
        return FoundryAdapter(AGENT_ID)

    async def open(self, adapter: FoundryAdapter) -> None:
        pass

    async def close(self, adapter: FoundryAdapter) -> None:
        await adapter.close()

    async def turn(self, adapter: FoundryAdapter, session_id: str, auth) -> None:
        await adapter.run(
            _Agent(), "hello", session=AgentSession(session_id=session_id), auth=auth,
        )

    def live(self, adapter: FoundryAdapter):
        return adapter._users.live()

    def shared_http(self, adapter: FoundryAdapter):
        return adapter._users._http


class TestFoundrySharedAdapter(SharedAdapterContract):
    @pytest.fixture
    def shared_harness(self):
        return _Harness()

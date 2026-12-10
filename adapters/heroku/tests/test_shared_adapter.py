# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""One HerokuAdapter serves many users (ContextAuth and UserContextAuth)."""
from __future__ import annotations

import httpx
import pytest
from agentic_context_heroku import HerokuAdapter

pytest.register_assert_rewrite("shared_adapter_contract")
from shared_adapter_contract import AGENT_ID, SharedAdapterContract  # noqa: E402


def _api(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"id": "c", "object": "chat.completion",
                                     "choices": [{"message": {"role": "assistant", "content": "hi"}}]})


class _Harness:
    adapter_cls = HerokuAdapter

    def make_adapter(self) -> HerokuAdapter:
        return HerokuAdapter(AGENT_ID, inference_url="https://h", inference_key="k", model="m",
                             context_mode="manual", client=httpx.AsyncClient(transport=httpx.MockTransport(_api)))

    async def open(self, adapter: HerokuAdapter) -> None:
        pass

    async def close(self, adapter: HerokuAdapter) -> None:
        await adapter.close()

    async def turn(self, adapter: HerokuAdapter, session_id: str, auth) -> None:
        await adapter.get_context(session_id, auth=auth)
        await adapter.chat([{"role": "user", "content": "hello"}], session_id=session_id, auth=auth)

    def live(self, adapter: HerokuAdapter):
        return adapter._beacon._users.live()

    def shared_http(self, adapter: HerokuAdapter):
        return adapter._beacon._users._http


class TestHerokuSharedAdapter(SharedAdapterContract):
    @pytest.fixture
    def shared_harness(self):
        return _Harness()

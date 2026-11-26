# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""One ClaudeAdapter serves many users (ContextAuth and UserContextAuth)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
from agentic_context_claude import ClaudeAdapter

pytest.register_assert_rewrite("shared_adapter_contract")
from shared_adapter_contract import AGENT_ID, SharedAdapterContract  # noqa: E402


class _Harness:
    adapter_cls = ClaudeAdapter

    def __init__(self, tmp_path) -> None:
        self._dir = tmp_path

    def make_adapter(self) -> ClaudeAdapter:
        return ClaudeAdapter(AGENT_ID)

    async def open(self, adapter: ClaudeAdapter) -> None:
        pass

    async def close(self, adapter: ClaudeAdapter) -> None:
        await adapter.close()

    def _stop_input(self, session_id: str) -> dict:
        now = datetime.now(timezone.utc).isoformat()
        entries = [
            {"type": "human", "uuid": "u1", "timestamp": now,
             "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}},
            {"type": "assistant", "uuid": "a1", "timestamp": now,
             "message": {"role": "assistant", "content": [{"type": "text", "text": "yo"}]}},
        ]
        path = self._dir / f"{session_id}.jsonl"
        path.write_text("\n".join(json.dumps(e) for e in entries) + "\n")
        return {"transcript_path": str(path), "session_id": "sdk",
                "last_assistant_message": "yo"}

    async def turn(self, adapter: ClaudeAdapter, session_id: str, auth) -> None:
        await adapter.get_context(session_id, auth=auth)
        await adapter.push(session_id, self._stop_input(session_id), auth=auth)

    def live(self, adapter: ClaudeAdapter):
        return adapter._users.live()

    def shared_http(self, adapter: ClaudeAdapter):
        return adapter._users._http


class TestClaudeSharedAdapter(SharedAdapterContract):
    @pytest.fixture
    def shared_harness(self, tmp_path):
        return _Harness(tmp_path)

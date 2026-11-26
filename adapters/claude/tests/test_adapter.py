# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Tests for ClaudeAdapter — multi-session, hooks-first design.

The adapter manages N sessions internally. Lifecycle is lazy (triggered
on first ingestion). No separate adapter-manager needed.
"""
from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import MagicMock, patch, AsyncMock

import pytest

# Mock claude_agent_sdk if not installed
if "claude_agent_sdk" not in sys.modules:
    @dataclass
    class _MockHookMatcher:
        matcher: str | None = None
        hooks: list = field(default_factory=list)
        timeout: float | None = None

    @dataclass
    class _MockClaudeAgentOptions:
        model: str = ""
        hooks: dict | None = None
        system_prompt: str = ""

    mock_sdk = MagicMock()
    mock_sdk.HookMatcher = _MockHookMatcher
    mock_sdk.ClaudeAgentOptions = _MockClaudeAgentOptions
    sys.modules["claude_agent_sdk"] = mock_sdk

from datetime import datetime, timezone  # noqa: E402

from agentic_context import Record  # noqa: E402
from agentic_context_claude import ClaudeAdapter

from ._auth import ctx_auth, signed_in  # noqa: F401

# One end user (owner = xid) for the tests that don't care which.
AUTH = ctx_auth("user-001")

FIXTURES = Path(__file__).parent / "fixtures"

FAKE_TOKEN = "test-key"
FAKE_BASE_URL = "https://beacon.test"


@pytest.fixture
def mock_clients():
    """Mock sync clients + faked ContextAuth exchange."""
    with patch("agentic_context._connections.IngestionClient") as MockIngestion, \
         patch("agentic_context._connections.RetrievalClient") as MockRetrieval:
        ingestion = MagicMock()
        ingestion.create_conversation.return_value = {}
        ingestion.create_session.return_value = {}
        ingestion.add_participants.return_value = {}
        ingestion.add_entries.return_value = {}
        ingestion.close_session.return_value = {}
        ingestion.close.return_value = None
        MockIngestion.return_value = ingestion

        retrieval = MagicMock()
        retrieval.get_context.return_value = {"summary": "test context"}
        retrieval.get_conversation.return_value = {"entries": []}
        retrieval.list_conversations.return_value = [{"id": "conv-1"}]
        retrieval.close.return_value = None
        MockRetrieval.return_value = retrieval

        yield {"ingestion": ingestion, "retrieval": retrieval}


@pytest.fixture
def mock_async_clients():
    """Mock async clients + faked ContextAuth exchange."""
    with patch("agentic_context._connections.AsyncIngestionClient") as MockIngestion, \
         patch("agentic_context._connections.AsyncRetrievalClient") as MockRetrieval:
        ingestion = MagicMock()
        ingestion.create_conversation = AsyncMock(return_value={})
        ingestion.create_session = AsyncMock(return_value={})
        ingestion.add_participants = AsyncMock(return_value={})
        ingestion.add_entries = AsyncMock(return_value={})
        ingestion.close_session = AsyncMock(return_value={})
        ingestion.close = AsyncMock(return_value=None)
        MockIngestion.return_value = ingestion

        retrieval = MagicMock()
        retrieval.get_context = AsyncMock(return_value={"summary": "async context"})
        retrieval.get_conversation = AsyncMock(return_value={"entries": []})
        retrieval.list_conversations = AsyncMock(return_value=[{"id": "conv-1"}])
        retrieval.close = AsyncMock(return_value=None)
        MockRetrieval.return_value = retrieval

        yield {"ingestion": ingestion, "retrieval": retrieval}


# ─── Constructor ─────────────────────────────────────────────────────────────

class TestConstructor:
    def test_minimal_constructor(self) -> None:
        """Only agent_id: the adapter holds no credentials and opens nothing."""
        adapter = ClaudeAdapter(agent_id="my-agent")
        assert adapter.agent_id == "my-agent"
        assert adapter._use_async is True  # default
        assert adapter._sessions == {}  # no sessions until accessed

    def test_sync_mode(self) -> None:
        adapter = ClaudeAdapter(agent_id="my-agent", use_async=False)
        assert adapter._use_async is False

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"owner_id": "o"},
            {"auth": object()},
            {"private_key": "k", "consumer_key": "c", "subject": "s", "login_url": "l"},
            {"secrets_api_key": "key"},
            {"secrets_url": "https://secrets.internal"},
        ],
        ids=["owner_id", "auth", "inline-credentials", "secrets-api-key", "secrets-url"],
    )
    def test_constructor_takes_no_credentials_or_owner(self, kwargs) -> None:
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            ClaudeAdapter(agent_id="a", **kwargs)


# ─── Per-call auth ────────────────────────────────────────────────────────────

class TestAuth:
    """Every Beacon call takes the end user's auth=; the owner comes from it."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda a: a.start_session("ses-1"),
            lambda a: a.get_context("ses-1"),
            lambda a: a.get_session("ses-1"),
            lambda a: a.list_sessions(),
            lambda a: a.push("ses-1", {"transcript_path": "t", "session_id": "s"}),
            lambda a: a.ingest("ses-1", [MagicMock()]),
        ],
        ids=["start_session", "get_context", "get_session", "list_sessions", "push", "ingest"],
    )
    async def test_every_beacon_call_requires_auth(self, mock_async_clients, call) -> None:
        adapter = ClaudeAdapter(agent_id="a")
        with pytest.raises(ValueError, match="auth= is required"):
            await call(adapter)
        mock_async_clients["ingestion"].create_conversation.assert_not_called()
        await adapter.close()

    def test_hooks_and_tools_require_auth(self, mock_async_clients) -> None:
        adapter = ClaudeAdapter(agent_id="a")
        with pytest.raises(ValueError, match="auth= is required"):
            adapter.hooks("ses-1")
        with pytest.raises(ValueError, match="auth= takes a UserContextAuth"):
            adapter.hooks("ses-1", auth=object())

    async def test_context_auth_owner_is_xid_and_owner_id_is_ignored(self, mock_async_clients) -> None:
        """The connection is built from the auth's own token; owner = xid even
        when a different owner_id is passed."""
        with patch("agentic_context._connections.AsyncIngestionClient") as MockIng, \
             patch("agentic_context._connections.AsyncRetrievalClient") as MockRet:
            MockIng.return_value = mock_async_clients["ingestion"]
            MockRet.return_value = mock_async_clients["retrieval"]
            adapter = ClaudeAdapter(agent_id="a")
            auth = ctx_auth("cust-42")
            await adapter.start_session("ses-1", owner_id="someone-else", auth=auth)
            assert MockIng.call_args.kwargs["auth"] is auth
            assert MockIng.call_args.kwargs["api_key"] == "tok-cust-42"
            assert MockIng.call_args.kwargs["base_url"] == "https://beacon.test"
        assert [k[1] for k in adapter._sessions] == ["cust-42"]
        assert auth.exchanges == 1
        await adapter.close()

    async def test_one_auth_serves_all_its_owners_sessions_until_released(
        self, mock_async_clients,
    ) -> None:
        adapter = ClaudeAdapter(agent_id="a")
        auth = ctx_auth("cust-1")
        await adapter.start_session("ses-1", auth=auth)
        await adapter.start_session("ses-2", auth=auth)
        assert auth.exchanges == 1  # one connection for both conversations
        # end_session drops local state only; the auth stays usable.
        await adapter.end_session("ses-1")
        await adapter.start_session("ses-3", auth=auth)
        assert auth.exchanges == 1
        await adapter.release(auth)
        assert adapter._sessions == {}
        with pytest.raises(RuntimeError, match="was released"):
            await adapter.start_session("ses-4", auth=auth)
        await adapter.close()

    async def test_user_context_auth_owner_id_must_match(self, mock_async_clients) -> None:
        adapter = ClaudeAdapter(agent_id="a")
        alice = signed_in("alice-id")
        await adapter.start_session("ses-1", owner_id="alice-id", auth=alice)
        with pytest.raises(ValueError, match="doesn't match the signed-in user"):
            await adapter.start_session("ses-1", owner_id="bob-id", auth=alice)
        await adapter.close()

    async def test_context_pack_instruction_without_auth_is_bundled_text(self) -> None:
        from agentic_context import CONTEXT_PACK_INSTRUCTION

        adapter = ClaudeAdapter(agent_id="a")
        assert await adapter.get_context_pack_instruction("ses-1") == CONTEXT_PACK_INSTRUCTION
        await adapter.close()


# ─── Push (Async, Per-Turn) ──────────────────────────────────────────────────

class TestPushAsync:
    @pytest.mark.asyncio
    async def test_push_triggers_lazy_lifecycle_and_ingests(self, mock_async_clients) -> None:
        adapter = ClaudeAdapter(
            agent_id="agent-support",
        )

        await adapter.push("ses-001", {
            "session_id": "ses-001",
            "transcript_path": str(FIXTURES / "sample_transcript.jsonl"),
            "last_assistant_message": "Your order has been delivered!",
        },
            auth=AUTH,)

        # Let background task complete
        await asyncio.sleep(0.05)

        ingestion = mock_async_clients["ingestion"]
        ingestion.create_conversation.assert_called_once()
        ingestion.create_session.assert_called_once()
        ingestion.add_entries.assert_called_once()

        # Verify entries payload
        entries = ingestion.add_entries.call_args[0][2]
        types = [e["type"] for e in entries]
        assert "user_message" in types
        assert "agent_reasoning" in types
        assert "tool_call" in types
        assert "tool_result" in types
        assert "agent_response" in types

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "input_data",
        [{"session_id": "ses-001"}, {"transcript_path": "/some/path"}],
        ids=["no-transcript-path", "no-session-id"],
    )
    async def test_push_no_op_on_incomplete_input(self, mock_async_clients, input_data) -> None:
        adapter = ClaudeAdapter(
            agent_id="agent-support",
        )

        await adapter.push("ses-001", input_data, auth=AUTH)

        mock_async_clients["ingestion"].add_entries.assert_not_called()


# ─── Push (Sync) ─────────────────────────────────────────────────────────────

class TestPushSync:
    def test_push_ingests_records(self, mock_clients) -> None:
        adapter = ClaudeAdapter(
            agent_id="agent-support",
            use_async=False,
        )

        # Create a session manager then push directly (sync)
        manager = adapter._get_or_create_manager(
            "ses-001", "user-001", adapter._conns.resolve_sync("ses-001", None, AUTH)[2],
        )
        records = adapter._extract_turn(
            str(FIXTURES / "sample_transcript.jsonl"),
            "ses-001",
            "Done!",
        )
        manager.ingest(records)

        ingestion = mock_clients["ingestion"]
        ingestion.create_conversation.assert_called_once()
        ingestion.add_entries.assert_called_once()


    def test_session_manager_carries_framework_agent_label(self, mock_clients) -> None:
        adapter = ClaudeAdapter(
            agent_id="agent-support", use_async=False,
        )
        manager = adapter._get_or_create_manager(
            "ses-001", "user-001", adapter._conns.resolve_sync("ses-001", None, AUTH)[2],
        )
        assert manager._agent_participant_variable["AiAgentType"] == "ClaudeAgentSDK"
        assert manager._agent_participant_variable["AiAgentApiName"] == "agent-support"

    def test_agent_participant_variable_full_override_wins(self, mock_clients) -> None:
        custom = {"AiAgentType": "MyRuntime", "AiAgentApiName": "override"}
        adapter = ClaudeAdapter(
            agent_id="agent-support", use_async=False,
            agent_participant_variable=custom,
        )
        manager = adapter._get_or_create_manager(
            "ses-001", "user-001", adapter._conns.resolve_sync("ses-001", None, AUTH)[2],
        )
        assert manager._agent_participant_variable == custom


# ─── Turn grouping ───────────────────────────────────────────────────────────

class TestTurnGrouping:
    """All entries from one turn share an interaction_id."""

    def test_turn_records_share_one_interaction_id(self, mock_clients, tmp_path) -> None:
        adapter = ClaudeAdapter(
            agent_id="agent-support", use_async=False,
        )
        transcript = tmp_path / "t.jsonl"
        transcript.write_text((FIXTURES / "sample_transcript.jsonl").read_text())

        turn1 = adapter._extract_turn(str(transcript), "ses-001", "Done!")
        assert len(turn1) > 2
        assert {r.interaction_id for r in turn1} == {"turn-ses-001-usr-001"}

        with transcript.open("a") as f:
            f.write(json.dumps({
                "type": "user", "uuid": "usr-900", "timestamp": "2026-06-08T20:05:00Z",
                "message": {"role": "user", "content": "One more thing"},
            }) + "\n")
        turn2 = adapter._extract_turn(str(transcript), "ses-001", "Sure.")
        assert [r.event_type for r in turn2] == ["user_message", "agent_response"]
        assert {r.interaction_id for r in turn2} == {"turn-ses-001-usr-900"}

    def test_pre_tool_text_survives_as_reasoning(self, mock_clients, tmp_path) -> None:
        """Text sent with a tool call is kept as a Trace; only the final reply is a Message."""
        adapter = ClaudeAdapter(agent_id="agent-support", use_async=False)
        transcript = tmp_path / "t.jsonl"
        rows = [
            {"type": "user", "uuid": "u1", "timestamp": "2026-06-08T20:00:00Z",
             "message": {"role": "user", "content": "hi"}},
            {"type": "assistant", "uuid": "a1", "timestamp": "2026-06-08T20:00:01Z",
             "message": {"id": "msg_A", "role": "assistant",
                         "content": [{"type": "text", "text": "Let me look you up."}]}},
            {"type": "assistant", "uuid": "a2", "timestamp": "2026-06-08T20:00:01Z",
             "message": {"id": "msg_A", "role": "assistant", "content": [
                 {"type": "tool_use", "id": "t1", "name": "lookup", "input": {}}]}},
            {"type": "user", "uuid": "u2", "timestamp": "2026-06-08T20:00:02Z",
             "message": {"role": "user", "content": [
                 {"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}},
        ]
        transcript.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

        turn = adapter._extract_turn(str(transcript), "ses-001", "Here you go.")
        assert [r.event_type for r in turn] == [
            "user_message", "agent_reasoning", "tool_call", "tool_result", "agent_response",
        ]
        assert turn[1].content is None
        assert turn[1].variable == {"OutputValueText": "Let me look you up."}
        assert turn[-1].content == "Here you go."

    def test_turn_stopped_on_a_tool_call_keeps_its_text_once(self, mock_clients, tmp_path) -> None:
        """Stopped right after [text, tool_use]: the Stop hook reports that text
        as the last message, so it is the reply, not also reasoning."""
        adapter = ClaudeAdapter(agent_id="agent-support", use_async=False)
        transcript = tmp_path / "t.jsonl"
        rows = [
            {"type": "user", "uuid": "u1", "timestamp": "2026-06-08T20:00:00Z",
             "message": {"role": "user", "content": "hi"}},
            {"type": "assistant", "uuid": "a1", "timestamp": "2026-06-08T20:00:01Z",
             "message": {"id": "msg_A", "role": "assistant", "content": [
                 {"type": "text", "text": "Let me look you up."},
                 {"type": "tool_use", "id": "t1", "name": "lookup", "input": {}}]}},
        ]
        transcript.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

        turn = adapter._extract_turn(str(transcript), "ses-001", "Let me look you up.")
        assert [r.event_type for r in turn] == ["user_message", "tool_call", "agent_response"]
        assert turn[-1].content == "Let me look you up."


# ─── Beacon Wire Format ──────────────────────────────────────────────────────

class TestBeaconWireFormat:
    @pytest.mark.asyncio
    async def test_entry_has_required_fields(self, mock_async_clients) -> None:
        adapter = ClaudeAdapter(
            agent_id="agent-support",
        )

        await adapter.push("ses-001", {
            "session_id": "ses-001",
            "transcript_path": str(FIXTURES / "sample_transcript.jsonl"),
            "last_assistant_message": "Your order is delivered!",
        },
            auth=AUTH,)

        await asyncio.sleep(0.05)

        entries = mock_async_clients["ingestion"].add_entries.call_args[0][2]

        for entry in entries:
            # The SDK omits ``id`` so Beacon assigns it — the adapter's
            # fallback event_id repeats per turn and Beacon dedupes on id.
            assert "id" not in entry
            assert "participantId" in entry
            assert "type" in entry
            assert "timestamp" in entry
            assert "category" in entry

            if entry["type"] in ("user_message", "agent_response"):
                assert entry["category"] == "Message"
                assert "content" in entry
            elif entry["type"] in ("tool_call", "tool_result", "agent_reasoning"):
                assert entry["category"] == "Trace"
                assert "variable" in entry

    @pytest.mark.asyncio
    async def test_tool_name_on_both_call_and_result(self, mock_async_clients) -> None:
        adapter = ClaudeAdapter(
            agent_id="agent-support",
        )

        await adapter.push("ses-001", {
            "session_id": "ses-001",
            "transcript_path": str(FIXTURES / "sample_transcript.jsonl"),
            "last_assistant_message": "Done!",
        },
            auth=AUTH,)

        await asyncio.sleep(0.05)

        entries = mock_async_clients["ingestion"].add_entries.call_args[0][2]
        tool_calls = [e for e in entries if e["type"] == "tool_call"]
        tool_results = [e for e in entries if e["type"] == "tool_result"]

        assert len(tool_calls) >= 1
        assert len(tool_results) >= 1
        assert tool_calls[0]["variable"]["Name"] == "lookup_order"
        assert tool_results[0]["variable"]["Name"] == "lookup_order"


# ─── Retrieval ───────────────────────────────────────────────────────────────

class TestRetrieval:
    @pytest.mark.asyncio
    async def test_get_context(self, mock_async_clients) -> None:
        adapter = ClaudeAdapter(
            agent_id="agent-support",
        )

        result = await adapter.get_context("ses-123", auth=AUTH)
        assert result == {"summary": "async context"}
        mock_async_clients["retrieval"].get_context.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_context_cold_call_scopes_to_owner(self, mock_async_clients) -> None:
        """A cold get_context (unseen session_id) scopes to the auth's owner."""
        adapter = ClaudeAdapter(
            agent_id="agent-support",
        )

        await adapter.get_context("cold-sid", auth=ctx_auth("real-user@example.com"))
        # SessionManager.get_context passes (session_id, owner_id, agent_id).
        args = mock_async_clients["retrieval"].get_context.call_args[0]
        assert args[0] == "cold-sid"
        assert args[1] == "real-user@example.com"

    @pytest.mark.asyncio
    async def test_get_session(self, mock_async_clients) -> None:
        adapter = ClaudeAdapter(
            agent_id="agent-support",
        )

        result = await adapter.get_session("ses-123", auth=AUTH)
        assert result == {"entries": []}

    @pytest.mark.asyncio
    async def test_list_sessions(self, mock_async_clients) -> None:
        adapter = ClaudeAdapter(
            agent_id="agent-support",
        )

        result = await adapter.list_sessions(auth=AUTH)
        assert result == [{"id": "conv-1"}]
        # Scoped to the auth's owner (its xid).
        mock_async_clients["retrieval"].list_conversations.assert_called_with(
            "user-001", "agent-support", owner_type="individual",
        )

    @pytest.mark.asyncio
    async def test_list_sessions_scopes_to_passed_owner(self, mock_async_clients) -> None:
        """list_sessions queries Beacon for the auth's owner, whatever owner_id
        says — a process-wide adapter never lists another user's conversations."""
        adapter = ClaudeAdapter(
            agent_id="agent-support",
        )

        await adapter.list_sessions(owner_id="someone-else@example.com", auth=ctx_auth("cust-7"))
        mock_async_clients["retrieval"].list_conversations.assert_called_with(
            "cust-7", "agent-support", owner_type="individual",
        )

    @pytest.mark.asyncio
    async def test_get_context_returns_none_without_session(self, mock_async_clients) -> None:
        adapter = ClaudeAdapter(
            agent_id="agent-support",
        )

        # No session accessed yet → returns None
        result = await adapter.get_context(auth=AUTH)
        assert result is None


# ─── Eager Lifecycle ─────────────────────────────────────────────────────────

class TestEagerLifecycle:
    @pytest.mark.asyncio
    async def test_start_session_creates_lifecycle(self, mock_async_clients) -> None:
        adapter = ClaudeAdapter(
            agent_id="agent-support",
        )

        result = await adapter.start_session("ses-new", title="Test", auth=AUTH)

        assert result["sessionId"] == "ses-new"
        mock_async_clients["ingestion"].create_conversation.assert_called_once()
        mock_async_clients["ingestion"].create_session.assert_called_once()
        mock_async_clients["ingestion"].add_participants.assert_called_once()

    @pytest.mark.asyncio
    async def test_start_session_then_push_skips_lifecycle(self, mock_async_clients) -> None:
        adapter = ClaudeAdapter(
            agent_id="agent-support",
        )

        await adapter.start_session("ses-eager", auth=AUTH)

        # Reset to track subsequent calls
        mock_async_clients["ingestion"].reset_mock()
        mock_async_clients["ingestion"].add_entries = AsyncMock(return_value={})

        await adapter.push("ses-eager", {
            "session_id": "ses-eager",
            "transcript_path": str(FIXTURES / "sample_transcript.jsonl"),
            "last_assistant_message": "Hi!",
        },
            auth=AUTH,)

        await asyncio.sleep(0.05)

        # Lifecycle NOT called again
        mock_async_clients["ingestion"].create_conversation.assert_not_called()
        mock_async_clients["ingestion"].create_session.assert_not_called()
        # But entries are posted
        mock_async_clients["ingestion"].add_entries.assert_called_once()

    @pytest.mark.asyncio
    async def test_returning_user_409_is_success(self, mock_async_clients) -> None:
        """Calling start_session with same ID is fine (409 = returning user)."""
        from agentic_context.client import IngestionError

        adapter = ClaudeAdapter(
            agent_id="agent-support",
        )

        # First call works
        await adapter.start_session("ses-return", auth=AUTH)

        # Simulate returning user — 409 on lifecycle
        mock_async_clients["ingestion"].create_conversation = AsyncMock(
            side_effect=IngestionError(409, "exists")
        )
        mock_async_clients["ingestion"].create_session = AsyncMock(
            side_effect=IngestionError(409, "exists")
        )
        mock_async_clients["ingestion"].add_participants = AsyncMock(
            side_effect=IngestionError(409, "exists")
        )

        # Reset internal session state to simulate fresh adapter
        (manager,) = adapter._sessions.values()
        manager._conversation_created = False
        manager._session_created = False

        # Should not raise (409 = success)
        result = await adapter.start_session("ses-return", auth=AUTH)
        assert result["sessionId"] == "ses-return"


# ─── Multi-Session ───────────────────────────────────────────────────────────

class TestMultiSession:
    @pytest.mark.asyncio
    async def test_manages_multiple_sessions(self, mock_async_clients) -> None:
        """One adapter instance manages N sessions."""
        adapter = ClaudeAdapter(
            agent_id="my-agent",
        )

        await adapter.start_session("ses-1", auth=AUTH)
        await adapter.start_session("ses-2", auth=AUTH)

        assert {sid for sid, _, _ in adapter._sessions} == {"ses-1", "ses-2"}
        assert len(adapter._sessions) == 2

    @pytest.mark.asyncio
    async def test_hooks_creates_session_manager_lazily(self, mock_async_clients) -> None:
        """hooks() builds nothing up front: the session manager is created when
        a callback first fires (no start_session needed)."""
        adapter = ClaudeAdapter(
            agent_id="my-agent",
        )

        hooks = adapter.hooks("ses-lazy", auth=AUTH)
        assert adapter._sessions == {}
        assert "UserPromptSubmit" in hooks
        assert "Stop" in hooks

        await hooks["Stop"][0].hooks[0](
            {
                "session_id": "ses-lazy",
                "transcript_path": str(FIXTURES / "sample_transcript.jsonl"),
                "last_assistant_message": "Done!",
            },
            None,
            {"signal": None},
        )
        await asyncio.sleep(0.05)
        assert [k[:2] for k in adapter._sessions] == [("ses-lazy", "user-001")]

    @pytest.mark.asyncio
    async def test_hooks_merges_existing_hooks(self, mock_async_clients) -> None:
        """existing_hooks are preserved and our memory hooks appended alongside,
        so an agent that already uses hooks stays drop-in."""
        from claude_agent_sdk import HookMatcher

        adapter = ClaudeAdapter(
            agent_id="my-agent",
        )

        my_stop = HookMatcher(matcher=".*", hooks=["my_stop_cb"])
        my_pretool = HookMatcher(matcher="Bash", hooks=["my_pretool_cb"])
        existing = {"PreToolUse": [my_pretool], "Stop": [my_stop]}

        merged = adapter.hooks("ses-1", "user-001", existing_hooks=existing, auth=AUTH)

        # Caller's own event survives untouched.
        assert merged["PreToolUse"] == [my_pretool]
        # Shared event keeps the caller's matcher FIRST, ours appended.
        assert merged["Stop"][0] is my_stop
        assert len(merged["Stop"]) == 2
        # Our memory-only event is added.
        assert "UserPromptSubmit" in merged
        assert len(merged["UserPromptSubmit"]) == 1
        # The caller's dict is not mutated.
        assert len(existing["Stop"]) == 1
        assert "UserPromptSubmit" not in existing

    @pytest.mark.asyncio
    async def test_fallback_is_the_owners_most_recent_write(self, mock_async_clients) -> None:
        """session_id=None reads the owner's last-written session (re-writing an
        older one moves it to the front), never another owner's and never a read."""
        retrieval = mock_async_clients["retrieval"]
        adapter = ClaudeAdapter(agent_id="my-agent")
        assert not hasattr(adapter, "session_id")  # no adapter-wide "current" session
        assert await adapter.get_context(auth=AUTH) is None  # nothing written yet

        await adapter.start_session("ses-a", auth=AUTH)
        await adapter.start_session("ses-b", auth=AUTH)
        await adapter.start_session("ses-a", auth=AUTH)
        await adapter.start_session("ses-other", auth=ctx_auth("user-002"))
        await adapter.get_context("ses-read-only", auth=AUTH)  # a read isn't a write

        await adapter.get_context(auth=AUTH)
        assert retrieval.get_context.call_args.args[0] == "ses-a"
        await adapter.get_context(auth=ctx_auth("user-002"))
        assert retrieval.get_context.call_args.args[0] == "ses-other"
        assert await adapter.get_context(auth=ctx_auth("user-003")) is None
        await adapter.close()

    async def test_write_without_session_id_needs_a_prior_write(
        self, mock_async_clients, tmp_path,
    ) -> None:
        adapter = ClaudeAdapter(agent_id="my-agent")
        rec = Record(event_id="e1", session_id="ses-w", agent_id="my-agent",
                     event_type="user_message", content="hi",
                     timestamp=datetime.now(timezone.utc))
        with pytest.raises(ValueError, match="session_id is required"):
            await adapter.ingest(None, [rec], auth=AUTH)
        await adapter.get_context("read-only", auth=AUTH)
        with pytest.raises(ValueError, match="session_id is required"):
            await adapter.ingest(None, [rec], auth=AUTH)  # reads don't count
        await adapter.start_session("ses-w", auth=AUTH)
        await adapter.ingest(None, [rec], auth=AUTH)
        assert ("ses-w", "user-001") in {k[:2] for k in adapter._sessions}
        with pytest.raises(ValueError, match="session_id is required"):
            await adapter.ingest(None, [rec], auth=ctx_auth("user-002"))  # not B's
        await adapter.close()


# ─── Close ───────────────────────────────────────────────────────────────────

class TestClose:
    @pytest.mark.asyncio
    async def test_close_cleans_up_all_sessions(self, mock_async_clients) -> None:
        """close() is local cleanup only — no close_session to Beacon."""
        adapter = ClaudeAdapter(
            agent_id="agent-support",
        )

        await adapter.start_session("ses-1", auth=AUTH)
        await adapter.start_session("ses-2", auth=AUTH)

        await adapter.close()

        assert adapter._sessions == {}
        mock_async_clients["ingestion"].close.assert_awaited_once()
        mock_async_clients["retrieval"].close.assert_awaited_once()
        mock_async_clients["ingestion"].close_session.assert_not_awaited()


# ─── Ingest Direct ───────────────────────────────────────────────────────────

class TestIngestDirect:
    @pytest.mark.asyncio
    async def test_ingest_records_directly(self, mock_async_clients) -> None:
        from agentic_context import Record
        from datetime import datetime, timezone

        adapter = ClaudeAdapter(
            agent_id="agent-support",
        )

        records = [Record(
            event_id="test-1",
            session_id="ses-direct",
            agent_id="agent-support",
            event_type="user_message",
            participant_id="user-001",
            content="hello",
            category="Message",
            timestamp=datetime.now(timezone.utc),
        )]

        await adapter.ingest("ses-direct", records, auth=AUTH)
        await asyncio.sleep(0.05)

        mock_async_clients["ingestion"].create_conversation.assert_called_once()
        mock_async_clients["ingestion"].add_entries.assert_called_once()

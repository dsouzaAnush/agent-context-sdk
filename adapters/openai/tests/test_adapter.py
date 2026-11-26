# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Tests for OpenAIAdapter — mirrors ClaudeAdapter's test shape.

The adapter manages N sessions internally. Lifecycle is lazy (triggered on
first ingestion). No separate adapter-manager needed.
"""
from __future__ import annotations

import importlib.util
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

_AGENTS_SDK_AVAILABLE = importlib.util.find_spec("agents") is not None

# The pure-ingest path (snapshot/push/ingest) does NOT need openai-agents, so
# we don't mock the SDK into sys.modules — the adapter imports it lazily inside
# make_context_retrieval_tool(). Tests that touch the tool skip when absent.
from agentic_context import ContextSource
from agentic_context_openai import OpenAIAdapter

from ._auth import ctx_auth, signed_in  # noqa: E402, F401

AUTH = ctx_auth("o")

FAKE_TOKEN = "test-token"
FAKE_BASE_URL = "https://beacon.test"


# Fixtures (mock_async_clients / mock_sync_clients) live in conftest.py.


# ─── Constructor ─────────────────────────────────────────────────

class TestConstructor:
    def test_minimal_constructor(self, mock_async_clients) -> None:
        adapter = OpenAIAdapter(agent_id="my-agent")
        assert adapter.agent_id == "my-agent"
        assert adapter._use_async is True
        assert adapter._managers == {}

    def test_sync_mode(self, mock_sync_clients) -> None:
        adapter = OpenAIAdapter(agent_id="my-agent", use_async=False)
        assert adapter._use_async is False

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"owner_id": "user-001"},
            {"auth": AUTH},
            {"private_key": "k", "consumer_key": "c", "subject": "s", "login_url": "l"},
            {"secrets_api_key": "sk-xyz"},
            {"secrets_url": "https://secrets.test"},
        ],
        ids=["owner_id", "auth", "inline-creds", "secrets-api-key", "secrets-url"],
    )
    def test_constructor_takes_no_credentials(self, kwargs) -> None:
        with pytest.raises(TypeError):
            OpenAIAdapter(agent_id="my-agent", **kwargs)

    def test_construction_opens_no_connection(self, mock_async_clients) -> None:
        OpenAIAdapter(agent_id="a")
        assert not mock_async_clients["ingestion"].method_calls


# ─── Per-call auth ───────────────────────────────────────────────

class TestAuth:
    @pytest.mark.parametrize(
        "call",
        [
            lambda a: a.push("s", messages=[{"role": "user", "content": "hi"}]),
            lambda a: a.ingest("s", [_record()]),
            lambda a: a.start_session("s"),
            lambda a: a.get_context("s"),
            lambda a: a.get_session("s"),
            lambda a: a.list_sessions(),
        ],
        ids=["push", "ingest", "start_session", "get_context", "get_session", "list_sessions"],
    )
    async def test_every_beacon_call_requires_auth(self, mock_async_clients, call) -> None:
        adapter = OpenAIAdapter(agent_id="a")
        with pytest.raises(ValueError, match="auth= is required"):
            await call(adapter)

    @pytest.mark.parametrize(
        "build",
        [
            lambda a, **kw: a.run_hooks("s", **kw),
            lambda a, **kw: a.instructions_provider("base", "s", **kw),
        ],
        ids=["run_hooks", "instructions_provider"],
    )
    def test_factories_require_a_per_call_auth(self, mock_async_clients, build) -> None:
        adapter = OpenAIAdapter(agent_id="a")
        with pytest.raises(ValueError, match="auth= is required"):
            build(adapter)
        with pytest.raises(ValueError, match="auth= takes a UserContextAuth"):
            build(adapter, auth=object())

    async def test_context_auth_owner_is_xid_and_owner_id_is_ignored(
        self, mock_async_clients,
    ) -> None:
        adapter = OpenAIAdapter(agent_id="a")
        await adapter.push(
            "s", messages=[{"role": "user", "content": "hi"}],
            owner_id="someone-else", auth=ctx_auth("cust-1"),
        )
        assert [k[1] for k in adapter._managers] == ["cust-1"]
        assert "someone-else" not in repr(mock_async_clients["ingestion"].method_calls)

    async def test_one_auth_serves_its_owner_until_released(self, mock_async_clients) -> None:
        adapter = OpenAIAdapter(agent_id="a")
        auth = ctx_auth("cust-1")
        for sid in ("s1", "s2"):
            await adapter.push(sid, messages=[{"role": "user", "content": "hi"}], auth=auth)
        assert auth.exchanges == 1
        assert len({k[2] for k in adapter._managers}) == 1  # one connection
        await adapter.end_session("s1")  # leaves the auth open
        await adapter.push("s3", messages=[{"role": "user", "content": "hi"}], auth=auth)
        assert auth.exchanges == 1
        await adapter.release(auth)
        assert adapter._managers == {}
        with pytest.raises(RuntimeError, match="released"):
            await adapter.get_context("s3", auth=auth)
        await adapter.close()

    async def test_session_fallback_is_per_owner(self, mock_async_clients) -> None:
        adapter = OpenAIAdapter(agent_id="a")
        alice, bob = ctx_auth("alice"), ctx_auth("bob")
        await adapter.push("ses-a", messages=[{"role": "user", "content": "hi"}], auth=alice)
        retrieval = mock_async_clients["retrieval"]
        retrieval.get_context.reset_mock()
        await adapter.get_context(auth=alice)
        assert "ses-a" in repr(retrieval.get_context.await_args)
        assert await adapter.get_context(auth=bob) is None

    async def test_user_auth_owner_id_must_match(self, mock_async_clients) -> None:
        adapter = OpenAIAdapter(agent_id="a")
        user = signed_in("alice@corp.com")
        await adapter.push(
            "s", messages=[{"role": "user", "content": "hi"}],
            owner_id="alice@corp.com", auth=user,
        )
        with pytest.raises(ValueError, match="doesn't match the signed-in user"):
            await adapter.push(
                "s", messages=[{"role": "user", "content": "hi"}],
                owner_id="bob", auth=user,
            )
        with pytest.raises(ValueError, match="doesn't match the signed-in user"):
            adapter.run_hooks("s", "bob", auth=user)

    async def test_context_pack_instruction_without_auth_is_bundled(
        self, mock_async_clients,
    ) -> None:
        from agentic_context import CONTEXT_PACK_INSTRUCTION

        adapter = OpenAIAdapter(agent_id="a")
        assert await adapter.get_context_pack_instruction("s") == CONTEXT_PACK_INSTRUCTION
        assert not mock_async_clients["retrieval"].method_calls


def _record():
    from datetime import datetime, timezone

    from agentic_context import Record

    return Record(
        event_id="r-1", session_id="s", agent_id="a", event_type="user_message",
        participant_id="o", content="hi", timestamp=datetime.now(timezone.utc),
    )


# ─── Agent participant variable ──────────────────────────────────

class TestAgentParticipantVariable:
    """Beacon analytics bucket (the ``agent_participant_variable`` override)."""

    def test_default_is_openai_label(self, mock_async_clients) -> None:
        adapter = OpenAIAdapter(agent_id="support-bot")
        assert adapter._agent_participant_variable["AiAgentType"] == "OpenAI"
        assert adapter._agent_participant_variable["AiAgentApiName"] == "support-bot"

    def test_full_override_wins(self, mock_async_clients) -> None:
        custom = {"AiAgentType": "CustomOpenAI", "AiAgentApiName": "override"}
        adapter = OpenAIAdapter(
            agent_id="support-bot",
            agent_participant_variable=custom
        )
        assert adapter._agent_participant_variable == custom


# ─── ContextSource conformance ───────────────────────────────────

class TestContextSourceConformance:
    """``isinstance(adapter, ContextSource)`` must hold."""

    def test_isinstance_context_source(self, mock_async_clients) -> None:
        adapter = OpenAIAdapter(agent_id="a")
        assert isinstance(adapter, ContextSource)
        assert adapter.capabilities.working is True
        assert adapter.capabilities.persistent is False


# ─── Snapshot ─────────────────────────────────────────────────────

class TestSnapshot:
    """snapshot() is the ContextSource contract — accepts both wire formats."""

    @pytest.mark.parametrize(
        ("kwargs", "event_types", "participant_ids"),
        [
            (
                {"messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ]},
                ["user_message", "agent_response"], ["", "a"],
            ),
            (
                {"items": [
                    {"type": "function_call", "name": "lookup",
                     "call_id": "fc_1", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "fc_1", "output": "done"},
                ]},
                ["tool_call", "tool_result"], None,
            ),
            # Both inputs can be supplied — appended in order and sniffed per-entry.
            (
                {"messages": [{"role": "user", "content": "hi"}],
                 "items": [{"type": "reasoning", "content": "thinking…"}]},
                ["user_message", "agent_reasoning"], None,
            ),
            ({}, [], None),
            # The per-call owner is stamped on user messages.
            (
                {"messages": [{"role": "user", "content": "hi"}], "owner_id": "alice@corp.com"},
                ["user_message"], ["alice@corp.com"],
            ),
        ],
        ids=["chat-completions-messages", "responses-items", "mixed-formats", "empty",
             "owner-id-override"],
    )
    def test_snapshot(self, mock_async_clients, kwargs, event_types, participant_ids) -> None:
        adapter = OpenAIAdapter(agent_id="a")
        records = adapter.snapshot("ses-1", **kwargs)
        assert [r.event_type for r in records] == event_types
        if participant_ids is not None:
            assert [r.participant_id for r in records] == participant_ids


# ─── Push (async) ────────────────────────────────────────────────

class TestPushAsync:
    """push() is the primary entry point — lazy lifecycle, non-blocking ingest."""

    async def test_push_messages_calls_manager_ingest(
        self, mock_async_clients,
    ) -> None:
        """A second push on the same session_id reuses the same manager —
        lifecycle (create_conversation/create_session) is lazy ONCE."""
        adapter = OpenAIAdapter(agent_id="a")
        with patch(
            "agentic_context_openai.adapter.AsyncSessionManager"
        ) as MockMgr:
            mgr = MagicMock()
            mgr.ingest = AsyncMock(return_value=None)
            mgr._owner_id = "o"
            MockMgr.return_value = mgr

            await adapter.push("ses-1", messages=[
                {"role": "user", "content": "hi"},
            ],
                auth=AUTH,)
            mgr.ingest.assert_awaited_once()
            batch = mgr.ingest.await_args.args[0]
            assert len(batch) == 1
            assert batch[0].event_type == "user_message"

            await adapter.push("ses-1", messages=[{"role": "user", "content": "b"}], auth=AUTH)
            assert MockMgr.call_count == 1
            assert mgr.ingest.await_count == 2

    async def test_push_empty_is_noop(self, mock_async_clients) -> None:
        adapter = OpenAIAdapter(agent_id="a")
        with patch(
            "agentic_context_openai.adapter.AsyncSessionManager"
        ) as MockMgr:
            await adapter.push("ses-1", auth=AUTH)
            MockMgr.assert_not_called()


# ─── Ingest (direct) ─────────────────────────────────────────────

class TestIngestDirect:
    """ingest() lets callers pre-build Records and bypass the transformer."""

    async def test_ingest_passes_through(self, mock_async_clients) -> None:
        from datetime import datetime, timezone
        from agentic_context import Record

        adapter = OpenAIAdapter(agent_id="a")
        rec = Record(
            event_id="custom-1", session_id="ses-1", agent_id="a",
            event_type="user_message", participant_id="o",
            content="direct", timestamp=datetime.now(timezone.utc),
        )
        with patch(
            "agentic_context_openai.adapter.AsyncSessionManager"
        ) as MockMgr:
            mgr = MagicMock()
            mgr.ingest = AsyncMock(return_value=None)
            MockMgr.return_value = mgr
            await adapter.ingest("ses-1", [rec], auth=AUTH)
            mgr.ingest.assert_awaited_once_with([rec])


# ─── Retrieval ───────────────────────────────────────────────────

class TestRetrieval:
    async def test_get_context_routes_through_manager(
        self, mock_async_clients,
    ) -> None:
        adapter = OpenAIAdapter(agent_id="a")
        with patch(
            "agentic_context_openai.adapter.AsyncSessionManager"
        ) as MockMgr:
            mgr = MagicMock()
            mgr._owner_id = "o"
            mgr.ingest = AsyncMock(return_value=None)
            mgr.get_context = AsyncMock(return_value={"userContext": [{"entry": "x"}]})
            MockMgr.return_value = mgr
            await adapter.push("ses-1", messages=[{"role": "user", "content": "hi"}], auth=AUTH)
            ctx = await adapter.get_context("ses-1", auth=AUTH)
            assert ctx == {"userContext": [{"entry": "x"}]}

    async def test_get_context_returns_none_when_no_session(
        self, mock_async_clients,
    ) -> None:
        adapter = OpenAIAdapter(agent_id="a")
        assert await adapter.get_context(auth=AUTH) is None

    async def test_list_sessions_bypasses_manager_cache(
        self, mock_async_clients,
    ) -> None:
        """list_sessions must call retrieval directly with the resolved owner —
        routing through an arbitrary cached SessionManager would leak another
        user's sessions in a multi-user process."""
        adapter = OpenAIAdapter(agent_id="a")
        result = await adapter.list_sessions(owner_id="ignored", auth=ctx_auth("alice"))
        mock_async_clients["retrieval"].list_conversations.assert_awaited_once()
        args = mock_async_clients["retrieval"].list_conversations.await_args.args
        assert args[0] == "alice"
        assert result == [{"id": "conv-1"}]


# ─── Context mode ────────────────────────────────────────────────

class TestContextMode:
    def test_set_context_mode_runtime_toggle(self, mock_async_clients) -> None:
        adapter = OpenAIAdapter(agent_id="a")
        adapter.set_context_mode("manual")
        assert adapter.context_mode == "manual"
        adapter.set_context_mode("auto")
        assert adapter.context_mode == "auto"

    def test_invalid_mode_raises(self, mock_async_clients) -> None:
        with pytest.raises(ValueError, match="context_mode must be one of"):
            OpenAIAdapter(agent_id="a", context_mode="bogus")

    @pytest.mark.parametrize(
        ("mode_kwargs", "mode", "inject_at_open"),
        [({}, "auto", True), ({"context_mode": "manual"}, "manual", False)],
        ids=["default-auto-injects-only-at-open", "manual-never-injects"],
    )
    def test_fast_context_injection_by_mode(
        self, mock_async_clients, mode_kwargs, mode, inject_at_open,
    ) -> None:
        adapter = OpenAIAdapter(agent_id="a", **mode_kwargs)
        assert adapter.context_mode == mode
        assert adapter._should_inject_fast_context("s", is_open=True) is inject_at_open
        assert adapter._should_inject_fast_context("s", is_open=False) is False


# ─── Close ────────────────────────────────────────────────────────

class TestClose:
    async def test_close_drains_managers_and_clients(
        self, mock_async_clients,
    ) -> None:
        adapter = OpenAIAdapter(agent_id="a")
        with patch(
            "agentic_context_openai.adapter.AsyncSessionManager"
        ) as MockMgr:
            mgr = MagicMock()
            mgr._owner_id = "o"
            mgr.ingest = AsyncMock(return_value=None)
            mgr.close = AsyncMock(return_value=None)
            MockMgr.return_value = mgr
            await adapter.push("ses-1", messages=[{"role": "user", "content": "hi"}], auth=AUTH)
            await adapter.close()
            mgr.close.assert_awaited_once()
        mock_async_clients["ingestion"].close.assert_awaited_once()
        mock_async_clients["retrieval"].close.assert_awaited_once()
        assert adapter._managers == {}
        await adapter.close()  # idempotent: second call must not raise


# ─── On-demand recall tool (Agents SDK) ───────────────────────────

@pytest.mark.skipif(
    not _AGENTS_SDK_AVAILABLE, reason="openai-agents not installed",
)
class TestRecallTool:
    """Exercised only when ``openai-agents`` is present on the test host."""

    def test_make_context_retrieval_tool_returns_function_tool(
        self, mock_async_clients,
    ) -> None:
        adapter = OpenAIAdapter(agent_id="a")
        tool = adapter.make_context_retrieval_tool("ses-1", "o", auth=AUTH)
        # Agents SDK function_tool wraps the callable in a FunctionTool object;
        # name should flow through name_override. Duck-type the result rather
        # than importing the Agents SDK class in the test.
        assert getattr(tool, "name", None) == "recall_customer_context" or callable(tool)


# Constructor's SDK-missing warning + the lazy ImportError from the recall
# tool are covered in test_sdk_missing.py (matches the Claude/ADK layout).


# ─── PR-review regression tests ──────────────────────────────────

class TestFastContextSeedingAtOpen:
    """Finding #1: push() in auto mode must seed fast-context on the first turn
    of a session and skip the seed on later turns (same cadence as Claude's
    UserPromptSubmit hook). A prior revision had _should_inject_fast_context
    defined but never called — making ``auto`` behave identically to ``manual``.
    """

    async def test_push_seeds_fast_context_once_per_session(
        self, mock_async_clients,
    ) -> None:
        """A successful auto-seed must also cache the payload so the recall
        tool serves it without a second Beacon round-trip."""
        adapter = OpenAIAdapter(agent_id="a")
        payload = {"userContext": [{"k": "v"}]}
        with patch(
            "agentic_context_openai.adapter.AsyncSessionManager"
        ) as MockMgr:
            mgr = MagicMock()
            mgr._owner_id = "o"
            mgr.ingest = AsyncMock(return_value=None)
            mgr.get_context = AsyncMock(return_value={"userContext": []})
            MockMgr.return_value = mgr
            with patch.object(
                adapter, "get_context", AsyncMock(return_value=payload),
            ) as seed:
                await adapter.push(
                    "ses-open", messages=[{"role": "user", "content": "hi"}],
                    auth=AUTH,
                )
                await adapter.push(
                    "ses-open", messages=[{"role": "user", "content": "again"}],
                    auth=AUTH,
                )
                assert seed.await_count == 1
        # Cached once, for this session on this auth's connection only.
        assert [k[0] for k in adapter._seeded_contexts] == ["ses-open"]
        assert list(adapter._seeded_contexts.values()) == [payload]

    async def test_push_in_manual_mode_does_not_seed(
        self, mock_async_clients,
    ) -> None:
        adapter = OpenAIAdapter(
            agent_id="a", context_mode="manual")
        with patch(
            "agentic_context_openai.adapter.AsyncSessionManager"
        ) as MockMgr:
            mgr = MagicMock()
            mgr._owner_id = "o"
            mgr.ingest = AsyncMock(return_value=None)
            MockMgr.return_value = mgr
            with patch.object(
                adapter, "get_context", AsyncMock(return_value={"userContext": []}),
            ) as seed:
                await adapter.push(
                    "ses-m", messages=[{"role": "user", "content": "hi"}],
                    auth=AUTH,
                )
                seed.assert_not_awaited()

    async def test_failed_seed_does_not_mark_session_opened(
        self, mock_async_clients,
    ) -> None:
        """When the auto-seed raises, the session must stay un-opened so the
        next push retries the seed. A prior revision marked opened regardless
        of success, swallowing every retry."""
        adapter = OpenAIAdapter(agent_id="a")
        with patch(
            "agentic_context_openai.adapter.AsyncSessionManager"
        ) as MockMgr:
            mgr = MagicMock()
            mgr._owner_id = "o"
            mgr.ingest = AsyncMock(return_value=None)
            MockMgr.return_value = mgr
            with patch.object(
                adapter, "get_context",
                AsyncMock(side_effect=RuntimeError("boom")),
            ) as seed:
                await adapter.push(
                    "ses-fail", messages=[{"role": "user", "content": "hi"}],
                    auth=AUTH,
                )
                await adapter.push(
                    "ses-fail", messages=[{"role": "user", "content": "again"}],
                    auth=AUTH,
                )
                # Both pushes must retry the seed — the first failure doesn't
                # count as "opened".
                assert seed.await_count == 2
        assert "ses-fail" not in adapter._fast_context_seeded
        assert not adapter._seeded_contexts


async def _invoke_openai_tool(tool, **kwargs) -> str:
    """Invoke an Agents SDK FunctionTool wrapper and return its raw string result."""
    import json as _json
    from agents.tool_context import ToolContext

    ctx = ToolContext(
        context=None, tool_name=tool.name,
        tool_call_id="call_test", tool_arguments={},
    )
    return await tool.on_invoke_tool(ctx, _json.dumps(kwargs))


class TestRecallToolSessionBinding:
    """Tools built without a session read the CALLING owner's last-written
    session — never the adapter's most recent one (another user's) — and
    answer not_ready while that owner has none."""

    async def test_unbound_recall_is_not_ready_until_the_owner_writes(
        self, mock_async_clients,
    ) -> None:
        import json as _json

        adapter = OpenAIAdapter(agent_id="a", context_mode="manual")
        # Another owner's session must not leak to this owner's tool.
        await adapter.push(
            "other-session", messages=[{"role": "user", "content": "hi"}],
            auth=ctx_auth("someone-else"),
        )
        tool = adapter.make_context_retrieval_tool(auth=AUTH)  # no session_id bound
        payload = _json.loads(await _invoke_openai_tool(tool))
        assert payload["status"] == "not_ready"
        mock_async_clients["retrieval"].get_context.assert_not_awaited()

    async def test_unbound_recall_falls_back_to_the_owners_session(
        self, mock_async_clients,
    ) -> None:
        adapter = OpenAIAdapter(agent_id="a", context_mode="manual")
        await adapter.push(
            "ses-o", messages=[{"role": "user", "content": "hi"}], auth=AUTH,
        )
        await adapter.push(
            "ses-x", messages=[{"role": "user", "content": "hi"}],
            auth=ctx_auth("x"),
        )
        tool = adapter.make_context_retrieval_tool(auth=AUTH)
        await _invoke_openai_tool(tool)
        args = mock_async_clients["retrieval"].get_context.call_args.args
        assert args[0] == "ses-o"
        assert "o" in args

    async def test_unbound_pack_tool_is_not_ready_until_the_owner_writes(
        self, mock_async_clients,
    ) -> None:
        import json as _json

        adapter = OpenAIAdapter(agent_id="a", context_mode="manual")
        await adapter.push(
            "other-session", messages=[{"role": "user", "content": "hi"}],
            auth=ctx_auth("someone-else"),
        )
        tool = adapter.make_get_context_pack_tool(["profile"], auth=AUTH)
        raw = await _invoke_openai_tool(tool, context_pack_id="profile", params="")
        payload = _json.loads(raw)
        assert payload["status"] == "not_ready"
        assert "no session" in payload["detail"]

    async def test_unbound_pack_tool_falls_back_to_the_owners_session(
        self, mock_async_clients,
    ) -> None:
        adapter = OpenAIAdapter(agent_id="a", context_mode="manual")
        mock_async_clients["retrieval"].get_context_pack = AsyncMock(
            return_value={"ok": True},
        )
        await adapter.push(
            "ses-o", messages=[{"role": "user", "content": "hi"}], auth=AUTH,
        )
        tool = adapter.make_get_context_pack_tool(["profile"], auth=AUTH)
        await _invoke_openai_tool(tool, context_pack_id="profile", params="")
        args = mock_async_clients["retrieval"].get_context_pack.call_args.args
        assert args[:2] == ("ses-o", "o")

    async def test_recall_serves_the_seed_once_then_reads_live(
        self, mock_async_clients,
    ) -> None:
        """The auto-seed payload is served to the turn's first recall only;
        later recalls read live, so nothing stale follows the turn's writes."""
        adapter = OpenAIAdapter(agent_id="a")
        seeded = {"userContext": [{"fact": "seeded"}]}
        live = {"userContext": [{"fact": "live"}]}
        mock_async_clients["retrieval"].get_context = AsyncMock(return_value=seeded)
        await adapter.push(
            "ses-s", messages=[{"role": "user", "content": "hi"}], auth=AUTH,
        )
        assert mock_async_clients["retrieval"].get_context.await_count == 1
        mock_async_clients["retrieval"].get_context = AsyncMock(return_value=live)
        tool = adapter.make_context_retrieval_tool(session_id="ses-s", auth=AUTH)
        assert "seeded" in await _invoke_openai_tool(tool)
        mock_async_clients["retrieval"].get_context.assert_not_awaited()
        assert "live" in await _invoke_openai_tool(tool)
        assert mock_async_clients["retrieval"].get_context.await_count == 1

    async def test_seed_is_dropped_on_release(self, mock_async_clients) -> None:
        adapter = OpenAIAdapter(agent_id="a")
        auth = ctx_auth("o")
        await adapter.push(
            "ses-r", messages=[{"role": "user", "content": "hi"}], auth=auth,
        )
        assert adapter._seeded_contexts
        await adapter.release(auth)
        assert not adapter._seeded_contexts

    async def test_recall_cache_is_per_connection(
        self, mock_async_clients,
    ) -> None:
        """A seed cached on one auth's connection is never served to another
        auth, even for the same session id."""
        adapter = OpenAIAdapter(agent_id="a")
        mock_async_clients["retrieval"].get_context = AsyncMock(
            return_value={"userContext": [{"secret": "A"}]},
        )
        await adapter.push(
            "ses-A", messages=[{"role": "user", "content": "hi"}],
            auth=ctx_auth("owner-A"),
        )
        mock_async_clients["retrieval"].get_context = AsyncMock(
            return_value={"userContext": []},
        )
        # Same owner, new auth (a new sign-in): a different connection.
        tool = adapter.make_context_retrieval_tool(
            session_id="ses-A", auth=ctx_auth("owner-A"),
        )
        raw = await _invoke_openai_tool(tool)
        assert "secret" not in raw
        mock_async_clients["retrieval"].get_context.assert_awaited_once()


class TestRecallToolDropsOwnerIdFromModelParams:
    """Finding #2: the model's free-form ``params`` JSON must never place
    ``owner_id`` on the outgoing request — the parsing boundary strips it.
    """

    async def test_pack_tool_strips_model_owner_id(
        self, mock_async_clients,
    ) -> None:
        import json as _json

        adapter = OpenAIAdapter(agent_id="a")
        tool = adapter.make_get_context_pack_tool(
            ["profile"], session_id="ses-pack",
            auth=AUTH,
        )
        mock_async_clients["retrieval"].get_context_pack = AsyncMock(
            return_value={"ok": True},
        )
        await _invoke_openai_tool(
            tool,
            context_pack_id="profile",
            params=_json.dumps({"owner_id": "attacker"}),
        )
        _, kwargs = mock_async_clients["retrieval"].get_context_pack.call_args
        sent_params = kwargs["params"]
        # owner_id was stripped at the parsing boundary — not present in the
        # outgoing params. (The retrieval client re-stamps it from the trusted
        # argument on the request body itself, but params stays clean.)
        assert "owner_id" not in sent_params


class TestManagerPerOwner:
    """One session serves one owner: a second owner on a known session is
    refused, so neither transcript is attributed to the other on Beacon."""

    async def test_each_owner_gets_its_own_manager(
        self, mock_async_clients,
    ) -> None:
        adapter = OpenAIAdapter(agent_id="a")
        with patch(
            "agentic_context_openai.adapter.AsyncSessionManager"
        ) as MockMgr:
            mgr = MagicMock()
            mgr._owner_id = "alice"
            mgr.ingest = AsyncMock(return_value=None)
            MockMgr.return_value = mgr
            await adapter.push(
                "ses-shared", messages=[{"role": "user", "content": "hi"}],
                auth=ctx_auth("alice"),
            )
            await adapter.push(
                "ses-bob", messages=[{"role": "user", "content": "hi"}],
                auth=ctx_auth("bob"),
            )
            with pytest.raises(ValueError, match="belongs to another owner"):
                await adapter.push(
                    "ses-shared", messages=[{"role": "user", "content": "hi"}],
                    auth=ctx_auth("bob"),
                )
            # Same owner, new auth (a new sign-in) keeps the session.
            await adapter.push(
                "ses-shared", messages=[{"role": "user", "content": "again"}],
                auth=ctx_auth("alice"),
            )
        owners = [c.kwargs["owner_id"] for c in MockMgr.call_args_list]
        assert owners[:2] == ["alice", "bob"]
        assert set(owners) == {"alice", "bob"}

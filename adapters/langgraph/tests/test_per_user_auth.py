# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""One credential-free ``LangGraphAdapter`` serving many end users via per-call ``auth=``.

Every Beacon call passes the end user's auth and runs on that auth's own
connection (its token), sharing one HTTP pool with every other user:

- ``UserContextAuth``: owner = the signed-in user (``owner_id=`` must match);
- ``ContextAuth(..., aid=, xid=)``: owner = ``xid`` (``owner_id=`` ignored).

``release(auth)`` is final; ``end_session`` never closes an auth.
"""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from agentic_context import CONTEXT_PACK_INSTRUCTION

from agentic_context_langgraph import LangGraphAdapter
from agentic_context_langgraph.adapter import _CONN_KEY

from ._auth import ctx_auth, signed_in
from .conftest import BASE_URL, _build_graph, mock_beacon_endpoints

ALICE = "005000000000001AAA"
BOB = "005000000000002AAA"
user_auth = signed_in  # a signed-in user's UserContextAuth, token ``tok-<user_id>``


def _record(session_id: str):
    from datetime import datetime, timezone

    from agentic_context import Record

    return Record(
        event_id=f"e-{session_id}",
        session_id=session_id,
        agent_id="bot",
        event_type="user_message",
        participant_id=ALICE,
        content="hi",
        timestamp=datetime.now(timezone.utc),
    )


def user_only(**kw) -> LangGraphAdapter:
    """A credential-free adapter: every call passes auth=."""
    kw.setdefault("graph", _build_graph())
    kw.setdefault("agent_id", "bot")
    kw.setdefault("context_mode", "manual")
    return LangGraphAdapter(**kw)


@pytest.fixture
def beacon(respx_mock):
    routes = mock_beacon_endpoints(respx_mock)
    respx_mock.get(url__regex=rf"^{BASE_URL}/.*").mock(
        return_value=httpx.Response(200, json={"userContext": []})
    )
    return routes


def entries_by_token(routes) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for call in routes["add_entries"].calls:
        tok = call.request.headers["authorization"].removeprefix("Bearer ")
        out.setdefault(tok, []).append(json.loads(call.request.content))
    return out


# ── routing ───────────────────────────────────────────────────────────────


async def test_two_users_post_with_their_own_token_and_owner(beacon) -> None:
    alice, bob = user_auth(ALICE), user_auth(BOB)
    async with user_only() as a:
        await a.run("hi", session_id="sa", auth=alice)
        await a.run("hi", session_id="sb", auth=bob)
        await a.run("again", session_id="sa", auth=alice)
        assert len(a._conns.users.live()) == 2
    by_tok = entries_by_token(beacon)
    assert set(by_tok) == {f"tok-{ALICE}", f"tok-{BOB}"}
    for user_id in (ALICE, BOB):
        for body in by_tok[f"tok-{user_id}"]:
            assert body["conversationOwnerId"] == user_id
    assert len(by_tok[f"tok-{ALICE}"]) == 2
    for call in beacon["create_conv"].calls:
        tok = call.request.headers["authorization"].removeprefix("Bearer ")
        assert json.loads(call.request.content)["conversationOwnerId"] == tok.removeprefix("tok-")
    assert beacon["close_sess"].call_count == 0


async def test_signed_in_user_and_xid_auths_coexist(beacon) -> None:
    """A UserContextAuth and an end user's ContextAuth each post on their own
    token; the ContextAuth's owner is its xid even when owner_id= says otherwise."""
    cust = ctx_auth("cust-1", token="tok-cust-1")
    async with user_only() as a:
        await a.run("hi", session_id="s-cust", owner_id="ignored", auth=cust)
        await a.run("hi", session_id="s-alice", auth=user_auth(ALICE))
    by_tok = entries_by_token(beacon)
    assert by_tok["tok-cust-1"][0]["conversationOwnerId"] == "cust-1"
    assert by_tok[f"tok-{ALICE}"][0]["conversationOwnerId"] == ALICE


async def test_stream_user_record_carries_signed_in_user(beacon) -> None:
    async with user_only() as a:
        records = [r async for r in a.stream("hi", "s", auth=user_auth(ALICE))]
    kinds = [r.event_type for r in records]
    assert kinds[0] == "user_message" and "agent_response" in kinds
    assert records[0].participant_id == ALICE


async def test_every_call_without_auth_raises(beacon) -> None:
    async with user_only() as a:
        with pytest.raises(ValueError, match="auth= is required"):
            await a.run("hi", session_id="s")
        with pytest.raises(ValueError, match="auth= is required"):
            await a.run("hi", session_id="s", owner_id=ALICE)
        with pytest.raises(ValueError, match="auth= is required"):
            await a.ingest([_record("s")])
    assert beacon["create_conv"].call_count == 0


async def test_unknown_auth_type_rejected(beacon) -> None:
    async with user_only() as a:
        with pytest.raises(ValueError, match="UserContextAuth"):
            await a.run("hi", session_id="s", auth=object())


async def test_owner_id_with_auth_must_be_the_users_own(beacon) -> None:
    alice = user_auth(ALICE)
    async with user_only() as a:
        for owner_id in (BOB, ALICE[:15], ""):
            with pytest.raises(ValueError, match="doesn't match the signed-in user"):
                await a.run("hi", session_id="s", owner_id=owner_id, auth=alice)
        assert beacon["add_entries"].call_count == 0
        await a.run("hi", session_id="s", owner_id=ALICE, auth=alice)
        await a.run("hi", session_id="s", auth=alice)
    assert beacon["add_entries"].call_count == 2


async def test_ingest_routes_through_the_users_connection(beacon) -> None:
    alice = user_auth(ALICE)
    graph = _build_graph(checkpointer=True)
    async with user_only(graph=graph) as a:
        await a.run("hi", session_id="s", auth=alice)
        records = a.snapshot("s")
        assert "user_message" in [r.event_type for r in records]
        await a.ingest(records, auth=alice)
        with pytest.raises(ValueError, match="auth= is required"):
            await a.ingest(records)
        await a.ingest([])  # no-op
    assert set(entries_by_token(beacon)) == {f"tok-{ALICE}"}
    assert beacon["add_entries"].call_count == 2


async def test_context_pack_reads_use_the_users_connection(beacon) -> None:
    alice = user_auth(ALICE)
    async with user_only() as a:
        text = await a.get_context_pack_instruction("s", auth=alice)
        assert isinstance(text, str) and text
        await a.get_context_pack_list(auth=alice)
        assert len(a._conns.users.live()) == 1


async def test_context_pack_reads_without_auth_fall_back(beacon) -> None:
    """No auth: the bundled instruction, no catalog, no connection opened."""
    async with user_only() as a:
        assert await a.get_context_pack_instruction("s") == CONTEXT_PACK_INSTRUCTION
        assert await a.get_context_pack_list() is None
        assert a._conns.users.live() == []
    assert beacon["create_conv"].call_count == 0


# ── tools ─────────────────────────────────────────────────────────────────


async def test_tool_connection_follows_run_config(beacon) -> None:
    alice = user_auth(ALICE)
    async with user_only() as a:
        await a.run("hi", session_id="sa", auth=alice)
        [(key, conn)] = a._conns.users.live()
        assert a._connection_for("sa", {_CONN_KEY: key}) is conn
        # No key (a tool outside stream()) or an unknown one: no connection.
        assert a._connection_for("sa", {}) is None
        assert a._connection_for("x", {_CONN_KEY: "default"}) is None
        await a.release(alice)
        assert a._connection_for("sa", {_CONN_KEY: key}) is None


async def test_recall_tool_without_connection_on_user_session_is_empty(beacon) -> None:
    alice = user_auth(ALICE)
    async with user_only() as a:
        await a.run("hi", session_id="sa", auth=alice)
        tool = a.make_context_retrieval_tool()
        result = await tool.ainvoke({}, config={"configurable": {"thread_id": "sa"}})
    assert result == {"userContext": []}


async def test_pack_tool_without_connection_is_not_ready(beacon) -> None:
    alice = user_auth(ALICE)
    async with user_only() as a:
        await a.run("hi", session_id="sa", auth=alice)
        tool = a.make_get_context_pack_tool(["p"])
        result = await tool.ainvoke(
            {"context_pack_id": "p"}, config={"configurable": {"thread_id": "sa"}}
        )
    assert result["status"] == "not_ready"
    assert result["detail"] == "no open connection for this turn"


async def test_released_auth_is_refused_everywhere_without_a_new_exchange(beacon) -> None:
    alice = user_auth(ALICE)
    async with user_only() as a:
        await a.run("hi", session_id="sa", auth=alice)
        [(key, _)] = a._conns.users.live()
        await a.release(alice)
        exchanges = alice.exchanges  # after release's own flush
        tool = a.make_get_context_pack_tool(["p"])
        result = await tool.ainvoke(
            {"context_pack_id": "p"},
            config={"configurable": {"thread_id": "sa", _CONN_KEY: key}},
        )
        assert result["status"] == "not_ready"
        with pytest.raises(RuntimeError, match="was released"):
            await a.run("hi", session_id="sa", auth=alice)
        with pytest.raises(RuntimeError, match="was released"):
            await a.get_context_pack_instruction("sa", auth=alice)
        with pytest.raises(RuntimeError, match="was released"):
            await a.ingest([_record("sa")], auth=alice)
        assert alice.exchanges == exchanges and a._conns.users.live() == []


async def test_context_pack_catalog_is_per_agent_not_per_user(beacon) -> None:
    """By design one catalog serves the adapter (it depends only on the
    agent): a user whose own fetch fails sees the catalog another user's
    session fetched."""
    alice, bob = user_auth(ALICE), user_auth(BOB)
    catalog = {"contextPacks": [{"contextPackId": "p1", "description": "d"}]}
    async with user_only() as a:
        fetched_by: list[str] = []

        async def fetch(conn):
            [owner] = [o for o, c in owners_by_conn(a).items() if c is conn]
            fetched_by.append(owner)
            return catalog if owner == ALICE else None

        a._fetch_context_pack_list = fetch  # type: ignore[method-assign]
        await a.run("hi", session_id="sa", auth=alice)
        await a.run("hi", session_id="sb", auth=bob)
        assert fetched_by == [ALICE, BOB]
        assert a._allowed_pack_ids == {"p1"}
        assert '"p1"' in a._allowed_context_pack_list


def owners_by_conn(a: LangGraphAdapter) -> dict:
    return {b.owner: a._conns.lookup(b.conn_key) for b in a._session_owner.values()}


async def test_release_forgets_the_users_sessions(beacon) -> None:
    """``release(auth)`` closes that user's connection but keeps the sessions'
    owners: Alice's sessions stay hers, so a re-sign-in resumes them, another
    user can't claim them, and a resumed turn gets a new interaction id."""
    alice, bob = user_auth(ALICE), user_auth(BOB)
    async with user_only() as a:
        first = await a.run("hi", session_id="sa", auth=alice)
        await a.run("hi", session_id="sa2", auth=alice)
        await a.run("hi", session_id="sb", auth=bob)
        await a.release(alice)
        assert set(a._session_owner) == {"sa", "sa2", "sb"}
        assert not any(k[1] == ALICE for k in a._owned_managers)
        # Another user can't take a signed-out user's session.
        with pytest.raises(ValueError, match="belongs to another owner"):
            await a.run("hi", session_id="sa", auth=bob)
        # Alice signs in again: her sessions are still hers, with new turn ids.
        again = user_auth(ALICE)
        records = await a.run("back", session_id="sa", auth=again)
        assert records[0].interaction_id.startswith("turn-sa-")
        assert records[0].interaction_id != first[0].interaction_id
        with pytest.raises(ValueError, match="belongs to another owner"):
            await a.run("hi", session_id="sb", auth=again)


# ── lifecycle ─────────────────────────────────────────────────────────────


def gate_prefetch(a: LangGraphAdapter) -> tuple[asyncio.Event, asyncio.Event]:
    """Park stream() in its pre-graph context fetch until ``gate`` is set."""
    gate, entered = asyncio.Event(), asyncio.Event()
    orig = a._maybe_fetch_and_inject_context

    async def gated(inputs, session_id, owner, conn):
        entered.set()
        await gate.wait()
        return await orig(inputs, session_id, owner, conn)

    a._maybe_fetch_and_inject_context = gated  # type: ignore[method-assign]
    return gate, entered


async def test_release_during_the_pre_graph_fetch_stops_the_turn(beacon) -> None:
    alice = user_auth(ALICE)
    async with user_only() as a:
        gate, entered = gate_prefetch(a)
        task = asyncio.create_task(a.run("hi", session_id="sa", auth=alice))
        await entered.wait()
        [(key, conn)] = a._conns.users.live()
        assert len(a._active_turns) == 1  # tracked before the first await
        await a.release(alice)
        gate.set()
        with pytest.raises(RuntimeError, match="before the graph ran"):
            await task
        assert conn.closed and a._active_turns == set()
        assert not any(k[2] == key for k in a._owned_managers)
    assert beacon["add_entries"].call_count == 0


@pytest.mark.parametrize("per_user", [True, False], ids=["user", "xid"])
async def test_close_during_the_pre_graph_fetch_stops_the_turn(beacon, per_user) -> None:
    a = user_only()
    await a.__aenter__()
    gate, entered = gate_prefetch(a)
    auth = user_auth(ALICE) if per_user else ctx_auth("cust-1")
    task = asyncio.create_task(a.run("hi", session_id="s", auth=auth))
    await entered.wait()
    await a.close()
    gate.set()
    with pytest.raises(RuntimeError, match="before the graph ran"):
        await task
    assert a._owned_managers == {} and a._active_turns == set()
    assert beacon["add_entries"].call_count == 0


async def test_flush_on_a_closed_connection_reports_instead_of_building_a_manager(beacon) -> None:
    errors = []
    async with user_only(on_error=errors.append) as a:
        await a.run("hi", session_id="sa", auth=user_auth(ALICE))
        [(_, conn)] = a._conns.users.live()
        conn.closed = True
        before = dict(a._owned_managers)
        from agentic_context_langgraph.adapter import _ToolCaptureHandler, _TurnBatch

        turn = _TurnBatch("sb", ALICE, conn, _ToolCaptureHandler(a, "sb", "turn-sb-0"))
        turn.records.append(_record("sb"))
        await a._flush_turn(turn)
        assert a._owned_managers == before
        with pytest.raises(RuntimeError, match="was closed"):
            a._mgr_for("sb", ALICE, conn)
    assert [e.phase for e in errors] == ["ingest"]
    assert "not ingested" in str(errors[0].exception)


async def test_release_closes_one_user_and_detaches(beacon) -> None:
    alice, bob = user_auth(ALICE), user_auth(BOB)
    async with user_only() as a:
        await a.run("hi", session_id="sa", auth=alice)
        await a.run("hi", session_id="sb", auth=bob)
        assert len(alice._attached) == 2 and len(bob._attached) == 2
        await a.release(alice)
        await a.release(alice)  # repeat is a no-op
        assert alice._attached == []
        assert len(bob._attached) == 2
        assert not any(k[1] == ALICE for k in a._owned_managers)
        assert not a._conns.users._http.is_closed  # shared, still serving Bob
        await a.run("more", session_id="sb", auth=bob)
        with pytest.raises(RuntimeError, match="was released"):
            await a.run("back", session_id="sa", auth=alice)  # release is final
        again = user_auth(ALICE)  # the user signs in again
        await a.run("back", session_id="sa", auth=again)
        assert len(again._attached) == 2 and alice._attached == []


async def test_xid_auth_serves_its_sessions_until_released(beacon) -> None:
    """One ContextAuth serves all of its owner's sessions on one connection;
    end_session keeps it open, release(auth) is final."""
    cust = ctx_auth("cust-1")
    async with user_only() as a:
        await a.run("hi", session_id="s1", auth=cust)
        await a.run("hi", session_id="s2", auth=cust)
        await a.end_session("s1")
        await a.run("back", session_id="s1", auth=cust)
        assert cust.exchanges == 1 and len(cust._attached) == 2
        await a.release(cust)
        assert cust._attached == [] and not any(k[1] == "cust-1" for k in a._owned_managers)
        with pytest.raises(RuntimeError, match="was released"):
            await a.run("again", session_id="s1", auth=cust)


async def test_close_closes_all_and_later_calls_raise(beacon) -> None:
    alice, bob = user_auth(ALICE), user_auth(BOB)
    a = user_only()
    async with a:
        await a.run("hi", session_id="sa", auth=alice)
        await a.run("hi", session_id="sb", auth=bob)
        http = a._conns.users._http
    await a.close()  # idempotent
    assert http.is_closed
    assert alice._attached == [] and bob._attached == []
    assert a._owned_managers == {}
    with pytest.raises(RuntimeError, match="closed"):
        await a.run("hi", session_id="sa", auth=alice)


async def test_calls_before_enter_raise() -> None:
    a = user_only()
    with pytest.raises(RuntimeError, match="async with"):
        await a.run("hi", session_id="s", auth=user_auth(ALICE))


async def test_users_share_one_cookie_free_http_client(beacon) -> None:
    alice, bob = user_auth(ALICE), user_auth(BOB)
    async with user_only() as a:
        await a.run("hi", session_id="sa", auth=alice)
        await a.run("hi", session_id="sb", auth=bob)
        http = a._conns.users._http
        clients = [c for _, conn in a._conns.users.live() for c in (conn.ingest, conn.retrieval)]
        assert len(clients) == 4
        assert all(c._client._http is http for c in clients)
        http.cookies.set("sid", "leak", domain="beacon.example.com")
        assert len(http.cookies.jar) == 0


def test_constructor_rejects_any_auth() -> None:
    """No auth ever goes on the constructor: it goes per call."""
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        LangGraphAdapter(graph=_build_graph(), agent_id="bot", auth=user_auth(ALICE))


# ── session bindings in memory ────────────────────────────────────────────


async def test_owner_ids_are_not_normalised(beacon) -> None:
    """A 15- and an 18-char id of the same user are different owners: the
    second may not use the first's session."""
    async with user_only() as a:
        await a.run("hi", session_id="s", auth=ctx_auth(ALICE[:15]))
        with pytest.raises(ValueError, match="belongs to another owner"):
            await a.run("again", session_id="s", auth=ctx_auth(ALICE))
        await a.run("again", session_id="s2", auth=ctx_auth(ALICE))
        assert [k[1] for k in a._owned_managers] == [ALICE[:15], ALICE]


async def test_a_never_used_released_auth_is_refused_with_no_token_exchange(beacon) -> None:
    alice = user_auth(ALICE)
    async with user_only() as a:
        await a.release(alice)
        with pytest.raises(RuntimeError, match="was released"):
            await a.run("hi", session_id="sa", auth=alice)
        with pytest.raises(RuntimeError, match="was released"):
            await a.ingest([_record("sa")], auth=alice)
        with pytest.raises(RuntimeError, match="was released"):
            await a.get_context_pack_instruction("sa", auth=alice)
        assert alice.exchanges == 0

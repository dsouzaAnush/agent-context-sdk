# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""One ``OpenAIAdapter``, many end users: every Beacon call takes the user's
``auth=`` (a signed-in ``UserContextAuth``, owner = ``auth.user_id``, or a
``ContextAuth`` acting for one end user, owner = its ``xid``). Each auth gets
its own connection; all of them share one HTTP pool.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import warnings
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx
from agentic_context import ContextAuth
from agentic_context.auth import UserContextAuth

from agentic_context_openai import OpenAIAdapter

_AGENTS_SDK_AVAILABLE = importlib.util.find_spec("agents") is not None
needs_sdk = pytest.mark.skipif(not _AGENTS_SDK_AVAILABLE, reason="openai-agents not installed")

ALICE = "005000000000001AAA"
BOB = "005000000000002AAA"
SVC = "svc-owner"
HOST = "https://tse.example.com"
MSG = [{"role": "user", "content": "hello"}]


CREDS = {
    "private_key": "-----BEGIN PRIVATE KEY-----\nMIIfake\n-----END PRIVATE KEY-----",
    "consumer_key": "3MVG.test",
    "subject": "user@org.com",
    "login_url": "login.salesforce.com",
}


def _faked(auth, owner: str, token: str | None, *, user: bool):
    """Fake the token exchange (token ``tok-<owner>`` on HOST), counting exchanges."""
    auth.exchanges = 0  # type: ignore[attr-defined]
    tok = token or f"tok-{owner}"

    def fetch() -> tuple[str, str]:
        if user:
            auth._user_id = owner
        auth.exchanges += 1  # type: ignore[attr-defined]
        return tok, HOST

    async def afetch() -> tuple[str, str]:
        await asyncio.sleep(0)
        return fetch()

    auth.get_token = fetch  # type: ignore[method-assign]
    auth.aget_token = afetch  # type: ignore[method-assign]
    return auth


def user_auth(user_id: str, token: str | None = None) -> UserContextAuth:
    """A signed-in user (owner = user_id)."""
    auth = UserContextAuth(
        refresh_token="rt", consumer_key="ck", login_url="login.example.com", aid="agent-1",
    )
    return _faked(auth, user_id, token, user=True)


def cust(xid: str, token: str | None = None) -> ContextAuth:
    """A service account acting for one end user (owner = xid)."""
    return _faked(ContextAuth(**CREDS, aid="agent-1", xid=xid), xid, token, user=False)


def make(**kw) -> OpenAIAdapter:
    kw.setdefault("context_mode", "manual")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return OpenAIAdapter("agent-1", **kw)


def user_only(**kw) -> OpenAIAdapter:
    """The only shape: no credentials, every Beacon call passes auth=."""
    return make(**kw)


@pytest.fixture
def svc() -> ContextAuth:
    """A service account acting for end user SVC (token ``svc-tok``)."""
    return cust(SVC, token="svc-tok")


@pytest.fixture
def alice() -> UserContextAuth:
    return user_auth(ALICE)


@pytest.fixture
def bob() -> UserContextAuth:
    return user_auth(BOB)


@pytest.fixture
def beacon(respx_mock):
    respx_mock.route(host="tse.example.com").mock(return_value=httpx.Response(200, json={}))
    return respx_mock


def token_of(request: httpx.Request) -> str:
    return request.headers["authorization"].removeprefix("Bearer ")


def entries_by_token(respx_mock) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for call in respx_mock.calls:
        if call.request.url.path.endswith("/entries"):
            out.setdefault(token_of(call.request), []).append(json.loads(call.request.content))
    return out


def tokens(respx_mock) -> set[str]:
    return {token_of(c.request) for c in respx_mock.calls}


async def invoke(tool, **kwargs) -> dict:
    from agents.tool_context import ToolContext

    ctx = ToolContext(context=None, tool_name=tool.name, tool_call_id="call_t", tool_arguments={})
    return json.loads(await tool.on_invoke_tool(ctx, json.dumps(kwargs)))


# ── constructor ───────────────────────────────────────────────────────────


def test_constructor_builds_no_connection() -> None:
    a = user_only()
    assert a._users.live() == []


@pytest.mark.parametrize(
    "kw",
    [
        {"owner_id": "u"},
        {"auth": "user"},
        {"private_key": "k", "consumer_key": "c", "subject": "s", "login_url": "l"},
        {"secrets_api_key": "sk"},
        {"secrets_url": "https://s"},
    ],
    ids=["owner_id", "auth", "inline-creds", "secrets-api-key", "secrets-url"],
)
def test_constructor_takes_no_credentials(kw) -> None:
    """A signed-in user or end customer never gets their own adapter: auth= goes per call."""
    if kw.get("auth") == "user":
        kw = {"auth": user_auth(ALICE)}
    with pytest.raises(TypeError):
        make(**kw)


# ── routing ───────────────────────────────────────────────────────────────


async def test_two_users_post_with_their_own_token_and_owner(alice, bob, beacon) -> None:
    a = user_only()
    await a.push("sa", messages=MSG, auth=alice)
    await a.push("sb", messages=MSG, auth=bob)
    await a.push("sa", messages=MSG, auth=alice)
    assert len(a._users.live()) == 2
    await a.close()
    by_tok = entries_by_token(beacon)
    assert set(by_tok) == {f"tok-{ALICE}", f"tok-{BOB}"}
    for user_id in (ALICE, BOB):
        for body in by_tok[f"tok-{user_id}"]:
            assert body["conversationOwnerId"] == user_id
    assert len(by_tok[f"tok-{ALICE}"]) == 2


async def test_context_and_user_auths_coexist(alice, svc, beacon) -> None:
    a = user_only()
    await a.push("s-svc", messages=MSG, auth=svc)
    await a.push("s-alice", messages=MSG, auth=alice)
    assert len(a._users.live()) == 2
    await a.close()
    by_tok = entries_by_token(beacon)
    assert by_tok["svc-tok"][0]["conversationOwnerId"] == SVC
    assert by_tok[f"tok-{ALICE}"][0]["conversationOwnerId"] == ALICE


async def test_every_beacon_call_without_auth_raises(beacon) -> None:
    from agentic_context import CONTEXT_PACK_INSTRUCTION

    a = user_only()
    with pytest.raises(ValueError, match="auth= is required"):
        await a.push("s", messages=MSG)
    with pytest.raises(ValueError, match="auth= is required"):
        await a.get_context("s")
    with pytest.raises(ValueError, match="auth= is required"):
        await a.list_sessions()
    with pytest.raises(ValueError, match="auth= is required"):
        a.instructions_provider("base", "s")
    # No auth means no server-published instruction: the bundled text.
    assert await a.get_context_pack_instruction("s") == CONTEXT_PACK_INSTRUCTION
    await a.ingest("s", [])  # no-op, needs no connection
    await a.close()
    assert not beacon.calls


async def test_auth_must_be_a_per_call_auth(beacon) -> None:
    a = user_only()
    bad = object()
    with pytest.raises(ValueError, match="auth= takes a UserContextAuth"):
        await a.push("s", messages=MSG, auth=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="auth= takes a UserContextAuth"):
        await a.get_context("s", auth=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="auth= takes a UserContextAuth"):
        a.instructions_provider("base", "s", auth=bad)  # type: ignore[arg-type]
    await a.close()
    assert not beacon.calls


async def test_context_auth_owner_is_xid_and_owner_id_is_ignored(svc, beacon) -> None:
    a = user_only()
    await a.push("s", messages=MSG, owner_id="someone-else", auth=svc)
    await a.close()
    [body] = entries_by_token(beacon)["svc-tok"]
    assert body["conversationOwnerId"] == SVC


async def test_owner_id_with_auth_must_be_the_users_own(alice, beacon) -> None:
    a = user_only()
    for owner_id in (BOB, ALICE[:15], ""):
        with pytest.raises(ValueError, match="doesn't match the signed-in user"):
            await a.push("s", messages=MSG, owner_id=owner_id, auth=alice)
    assert not beacon.calls  # refused before any write
    await a.push("s", messages=MSG, owner_id=ALICE, auth=alice)
    await a.close()
    [body] = entries_by_token(beacon)[f"tok-{ALICE}"]
    assert body["conversationOwnerId"] == ALICE


async def test_reads_use_the_users_connection(alice, beacon) -> None:
    a = user_only()
    await a.get_context("s", auth=alice)
    await a.get_session("s", auth=alice)
    await a.list_sessions(auth=alice)
    text = await a.get_context_pack_instruction("s", auth=alice)
    assert isinstance(text, str) and text
    with pytest.raises(ValueError, match="doesn't match the signed-in user"):
        await a.list_sessions(owner_id=BOB, auth=alice)
    await a.close()
    assert beacon.calls and tokens(beacon) == {f"tok-{ALICE}"}


async def test_call_without_session_uses_only_the_callers_own_session(alice, bob, beacon) -> None:
    """session_id=None falls back to the CALLER's last-written session only:
    reads, writes and tools never hand Bob Alice's session."""
    a = user_only()
    await a.push("sa", messages=MSG, auth=alice)
    assert not hasattr(a, "session_id")  # not owner-scoped: removed
    assert await a.get_context(auth=bob) is None
    assert await a.get_session(auth=bob) is None
    with pytest.raises(ValueError, match="no session yet"):
        await a.push(messages=MSG, auth=bob)
    with pytest.raises(ValueError, match="no session yet"):
        await a.ingest(None, a.snapshot("x", messages=MSG, owner_id=BOB), auth=bob)
    with pytest.raises(ValueError, match="no session yet"):
        await a.start_session(auth=bob)
    # Alice's write without a session lands on her own last session.
    await a.push(messages=MSG, auth=alice)
    await a.ingest(None, a.snapshot("sa", messages=MSG, owner_id=ALICE), auth=alice)
    await a.close()
    entries = [c for c in beacon.calls if c.request.url.path.endswith("/entries")]
    assert len(entries) == 3
    assert all("/sa/" in c.request.url.path for c in entries)
    assert {token_of(c.request) for c in entries} == {f"tok-{ALICE}"}


async def test_ingest_routes_through_the_users_connection(alice, beacon) -> None:
    a = user_only()
    records = a.snapshot("s", messages=MSG, owner_id=ALICE)
    await a.ingest("s", records, auth=alice)
    with pytest.raises(ValueError, match="auth= is required"):
        await a.ingest("s", records)
    await a.close()
    assert set(entries_by_token(beacon)) == {f"tok-{ALICE}"}


async def test_instructions_provider_routes_through_each_users_connection(
    alice, bob, beacon,
) -> None:
    a = user_only()
    provider = a.instructions_provider("base", "s", auth=alice)  # token not exchanged yet
    text = await provider(None, None)
    assert text.startswith("base")
    # One session, one owner: Bob's turn on Alice's session is refused (his
    # token was not exchanged, so on the turn; once known, at build time).
    with pytest.raises(ValueError, match="belongs to another owner"):
        await a.instructions_provider("base", "s", auth=bob)(None, None)
    with pytest.raises(ValueError, match="belongs to another owner"):
        a.instructions_provider("base", "s", auth=bob)
    bob_text = await a.instructions_provider("base", "s-bob", auth=bob)(None, None)
    assert bob_text.startswith("base")
    with pytest.raises(ValueError, match="doesn't match the signed-in user"):
        a.instructions_provider("base", "s", owner_id=BOB, auth=alice)
    await a.close()
    assert tokens(beacon) == {f"tok-{ALICE}", f"tok-{BOB}"}


# ── tools ─────────────────────────────────────────────────────────────────


@needs_sdk
async def test_recall_tool_reads_on_the_users_connection(alice, beacon) -> None:
    a = user_only()
    tool = a.make_context_retrieval_tool("s", auth=alice)
    payload = await invoke(tool)
    assert "status" not in payload  # a read, not not_ready
    await a.close()
    assert tokens(beacon) == {f"tok-{ALICE}"}


@needs_sdk
async def test_pack_tool_reads_on_the_users_connection(alice, beacon) -> None:
    a = user_only()
    _, pack = a.default_tools("s", valid_pack_ids=["p"], auth=alice)
    result = await invoke(pack, context_pack_id="p", params="")
    assert result["status"] == "ok"
    await a.close()
    assert tokens(beacon) == {f"tok-{ALICE}"}


@needs_sdk
async def test_tool_for_a_released_user_is_not_ready(alice, beacon) -> None:
    a = user_only()
    await a.push("s", messages=MSG, auth=alice)
    tool = a.make_context_retrieval_tool("s", auth=alice)
    await a.release(alice)
    result = await invoke(tool)
    assert result["status"] == "not_ready"
    await a.close()


# ── run_hooks ─────────────────────────────────────────────────────────────


@needs_sdk
async def test_run_hooks_post_on_the_users_connection(alice, bob, beacon) -> None:
    a = user_only()
    hooks = a.run_hooks("s", user_input="hi", auth=alice)
    assert hooks._owner_id is None  # token not exchanged yet: resolved by the hooks
    await hooks.on_agent_start(MagicMock(), MagicMock())
    assert hooks._owner_id == ALICE
    await hooks.flush()
    # Bob on Alice's session: his owner resolves on the first hook, and the
    # turn is refused (dropped; the run continues).
    bob_hooks = a.run_hooks("s", user_input="hi", auth=bob)
    await bob_hooks.on_agent_start(MagicMock(), MagicMock())
    assert bob_hooks._dead
    await bob_hooks.flush()
    # Now Bob is known: refused before the run starts.
    with pytest.raises(ValueError, match="belongs to another owner"):
        a.run_hooks("s", user_input="hi", auth=bob)
    # His own session posts on his own connection, as himself.
    own = a.run_hooks("s-bob", user_input="hi", auth=bob)
    await own.on_agent_start(MagicMock(), MagicMock())
    await own.flush()
    with pytest.raises(ValueError, match="doesn't match the signed-in user"):
        a.run_hooks("s", user_input="hi", owner_id=ALICE, auth=bob)
    await a.close()
    by_token = entries_by_token(beacon)
    [body] = by_token[f"tok-{ALICE}"]
    assert body["conversationOwnerId"] == ALICE
    [bob_body] = by_token[f"tok-{BOB}"]
    assert bob_body["conversationOwnerId"] == BOB
    [bob_body] = entries_by_token(beacon)[f"tok-{BOB}"]
    assert bob_body["conversationOwnerId"] == BOB
    assert "svc-tok" not in tokens(beacon)


@needs_sdk
async def test_release_flushes_that_users_unflushed_turn(alice, beacon) -> None:
    a = user_only()
    hooks = a.run_hooks("s", user_input="hi", auth=alice)
    assert hooks in a._unflushed_hooks
    await a.release(alice)
    assert hooks not in a._unflushed_hooks
    assert len(entries_by_token(beacon)[f"tok-{ALICE}"]) == 1
    await a.close()


# ── lifecycle ─────────────────────────────────────────────────────────────


async def test_release_closes_one_user_and_detaches(alice, bob, beacon) -> None:
    a = user_only()
    await a.push("sa", messages=MSG, auth=alice)
    await a.push("sb", messages=MSG, auth=bob)
    assert len(alice._attached) == 2 and len(bob._attached) == 2
    await a.release(alice)
    await a.release(alice)  # repeat is a no-op
    await a.release(user_auth("never-seen"))  # unknown is a no-op
    assert alice._attached == [] and len(bob._attached) == 2
    assert not any(k[1] == ALICE for k in a._managers)
    assert any(k[1] == BOB for k in a._managers)
    assert not a._users._http.is_closed  # shared, still serving Bob
    await a.push("sb", messages=MSG, auth=bob)
    with pytest.raises(RuntimeError, match="was released"):
        await a.push("sa", messages=MSG, auth=alice)  # release is final
    assert alice._attached == []
    again = user_auth(ALICE)  # the user signs in again
    await a.push("sa", messages=MSG, auth=again)
    assert len(again._attached) == 2
    await a.close()


async def test_close_closes_all_and_later_calls_raise(alice, bob, svc, beacon) -> None:
    a = user_only()
    await a.push("sa", messages=MSG, auth=alice)
    await a.push("sb", messages=MSG, auth=bob)
    await a.push("sc", messages=MSG, auth=svc)
    http = a._users._http
    await a.close()
    await a.close()  # idempotent
    assert http.is_closed
    assert alice._attached == [] and bob._attached == []
    assert a._managers == {}
    with pytest.raises(RuntimeError, match="closed"):
        await a.push("sa", messages=MSG, auth=alice)
    with pytest.raises(RuntimeError, match="closed"):
        await a.push("sc", messages=MSG, auth=svc)
    with pytest.raises(RuntimeError, match="closed"):
        a.instructions_provider("base", "sa", auth=alice)


async def test_users_share_one_cookie_free_http_client(alice, bob, beacon) -> None:
    a = user_only()
    await a.push("sa", messages=MSG, auth=alice)
    await a.push("sb", messages=MSG, auth=bob)
    http = a._users._http
    clients = [c for _, conn in a._users.live() for c in (conn.ingest, conn.retrieval)]
    assert len(clients) == 4
    assert all(c._client._http is http for c in clients)
    http.cookies.set("sid", "leak", domain="tse.example.com")
    assert len(http.cookies.jar) == 0
    await a.close()


# ── sync mode ─────────────────────────────────────────────────────────────


@pytest.fixture
def sync_clients():
    """Sync clients speak ``requests`` (respx can't see it): fake them, one per connection."""
    built: list[MagicMock] = []

    def fake(**kw):
        client = MagicMock(name=f"client-{kw['api_key']}")
        client.api_key = kw["api_key"]
        client.list_conversations.return_value = []
        built.append(client)
        return client

    with patch("agentic_context._connections.IngestionClient", side_effect=fake), \
         patch("agentic_context._connections.RetrievalClient", side_effect=fake):
        yield built


def posted_by(built: list[MagicMock]) -> dict[str, list[str]]:
    """api_key -> conversationOwnerId of each add_entries call on that key's clients."""
    out: dict[str, list[str]] = {}
    for client in built:
        for call in client.add_entries.call_args_list:
            out.setdefault(client.api_key, []).append(call.kwargs["owner_id"])
    return out


async def test_sync_mode_user_connections(alice, bob, svc, sync_clients) -> None:
    a = user_only(use_async=False)
    await a.push("sa", messages=MSG, auth=alice)
    await a.push("sb", messages=MSG, auth=bob)
    await a.push("sc", messages=MSG, auth=svc)
    assert a._users._http is None  # sync connections own their HTTP sessions
    [conn_a] = [c for _, c in a._users.live() if c.ingest in alice._attached]
    await a.release(alice)
    assert alice._attached == [] and len(bob._attached) == 2
    conn_a.ingest.close.assert_called_once()
    conn_a.retrieval.close.assert_called_once()
    with pytest.raises(RuntimeError, match="was released"):
        await a.push("sa", messages=MSG, auth=alice)  # release is final
    await a.push("sa", messages=MSG, auth=user_auth(ALICE))  # signed in again
    assert await a.list_sessions(auth=bob) == []
    await a.close()
    assert alice._attached == [] and bob._attached == []
    assert all(c.close.called for c in sync_clients)
    with pytest.raises(RuntimeError, match="closed"):
        await a.push("sb", messages=MSG, auth=bob)
    posted = posted_by(sync_clients)
    assert posted == {"svc-tok": [SVC], f"tok-{ALICE}": [ALICE, ALICE], f"tok-{BOB}": [BOB]}


# ── no blocking token exchange on the event loop ──────────────────────────


def _count_sync_exchanges(auth: UserContextAuth) -> list[int]:
    calls = [0]
    real = auth.get_token

    def counted() -> tuple[str, str]:
        calls[0] += 1
        return real()

    auth.get_token = counted  # type: ignore[method-assign]
    return calls


@needs_sdk
async def test_run_hooks_and_provider_never_exchange_synchronously(beacon) -> None:
    a = user_only()
    alice = user_auth(ALICE)
    sync_calls = _count_sync_exchanges(alice)
    hooks = a.run_hooks("s", user_input="hi", auth=alice)
    provider = a.instructions_provider("base", "s", auth=alice)
    await hooks.on_agent_start(MagicMock(), MagicMock())
    await provider(None, None)
    await hooks.flush()
    # Known user id now: both validate without any exchange.
    a.run_hooks("s", auth=alice)
    a.instructions_provider("base", "s", auth=alice)
    await a.close()
    assert sync_calls == [0]
    [body] = entries_by_token(beacon)[f"tok-{ALICE}"]
    assert body["conversationOwnerId"] == ALICE


@needs_sdk
async def test_run_hooks_owner_mismatch_is_refused_at_construction(beacon) -> None:
    a = user_only()
    alice = user_auth(ALICE)
    await alice.aget_token()  # exchanged: the user id is known up front
    with pytest.raises(ValueError, match="doesn't match the signed-in user"):
        a.run_hooks("s", user_input="hi", owner_id=BOB, auth=alice)
    with pytest.raises(ValueError, match="doesn't match the signed-in user"):
        a.instructions_provider("base", "s", owner_id=BOB, auth=alice)
    assert a._unflushed_hooks == set()
    a.instructions_provider("base", "s", owner_id=ALICE, auth=alice)
    await a.close()
    assert not beacon.calls


# ── release is final ──────────────────────────────────────────────────────


@needs_sdk
async def test_hooks_provider_and_tools_do_not_reopen_after_release(beacon) -> None:
    a = user_only()
    alice = user_auth(ALICE)
    await a.push("s", messages=MSG, auth=alice)
    recall = a.make_context_retrieval_tool("s", auth=alice)
    _, pack = a.default_tools("s", valid_pack_ids=["p"], auth=alice)
    provider = a.instructions_provider("base", "s", auth=alice)
    await a.release(alice)
    # Built before the release: they stop quietly (not_ready / bare base).
    assert (await invoke(recall))["status"] == "not_ready"
    assert (await invoke(pack, context_pack_id="p", params=""))["status"] == "not_ready"
    assert await provider(None, None) == "base"
    # Built after the release: refused up front.
    with pytest.raises(RuntimeError, match="was released"):
        a.run_hooks("s", user_input="hi", auth=alice)
    with pytest.raises(RuntimeError, match="was released"):
        a.instructions_provider("base", "s", auth=alice)
    with pytest.raises(RuntimeError, match="was released"):
        a.make_context_retrieval_tool("s", auth=alice)
    with pytest.raises(RuntimeError, match="was released"):
        a.make_get_context_pack_tool(["p"], session_id="s", auth=alice)
    with pytest.raises(RuntimeError, match="was released"):
        a.default_tools("s", valid_pack_ids=["p"], auth=alice)
    assert a._users.live() == []  # nothing reopened
    await a.close()
    assert len(entries_by_token(beacon)[f"tok-{ALICE}"]) == 1


# ── review fixes: binding, turns, best-effort hooks ──────────────────────


async def test_released_auth_is_refused_without_a_token_exchange(beacon) -> None:
    a = user_only()
    alice = user_auth(ALICE)
    await a.release(alice)  # released before it ever exchanged
    with pytest.raises(RuntimeError, match="was released"):
        await a.push("s", messages=MSG, auth=alice)
    with pytest.raises(RuntimeError, match="was released"):
        await a.get_context("s", auth=alice)
    with pytest.raises(RuntimeError, match="was released"):
        await a.list_sessions(auth=alice)
    assert alice.exchanges == 0
    await a.close()


async def test_owner_ids_are_not_normalised(beacon) -> None:
    a = user_only()
    await a.push("s", messages=MSG, auth=cust(ALICE[:15]))
    # The 18-char id is a different owner, so the 15-char owner's session is refused.
    with pytest.raises(ValueError, match="belongs to another owner"):
        await a.push("s", messages=MSG, auth=cust(ALICE))
    await a.push("s2", messages=MSG, auth=cust(ALICE))
    assert [k[:2] for k in a._managers] == [("s", ALICE[:15]), ("s2", ALICE)]
    await a.close()


async def test_end_session_flushes_closes_and_forgets_the_session(beacon) -> None:
    a = user_only()
    ca, cb = cust(ALICE), cust(BOB)
    await a.push("s", messages=MSG, auth=ca)
    await a.push("s", messages=MSG, auth=cust(ALICE))  # same owner, new auth
    await a.push("other", messages=MSG, auth=ca)
    managers = [m for k, m in a._managers.items() if k[0] == "s"]
    await a.end_session("s")
    assert all(m._closed for m in managers)
    assert [k[0] for k in a._managers] == ["other"]
    assert "s" not in a._fast_context_seeded
    assert all(k[0] != "s" for k in a._seeded_contexts)
    await a.end_session("never-seen")  # no-op
    assert ca.exchanges == 1  # end_session leaves the auth's connection open
    # The session's owner is forgotten too: another owner may now start it.
    await a.push("s", messages=MSG, auth=cb)
    assert ca.exchanges == 1
    await a.close()


@needs_sdk
async def test_hook_failure_never_aborts_the_run_and_later_hooks_no_op(beacon) -> None:
    a = user_only()
    alice = user_auth(ALICE)

    async def broken():
        raise httpx.ConnectError("token endpoint down")

    alice.aget_token = broken  # type: ignore[method-assign]
    nxt = MagicMock()
    nxt.on_agent_start = MagicMock(return_value=asyncio.sleep(0))
    nxt.on_llm_end = MagicMock(return_value=asyncio.sleep(0))
    hooks = a.run_hooks("s", user_input="hi", auth=alice, next_hooks=nxt)
    await hooks.on_agent_start(MagicMock(), MagicMock())  # must not raise
    assert hooks._dead and a._unflushed_hooks == set()
    await hooks.on_llm_end(MagicMock(), MagicMock(), MagicMock(output=[{"id": "m1", "type": "message"}]))
    assert hooks._pending == []  # nothing buffered after the failure
    nxt.on_agent_start.assert_called_once()  # the customer's hooks still ran
    nxt.on_llm_end.assert_called_once()
    await hooks.flush()
    await a.close()
    assert entries_by_token(beacon) == {}


@needs_sdk
async def test_failed_flush_still_forgets_the_hooks(svc, beacon) -> None:
    a = user_only()
    hooks = a.run_hooks("s", user_input="hi", auth=svc)
    assert hooks in a._unflushed_hooks

    async def boom(*args, **kwargs):
        raise RuntimeError("beacon down")

    with patch.object(a, "ingest", boom):
        await hooks.flush()  # logged, never raised
    assert a._unflushed_hooks == set() and hooks._pending == []
    await a.close()


@needs_sdk
async def test_records_buffered_during_a_flush_stay_tracked(svc, beacon) -> None:
    a = user_only()
    hooks = a.run_hooks("s", user_input="hi", auth=svc)
    real = a.ingest

    async def slow_ingest(*args, **kwargs):
        hooks._buffer([{"role": "user", "content": "more"}])  # a hook fires mid-flush
        await real(*args, **kwargs)

    with patch.object(a, "ingest", slow_ingest):
        await hooks.flush()
    assert hooks in a._unflushed_hooks and len(hooks._pending) == 1
    await a.close()  # posts the rest
    assert len(entries_by_token(beacon)["svc-tok"]) == 2


# ── Eviction cleanup ─────────────────────────────────────────────────────


async def test_auto_mode_seeds_fast_context_for_a_signed_in_user(alice, beacon) -> None:
    """push() in auto mode seeds the session's context on the user's connection."""
    a = user_only(context_mode="auto")
    await a.push("s", messages=MSG, auth=alice)
    assert "s" in a._fast_context_seeded
    ctx = [c for c in beacon.calls if "/context" in c.request.url.path]
    assert ctx and {token_of(c.request) for c in ctx} == {f"tok-{ALICE}"}
    await a.close()


async def test_read_without_session_id_uses_only_the_callers_own_last_session(alice, beacon) -> None:
    """Customer B never reads customer A's session, nor a user's session."""
    a = user_only()
    cust_a, cust_b = cust("cust-a"), cust("cust-b")
    await a.push("s-a", messages=MSG, auth=cust_a)
    await a.push("s-alice", messages=MSG, auth=alice)
    assert await a.get_context(auth=cust_b) is None
    assert await a.get_session(auth=cust_b) is None
    before = len(beacon.calls)
    await a.get_context(auth=cust_a)
    await a.get_context(auth=alice)
    sids = [json.loads(c.request.content)["conversation_id"] for c in beacon.calls[before:]]
    assert sids == ["s-a", "s-alice"], sids
    await a.end_session("s-a")
    assert await a.get_context(auth=cust_a) is None
    await a.close()


async def test_a_read_alone_keeps_no_manager(alice, beacon) -> None:
    a = user_only()
    await a.get_context("s1", auth=cust("cust-a"))
    await a.get_session("s1", auth=alice)
    assert a._managers == {} and a._last_sessions == {}
    await a.close()


async def test_release_during_the_seed_posts_nothing_and_leaks_no_manager(
    alice, beacon, monkeypatch,
) -> None:
    """A release that lands while push() awaits the seed stops the push."""
    a = user_only(context_mode="auto")

    async def seed_then_release(*_args) -> None:
        await a.release(alice)

    monkeypatch.setattr(a, "_maybe_seed_fast_context", seed_then_release)
    with pytest.raises(RuntimeError, match="released or the adapter closed"):
        await a.push("s", messages=MSG, auth=alice)
    assert a._managers == {}
    assert not any("/entries" in c.request.url.path for c in beacon.calls)
    await a.close()


# ── One session, one owner ───────────────────────────────────────────────


@needs_sdk
async def test_another_owners_session_is_refused_everywhere(alice, bob, beacon) -> None:
    """Writes and reads raise; tools answer not_ready; nothing goes out for Bob."""
    a = user_only()
    await a.push("sa", messages=MSG, auth=alice)
    await bob.aget_token()  # Bob is known up front
    for call in (
        a.push("sa", messages=MSG, auth=bob),
        a.ingest("sa", a.snapshot("sa", messages=MSG, owner_id=BOB), auth=bob),
        a.start_session("sa", auth=bob),
        a.get_context("sa", auth=bob),
        a.get_session("sa", auth=bob),
        a.get_context_pack_instruction("sa", auth=bob),
    ):
        with pytest.raises(ValueError, match="belongs to another owner"):
            await call
    with pytest.raises(ValueError, match="belongs to another owner"):
        a.run_hooks("sa", user_input="hi", auth=bob)
    recall, pack = a.default_tools("sa", valid_pack_ids=["p"], auth=bob)
    assert (await invoke(recall))["status"] == "not_ready"
    assert (await invoke(pack, context_pack_id="p", params=""))["status"] == "not_ready"
    # Same owner, a fresh sign-in: still Alice's session.
    again = user_auth(ALICE)
    await a.push("sa", messages=MSG, auth=again)
    await a.close()
    assert f"tok-{BOB}" not in tokens(beacon)


# ── release vs a still-running run ───────────────────────────────────────


@needs_sdk
async def test_records_after_release_are_dropped_with_a_warning(svc, beacon, caplog) -> None:
    """A run still going when its auth is released posts nothing more and
    logs a warning — never an error-level 'ingest failed'."""
    a = user_only()
    hooks = a.run_hooks("s", user_input="hi", auth=svc)
    await a.release(svc)  # posts the user message
    caplog.clear()
    await hooks.on_llm_end(
        MagicMock(), MagicMock(),
        MagicMock(output=[{"id": "m1", "type": "message", "role": "assistant",
                           "content": [{"type": "output_text", "text": "late"}]}]),
    )
    await hooks.on_agent_end(MagicMock(), MagicMock(), "late")
    await hooks.flush()
    await a.close()
    assert len(entries_by_token(beacon)["svc-tok"]) == 1
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    assert any("stopped ingesting" in r.getMessage() for r in caplog.records
               if r.levelname == "WARNING")


@needs_sdk
async def test_records_buffered_during_releases_flush_are_dropped(svc, beacon, caplog) -> None:
    a = user_only()
    hooks = a.run_hooks("s", user_input="hi", auth=svc)
    real = a.ingest

    async def slow_ingest(*args, **kwargs):
        hooks._buffer([{"role": "user", "content": "more"}])  # a hook fires mid-flush
        await real(*args, **kwargs)

    with patch.object(a, "ingest", slow_ingest):
        await a.release(svc)
    assert hooks not in a._unflushed_hooks and hooks._pending == []
    await a.close()  # nothing left to post
    assert len(entries_by_token(beacon)["svc-tok"]) == 1
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


# ── Real token exchange, two users ────────────────────────────────────────


@needs_sdk
async def test_real_exchange_each_user_reaches_beacon_with_their_own_token(monkeypatch) -> None:
    """Two ContextAuths through the real two-leg exchange (only JWT signing
    and HTTP are faked): every Beacon request carries the token minted for
    the xid whose conversation it is, and names that owner only."""
    monkeypatch.setattr("agentic_context.auth._sign_jwt", lambda claims, key: "signed.jwt")
    xa, xb = "xid-alice", "xid-bob"
    tse = "tse.c360a.salesforce.com"

    def a360(request):
        form = dict(httpx.QueryParams(request.content.decode()))
        assert form["aid"] == "agent-1"
        return httpx.Response(200, json={
            "access_token": f"cdp-{form['xid']}", "instance_url": f"https://{tse}",
            "expires_in": 3600,
        })

    with respx.mock(assert_all_called=False) as router:
        leg1 = router.post("https://login.salesforce.com/services/oauth2/token").mock(
            return_value=httpx.Response(200, json={
                "access_token": "core-tok", "instance_url": "https://org.my.salesforce.com",
            }))
        leg2 = router.post("https://org.my.salesforce.com/services/a360/token").mock(
            side_effect=a360)
        router.route(host=tse).mock(return_value=httpx.Response(200, json={}))

        # login_url must be a bare *.salesforce.com host (core allowlist).
        creds = dict(CREDS, login_url="login.salesforce.com")
        alice = ContextAuth(**creds, aid="agent-1", xid=xa)
        bob = ContextAuth(**creds, aid="agent-1", xid=xb)
        adapter = user_only()
        for sid, auth in (("sa", alice), ("sb", bob)):
            await adapter.start_session(sid, auth=auth)
            await adapter.push(sid, messages=[{"role": "user", "content": f"hi {sid}"}],
                               auth=auth)
            hooks = adapter.run_hooks(sid, user_input="again", auth=auth)
            await hooks.flush()
            await adapter.get_context(sid, auth=auth)
            await invoke(adapter.make_context_retrieval_tool(auth=auth))  # owner's own last
        with pytest.raises(ValueError, match="another owner"):
            await adapter.get_context("sa", auth=bob)
        await adapter.close()

        assert leg1.call_count == 1 and leg2.call_count == 2
        seen = {xa: 0, xb: 0}
        for call in (c for c in router.calls if c.request.url.host == tse):
            token = call.request.headers["authorization"]
            body = json.loads(call.request.content or b"{}")
            parts = call.request.url.path.split("/")
            sid = (body.get("conversation_id") or body.get("conversationId")
                   or next((p for p in ("sa", "sb") if p in parts), None))
            assert sid in ("sa", "sb"), call.request.url
            owner = xa if sid == "sa" else xb
            assert token == f"Bearer cdp-{owner}", (call.request.url, token)
            other = xb if owner == xa else xa
            assert other not in call.request.content.decode()
            for key in ("conversationOwnerId", "ownerId", "owner_id"):
                if key in body:
                    assert body[key] == owner
            seen[owner] += 1
        assert seen[xa] >= 5 and seen[xb] >= 5

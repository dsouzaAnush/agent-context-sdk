# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Context Builder api-key quickstart — the whole SDK wiring in one file.

This is the drop-in an app hosted on the **Context Builder / Secret Manager**
platform needs. The premise of that platform is *"the customer only gives you an
API key"* — the Connected App private key, consumer key, subject and login URL
are vended by the Secret Manager off that one key. This file shows the minimum
wiring that turns a bare ADK ``LlmAgent`` into a memory-backed agent given the
key and the registered agent id.

Pipeline the key travels through::

    Context Builder ──register agent──▶ issues 1 API key per agent
    (genai-app-...contextbuilder)         │
                                          ▼
    Secret Manager ◀── GET /api/secret ── ApiKeyAuth  (x-api-key: <key>)
    (context-builder-secrets-...)         returns bundle: privateKey /
                                          consumerKey / subject / loginUrl
                                          │  ApiKeyAuth builds an inner
                                          ▼  ContextAuth, runs JWT → CDP exchange
    Demo App ── "Enter User ID" ──▶ xid = the owner (one ApiKeyAuth per user)
    (context-builder-demo-...)      imports THIS wiring for memory

Three facts drive the shape of the code below:

  * **The adapter holds no credentials.** One ``GoogleAdkAdapter`` per agent,
    built once at startup, serves every end user.

  * **One auth per end user.** The demo front-end has an "Enter User ID" field —
    that value is the ``xid`` (the owner). Each user gets one
    ``ApiKeyAuth(api_key, aid=<agent id>, xid=<user id>)``, reused for all of
    that user's conversations. Auths built from the same key share the
    secret-server fetch and the JWT login; the CDP exchange is per user.

  * **Bind before each turn.** ADK calls the adapter's callbacks and tools with
    only the session in hand, so the app binds the session to its user's auth
    with ``await adapter.bind_auth(session_id, auth)`` right before
    ``runner.run_async(...)``. One session serves one owner.

A multi-agent app (the demo's handoff story) holds one key — and one adapter —
per agent; call ``build_adapter`` / ``build_agent`` once per agent.

Run (live, against the real Secret Manager + Beacon)::

    export BEACON_API_KEY=...                        # the per-agent key
    export AGENTIC_CONTEXT_SECRET_SERVER_URL=https://<secret-manager-host>
    export BEACON_AGENT_ID=...                        # registered agent id (aid)
    export BEACON_OWNER_ID=demo-user                  # optional; a demo end user
    export GOOGLE_API_KEY=...                         # for the Gemini model
    cd adapters/adk && python examples/context_builder_apikey_quickstart.py

Run (dry): with ``BEACON_API_KEY`` / ``AGENTIC_CONTEXT_SECRET_SERVER_URL`` /
``BEACON_AGENT_ID`` unset the script prints what it *would* build and exits 0 —
an import-and-wiring smoke test that needs no network and no secrets.
"""
from __future__ import annotations

import asyncio
import os
import sys

from agentic_context import ApiKeyAuth
from agentic_context_adk import GoogleAdkAdapter


# ---------------------------------------------------------------------------
# The entire wiring: one adapter per agent, one auth per end user.
# ---------------------------------------------------------------------------


def build_adapter(agent_id: str, *, context_mode: str = "auto") -> GoogleAdkAdapter:
    """Construct the memory adapter for one registered agent.

    The customer's app calls this once per agent at startup. No credentials —
    each turn runs on the auth bound to its session (see :class:`UserAuths`).
    No network I/O.

    Args:
        agent_id: the registered agent id. Must match the ``aid`` of the auths
            used with this adapter.
        context_mode: context behaviour — ``"auto"`` (default; fast context
            injected once at conversation open, then the agent drives deep
            recall via the tool) or ``"manual"`` (no auto-injection; you own
            retrieval). Leave ``"auto"`` for the demo.
    """
    return GoogleAdkAdapter(agent_id=agent_id, context_mode=context_mode)


class UserAuths:
    """One ``ApiKeyAuth`` per end user, built on first use and reused.

    The adapter keys connections by the auth object, so building a new auth per
    request would run a new token exchange each time. Release a user's auth
    when they are done (sign-out); release is final for that object, and a user
    who comes back gets a new one.
    """

    def __init__(self, api_key: str, *, agent_id: str, secret_server_url: str | None = None) -> None:
        self._api_key = api_key
        self._agent_id = agent_id
        # Optional — if omitted, ApiKeyAuth reads AGENTIC_CONTEXT_SECRET_SERVER_URL.
        # There is no baked-in default; one of the two MUST be set or the first
        # token fetch raises ValueError (fail-closed by design).
        self._secret_server_url = secret_server_url
        self._auths: dict[str, ApiKeyAuth] = {}

    def get(self, user_id: str) -> ApiKeyAuth:
        auth = self._auths.get(user_id)
        if auth is None:
            # Lazy: no fetch happens here. The first bind_auth / turn runs the
            # /api/secret download and the JWT → CDP exchange.
            auth = self._auths[user_id] = ApiKeyAuth(
                self._api_key,
                aid=self._agent_id,
                xid=user_id,
                secret_server_url=self._secret_server_url,
            )
        return auth

    async def release(self, adapter: GoogleAdkAdapter, user_id: str) -> None:
        auth = self._auths.pop(user_id, None)
        if auth is not None:
            await adapter.release(auth)


def build_agent(adapter: GoogleAdkAdapter, *, name: str, instruction: str):
    """Wrap an ADK ``LlmAgent`` with the adapter's tools + callbacks.

    This is the only place the customer's own agent definition meets the SDK:
    spread ``default_tools()`` into ``tools`` and unpack ``callback_kwargs()``.
    Everything memory-related (context injection, ingestion, the deep-recall
    tool) rides those two calls — the agent's own logic never mentions memory.
    One agent serves every user: the user comes from the session's bound auth.
    """
    from google.adk.agents import LlmAgent  # imported here so dry-run needs no ADK

    return LlmAgent(
        name=name,
        model="gemini-3-flash-preview",
        instruction=instruction,
        tools=[*adapter.default_tools()],
        **adapter.callback_kwargs(),
    )


async def run_turn(
    adapter: GoogleAdkAdapter, runner, *, auth: ApiKeyAuth, user_id: str, session_id: str, text: str,
) -> None:
    """One user turn: bind the session to the user's auth, then run ADK."""
    from google.genai import types  # imported here so dry-run needs no ADK

    await adapter.bind_auth(session_id, auth)
    message = types.Content(role="user", parts=[types.Part(text=text)])
    async for _event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=message,
    ):
        pass


# ---------------------------------------------------------------------------
# Demo entrypoint — live if creds are present, dry otherwise.
# ---------------------------------------------------------------------------


async def _main() -> int:
    api_key = os.environ.get("BEACON_API_KEY", "")
    secret_url = os.environ.get("AGENTIC_CONTEXT_SECRET_SERVER_URL", "")
    agent_id = os.environ.get("BEACON_AGENT_ID", "")
    user_id = os.environ.get("BEACON_OWNER_ID", "demo-user")

    if not api_key or not secret_url or not agent_id:
        print(
            "DRY RUN — set BEACON_API_KEY + AGENTIC_CONTEXT_SECRET_SERVER_URL + "
            "BEACON_AGENT_ID to run live.\n"
            "This example would:\n"
            "  1. GoogleAdkAdapter(agent_id=<agent id>) — once per agent, no credentials\n"
            "  2. LlmAgent(tools=[*adapter.default_tools()], **adapter.callback_kwargs())\n"
            "  3. per end user: ApiKeyAuth(key, aid=<agent id>, xid=<user id>), reused\n"
            "  4. per turn: await adapter.bind_auth(session_id, auth), then runner.run_async(...)\n"
            "     (first use: GET {secret_url}/api/secret → bundle → JWT→CDP exchange)\n"
            "  5. on sign-out: await adapter.release(auth); at shutdown: await adapter.close()\n"
            "Import + wiring OK."
        )
        return 0

    adapter = build_adapter(agent_id)
    agent = build_agent(
        adapter,
        name="shopping_assistant",
        instruction="You are a helpful shopping assistant.",
    )
    auths = UserAuths(api_key, agent_id=agent_id, secret_server_url=secret_url)
    try:
        # Binding runs the key → bundle → token exchange for this user, so a
        # bad key or secret-server URL fails here rather than mid-turn.
        await adapter.bind_auth("demo-session", auths.get(user_id))
        print(f"Live: adapter for agent_id={adapter.agent_id!r}; "
              f"agent={agent.name!r} wired with memory tools + callbacks; "
              f"session 'demo-session' bound to user {user_id!r}.")
        print("Per turn: await run_turn(adapter, runner, auth=auths.get(user_id), "
              "user_id=..., session_id=..., text=...).")
        await adapter.end_session("demo-session")
        await auths.release(adapter, user_id)
    finally:
        await adapter.close()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))

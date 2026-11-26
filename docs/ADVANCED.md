# Agentic Context SDK — Advanced Guide

**Version:** 0.4.0  
**Last Updated:** 2026-11-11  
**Audience:** Developers who have completed [QUICKSTART.md](QUICKSTART.md) and need the deep reference

> New here? Start with [QUICKSTART.md](QUICKSTART.md) (one screen to first
> success) and [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md) (prerequisites +
> per-framework pointers). This document is the exhaustive reference: full
> constructor tables, token-exchange internals, HTTP observability, sync mode,
> the cross-process snapshot deep-dive, per-framework method references,
> go-live checklists, and troubleshooting.

**Install:** `pip install agent-context-sdk`. All five adapters ship in the one
distribution; the framework SDKs (`claude-agent-sdk`, `google-adk`,
`langgraph`/`langchain-core`, `agent-framework-foundry`, `openai-agents`) are
not bundled — install the one your agent runs on directly if it isn't already
present.

**Reading the code samples.** As in [QUICKSTART.md](QUICKSTART.md), imports
from your agent framework are tagged `# your existing <framework> code` — you
already have those. Lines tagged `# Agentic Context SDK` are what you add.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Prerequisites](#2-prerequisites)
3. [Claude Agent SDK Adapter](#3-claude-agent-sdk-adapter)
4. [LangGraph Adapter](#4-langgraph-adapter)
5. [Google ADK Adapter](#5-google-adk-adapter)
6. [AgentContextClient](#6-agentcontextclient)
7. [Troubleshooting](#7-troubleshooting)

---

## 1. Introduction

The **Agentic Context SDK** gives your AI agent cross-session memory powered by Salesforce Data Cloud. After integration, your agent can:

- **Remember** returning users across conversations
- **Recall** prior context (order numbers, preferences, past issues) without the user repeating themselves
- **Ingest** every conversation turn (messages, tool calls, reasoning) automatically

### Supported Frameworks

All five adapters ship inside the single `agent-context-sdk` distribution, so
`pip install agent-context-sdk` installs every one. The framework SDKs are not
bundled — install the one your agent runs on directly if it isn't already
present. Every adapter is re-exported from the top-level package
(`from agentic_context import ClaudeAdapter`), resolved lazily so importing one
adapter only loads that framework's SDK:

| Framework | Adapter (`from agentic_context import …`) | Per-package import (also works) | Framework SDK (bring your own) | Covered in |
|-----------|-------------------------------------------|---------------------------------|--------------------------------|------------|
| Claude Agent SDK | `ClaudeAdapter` | `agentic_context_claude` | `pip install claude-agent-sdk` | [§3](#3-claude-agent-sdk-adapter) |
| LangGraph | `LangGraphAdapter` | `agentic_context_langgraph` | `pip install langgraph langchain-core` | [§4](#4-langgraph-adapter) |
| Google ADK | `GoogleAdkAdapter` | `agentic_context_adk` | `pip install google-adk` | [§5](#5-google-adk-adapter) |
| OpenAI Agents SDK | `OpenAIAdapter` | `agentic_context_openai` | `pip install openai-agents` | [QUICKSTART](QUICKSTART.md#openai-agents-sdk), [`adapters/openai/README.md`](../adapters/openai/README.md) |
| Microsoft Foundry | `FoundryAdapter` | `agentic_context_foundry` | `pip install agent-framework-foundry` | [QUICKSTART](QUICKSTART.md#microsoft-foundry), [`adapters/foundry/README.md`](../adapters/foundry/README.md) |
| AgentContextClient (Design.md §8) | `AgentContextClient` | `agentic_context` | none | [§6](#6-agentcontextclient) |

Pick the adapter for your framework and follow the corresponding section below,
or use [AgentContextClient](#6-agentcontextclient) when you are not on an adapter.
Helpers beyond the adapter class (e.g. `make_context_node`, `resolve_policy`,
the LangGraph hook event types) still import from the per-package module.

---

## 2. Prerequisites

### What you need

| Value | Where to get it |
|-------|----------------|
| **Consumer key** | The OAuth consumer key (client id) of your External Client App (ECA) / Connected App — Salesforce Setup → App Manager, or ask your Salesforce admin |
| **Login URL** | Your org's login host, no scheme — the My Domain host (e.g. `acme.my.salesforce.com`), or `login.salesforce.com` / `test.salesforce.com` |
| **Agent ID** | An agent config registered in Beacon by your Salesforce admin — must match exactly (e.g. `Agent_Data_Cloud`) |
| **Dataspace** | Your Beacon dataspace name — default is `"default"` unless your org uses a custom one |
| **Python** | 3.10+ |

You do **not** need a Beacon URL or a CDP token. The auth classes below run the
token exchange, discover your Beacon `base_url` from it (the tenant's
`*.c360a.salesforce.com` host), and refresh the token before it expires (and on
a `401`). No adapter accepts a token or URL directly.

### Authentication: `UserContextAuth` (recommended)

`UserContextAuth` signs the end user in with their own Salesforce credentials
(OAuth authorization code + PKCE). Every Beacon call then runs as **that user**,
so data access and audit follow their identity and permissions, and the owner
is simply the signed-in user (`auth.user_id`, their `005…`). It is the
preferred auth for every adapter.

For a local tool, notebook or CLI — one person on their own machine — one call
opens the browser and returns a ready `auth`:

```python
from agentic_context import ClaudeAdapter, UserContextAuth  # Agentic Context SDK

auth = UserContextAuth.login(
    consumer_key="3MVG...",                  # ECA consumer key
    login_url="acme.my.salesforce.com",      # login host, no scheme
    aid="support-bot",                       # Beacon-registered agent id
)
adapter = ClaudeAdapter(agent_id="support-bot")    # one shared adapter, no user credentials
options = adapter.apply_to(options, session_id="conv-1", auth=auth)  # the user's auth, per call
# No base_url, no api_key, no refresh loop. The SDK exchanges + refreshes for you.
```

A `UserContextAuth` is always passed **per call** (on ADK: `bind_auth`), never
to an adapter's constructor — that raises `ValueError`. Reusing one `auth`
instance across adapters (Claude + ADK + LangGraph + OpenAI + Foundry) shares one
token exchange and refresh. The
ECA setup for this local flow, the refresh-token caching, and when to use it are
in [Local sign-in](#local-sign-in-usercontextauthlogin) below. A web backend that
serves many users hosts the OAuth callback itself instead — next section.

A `ReauthRequired` exception from any adapter call means the user's refresh
token is gone (expired or revoked) — send them back through sign-in.

### Acting as each signed-in user (`UserContextAuth`, backend-hosted login)

When the chat users are Salesforce users of the org and your app is a web
backend, use the backend-hosted form of `UserContextAuth`: the same
authorization-code + PKCE flow, with the OAuth callback hosted on **your
backend** (the browser is only redirected through it).

ECA settings: callback URL `https://<your-backend>/oauth/callback`, scopes
`api refresh_token cdp_ingest_api`, "Require secret for Web Server Flow" **on**,
"Require PKCE" **on**, admin-approved users pre-authorized by profile/permission
set. Use the org's My Domain host as `login_url`.

```python
from agentic_context import (
    FileLoginStateStore, FileRefreshTokenStore,   # or the InMemory* variants, or your own
    ReauthRequired, UserContextAuth,
)

ECA = dict(consumer_key=CK, login_url="acme.my.salesforce.com")
login_states = FileLoginStateStore("./.state", expiration_seconds=300)
token_store = FileRefreshTokenStore("./.tokens")       # plaintext: dev/demo only

# GET /oauth/login
req = UserContextAuth.authorization_request(
    **ECA, redirect_uri="https://chat.example.com/oauth/callback",
)
login_states.save(req)                    # holds state + code_verifier + redirect_uri
# → 302 to req.url

# GET /oauth/callback?code=...&state=...
tx = login_states.consume(query["state"])   # one-time; None if unknown/expired/reused → 400
login = await UserContextAuth.aredeem_code(
    **ECA, consumer_secret=CS, code=query["code"], state=query["state"],
    expected_state=tx.state, code_verifier=tx.code_verifier, redirect_uri=tx.redirect_uri,
)
token_store.save(login.org_id, login.user_id, login.refresh_token)
# Issue your own session cookie mapping to (login.org_id, login.user_id).

# Per request: one UserContextAuth per user, cached by (org_id, user_id) and
# passed per call as auth= to your one shared adapter (adapter.release(auth)
# on sign-out). The store is the source of truth for the refresh token.
auth = UserContextAuth.from_store(
    token_store, org_id=org_id, user_id=user_id,
    **ECA, consumer_secret=CS, aid="support-bot",
)
try:
    token, base_url = await auth.aget_token()
except ReauthRequired:                    # the dead token was already deleted from the store
    ...                                   # → HTTP 401 {"error": "reauth_required", "login_url": "/oauth/login?..."}
```

### Storage

Two small interfaces (`agentic_context.stores`), each with an in-memory and a file
implementation. Everything is synchronous, also from async code.

| Interface | Methods | Built-in |
|---|---|---|
| `LoginStateStore` | `save(request)`, `consume(state) -> request \| None` | `InMemoryLoginStateStore`, `FileLoginStateStore` |
| `RefreshTokenStore` | `load(org, user)`, `save(org, user, token)`, `delete(org, user, *, if_token=None)` | `InMemoryRefreshTokenStore`, `FileRefreshTokenStore` |

- `consume()` is one-time use: it returns the login at most once, and only before
  it expires (default 5 min). That is the replay / CSRF guard for the callback, so
  a custom store must claim the row atomically (e.g. DynamoDB `DeleteItem` with
  `ReturnValues=ALL_OLD`, or Redis `GETDEL`).
- The built-in stores are for tests, demos and a single process. The file stores
  write **plaintext** secrets (mode 0600). A production backend with several
  replicas should implement these few methods over its own database and encrypt
  refresh tokens at rest (e.g. KMS).
- `from_store` is a thin wrapper over `load_refresh_token=` / `on_refresh_token=`;
  use those two arguments directly if you don't want a store object.

- `ReauthRequired` means the grant is gone: the refresh token expired or was
  revoked, the user was deactivated, or the code was already used. It is never
  retried. Send the browser back through `/oauth/login`. Other OAuth errors,
  such as `invalid_client` (wrong consumer key or secret), still raise
  `httpx.HTTPStatusError`.
- `load_refresh_token` (what `from_store` uses) is called before every refresh. If Salesforce answers
  `invalid_grant`, it is called once more and the grant is retried when the
  stored value changed. This covers another replica rotating the same user's
  token. `on_refresh_token` runs before the CDP exchange and must persist the
  new token before it returns.
- The owner is the signed-in user. Take `owner_id` from your session
  (`auth.user_id`, their `005…`), never from LLM tool arguments. No `xid` is
  sent. The token is the employee's own, and `xid` is only for the
  integration-user model of `ContextAuth`.
- For local / desktop tools that have no web server of their own, see
  [Local sign-in](#local-sign-in-usercontextauthlogin) below.

#### Local sign-in (`UserContextAuth.login()`)

**Why it exists.** In the backend flow *you* host the callback: you pick the
`redirect_uri`, serve `/oauth/callback`, and the SDK never opens a socket.
A command-line tool, notebook or desktop script has no such server, yet
Salesforce still has to redirect the browser somewhere with the authorization
code. `login()` covers that case: it starts a short-lived listener on
`127.0.0.1`, opens the browser, captures the one redirect, and shuts the
listener down. This is the same loopback pattern the AWS CLI and `gcloud` use.
It is why `login()` has a `port` argument and the backend methods do not.

**When to use which.**

| | Backend-hosted (`authorization_request` / `redeem_code`) | Local sign-in (`login()`) |
|---|---|---|
| Who runs the callback | Your web app, at a `redirect_uri` you choose | The SDK, on `http://localhost:<port>/callback` |
| Fits | A site or chat app serving many users | One person on their own machine |
| ECA client | Confidential or public, your choice | Public: consumer key only, "Require secret" off |
| Needs a browser on the same machine | No | Yes |
| Port | None | `port=` (default `53682`) |

`login()` is not for servers: it blocks waiting for a browser on the host it
runs on, and it signs in exactly one user.

**Setup.**

```python
auth = UserContextAuth.login(
    consumer_key="3MVG9...",
    login_url="mydomain.my.salesforce.com",   # bare host, no scheme
    aid="my_agent",
    on_refresh_token=save_somewhere,          # optional, see below
)
```

- Register `http://localhost:53682/callback` as a callback URL on the ECA. The
  redirect URI must match a registered callback exactly, so `port=` has to
  match too. The SDK does not fall back to another port when the default is
  busy; it raises an `OSError` naming the port.
- The ECA must grant every scope you request (default
  `api refresh_token cdp_ingest_api`).
- The refresh token only lives in the process unless you persist it.
  `on_refresh_token` receives the first token and every rotated one.

### Alternative: integration user (`ContextAuth`, JWT bearer)

Use `ContextAuth` when your end users are not users of the org — a public web
or chat app, or a backend job. A Connected App's RSA private key signs a JWT for
one **integration user**; each end user is then identified by `xid`. No browser.

```python
from agentic_context import ClaudeAdapter, ContextAuth  # Agentic Context SDK

def auth_for(end_user_id: str) -> ContextAuth:
    return ContextAuth(
        private_key=PEM,                         # PEM RSA private key
        consumer_key="3MVG...",                  # Connected App consumer key
        subject="integration-user@example.com",  # Salesforce username for JWT bearer
        login_url="login.salesforce.com",        # bare *.salesforce.com host, no scheme
        aid="support-bot",                       # registered agent id
        xid=end_user_id,                         # the end user; becomes the owner
    )

adapter = ClaudeAdapter(agent_id="support-bot")  # no credentials on the adapter
options = adapter.apply_to(options, session_id="conv-1", auth=auth_for("cust-42"))
```

- `aid` and `xid` are both required. The owner of every conversation written
  with this auth is `xid`; an `owner_id=` passed alongside is ignored.
- Build one `ContextAuth` per end user (cache it by `xid`) and pass it per
  call. The JWT → core-token login (leg 1) is shared by every `ContextAuth`
  with the same four credentials, refresh included, so a thousand users cost
  one login. The a360 exchange that binds `aid` / `xid` (leg 2) is per user.
- If leg 2 rejects a cached leg-1 token (400/401/403), the SDK logs in again,
  at most once per credential set every 30 s.
- `await adapter.release(auth)` when the user is done; see
  [Lifecycle](#lifecycle-release-end_session-close).
- Signing the JWT uses `cryptography`, a core dependency; no extra install.

> **Need a Connected App for this flow?** Go to Salesforce Setup → App Manager → New Connected App. Enable OAuth, add the `cdp_ingest_api cdp_profile_api cdp_query_api` scopes, and use certificate-based authentication with an RSA key pair you generate. Your Salesforce admin can also provision this for you.

`ApiKeyAuth(api_key, aid=, xid=)` is the same model with the four credentials
fetched from a secret server; the fetch is shared by every `ApiKeyAuth` with
the same key.

### Per-call auth: the rules

Adapters hold **no credentials**. The constructor takes only `agent_id` and
non-secret options; `owner_id`, `auth`, `private_key`, `consumer_key`,
`subject`, `login_url`, `api_key`, `base_url`, `secrets_api_key` and the like
were removed and now raise `TypeError`. Every Beacon call takes `auth=`:

| Auth | Owner | `owner_id=` passed on the call |
|---|---|---|
| `UserContextAuth` (`aid` required) | `auth.user_id` | must match, else `ValueError` |
| `ContextAuth(..., aid=, xid=)` | `xid` | ignored |
| `ApiKeyAuth(api_key, aid=, xid=)` | `xid` | ignored |

- A call with no `auth=` raises `ValueError("... auth= is required")`. The one
  exception is `get_context_pack_instruction()`, which falls back to the
  bundled instruction text.
- **One session, one owner.** Using a `session_id` with a different owner than
  the one that opened it raises `ValueError`. The same owner signing in again
  with a new auth object is fine. `end_session(session_id)` frees the id.
- Connections are keyed per auth object. All of them share one cookie-free
  HTTP pool; each request is tagged with its owner.
- The context-pack catalog is per agent, shared by every user of the adapter.

### Lifecycle: `release`, `end_session`, `close`

The app owns the lifecycle; the SDK never evicts on its own.

| Call | When | Effect |
|---|---|---|
| `end_session(session_id)` | a conversation ends | drops that session's state; does not close the auth |
| `release(auth)` | the user signs out / is done | closes that auth's connection. Final: later use of that auth object (or hooks/tools built with it) raises "was released" |
| `close()` | app shutdown | drains pending deliveries and closes every connection; local cleanup only, no Beacon call |

On an async adapter (`use_async=True`) use the `await` forms; `close_sync()`
there raises.

### Environment variables used by the examples

The adapters read no credential env vars. The examples in this guide read:

```bash
export BEACON_DATASPACE="default"
export BEACON_AGENT_ID="your-registered-agent-id"
```

LangGraph additionally honours `CDP_DATASPACE` as the dataspace default.

---

## 3. Claude Agent SDK Adapter

> **TL;DR** — Create **one** `ClaudeAdapter` for the whole app, then call `adapter.apply_to(options, session_id, auth=auth)` once per conversation, where `auth` is that user's `UserContextAuth` (or a `ContextAuth` with their `xid`) on the `ClaudeAgentOptions` you already build. That single call wires up memory recall, the memory tools, and ingestion. Everything else in this section is optional detail.

### 3.1 Quick Start

This is the complete, recommended integration. If you only read one code block, read this one.

```python
from claude_agent_sdk import ClaudeAgentOptions, query  # your existing Claude Agent SDK code
from agentic_context import ClaudeAdapter, UserContextAuth  # Agentic Context SDK

# 1. Sign the user in once — the SDK runs the token exchange, discovers your
#    base_url, and refreshes the token automatically. See §2.
auth = UserContextAuth.login(
    consumer_key="3MVG...",                       # ECA consumer key
    login_url="acme.my.salesforce.com",           # login host (no scheme)
    aid="support-bot",
)

# 2. ONE adapter for the whole app (not one per user or conversation).
adapter = ClaudeAdapter(agent_id="support-bot")   # must be registered in Beacon

# 3. Per conversation: apply_to() adds memory to the options you already build.
#    The user's auth goes on the call; the owner is auth.user_id.
options = ClaudeAgentOptions(                     # your existing Claude Agent SDK code
    model="claude-sonnet-4-20250514",
    system_prompt="You are a helpful support agent.",
)
options = adapter.apply_to(options, session_id="conv-123", auth=auth)

# 4. Run the agent. Memory recall + ingestion happen automatically.
async for message in query(prompt="What's the status of my order?", options=options):  # your existing Claude Agent SDK code
    if hasattr(message, "result") and message.result:
        print(message.result)

# 5. On shutdown (once for the whole app).
await adapter.close()
```

That's the full integration. No `start_session()`, no manual `get_context()`, no hand-written Stop hook. `apply_to()` returns a new `ClaudeAgentOptions` (yours is not mutated) with:

- **A memory MCP server** (`mcp__context__…`) carrying the `recall_customer_context` and `get_context_pack` tools, both added to `allowed_tools`.
- **The adapter's hooks** from [`hooks()`](#37-hooks--the-primary-integration-point), merged alongside any you already have:
  - **`UserPromptSubmit`** → calls `get_context()` and injects prior memory as `additionalContext` before the model runs.
  - **`Stop`** → calls `push()` to ingest the turn's transcript into Beacon (fire-and-forget in async mode).
  - **`PreCompact`** → marks the conversation so the next turn re-attaches the context-pack instruction and catalog that compaction summarised away.

Your `system_prompt` is left alone. Prefer to wire the pieces yourself? Pass `hooks=adapter.hooks(session_id, auth=auth)` and `mcp_servers={"context": adapter.mcp_server(session_id, auth=auth)}` to `ClaudeAgentOptions` directly — see [§3.7](#37-hooks--the-primary-integration-point).

**Lifecycle is lazy** — the Beacon conversation + session are created automatically on the first `Stop` hook. You do not need to create anything up front.

### 3.2 Minimal Requirements

| You need | Notes |
|----------|-------|
| `pip install agent-context-sdk` | Python 3.10+. |
| `claude-agent-sdk` | NOT bundled by `agent-context-sdk` — you're expected to already have it (you run Claude); if not, `pip install claude-agent-sdk`. It is lazy-imported only by the methods that build Claude Agent SDK objects (`hooks()`, `mcp_server()`, `apply_to()`); every other method works without it. |
| A registered `agent_id` in Beacon | Required for `get_context()` to return data. See [§2 Prerequisites](#2-prerequisites). |
| A per-user `auth` | `UserContextAuth` (signed-in user, recommended) or `ContextAuth(..., aid=, xid=)` (integration user). Passed **per call**, never to the constructor. The SDK handles exchange + refresh. See [§2](#per-call-auth-the-rules). |

The **only two things you must do per conversation** are: pick a `session_id` (your conversation/thread ID) and pass it with the user's `auth=` to `apply_to()` (or `hooks()`). The owner comes from the auth.

### 3.3 One Adapter, Many Sessions (the core mental model)

A single `ClaudeAdapter` serves **every user and every conversation**. Create it once; pass each user's auth per call:

```python
# App startup — create once. No credentials, no owner.
adapter = ClaudeAdapter(agent_id="support-bot")

# Conversation A (Alice) and B (Bob), concurrent, same adapter
hooks_a = adapter.hooks("conv-A", auth=alice_auth)
hooks_b = adapter.hooks("conv-B", auth=bob_auth)

# A conversation ends
await adapter.end_session("conv-A")

# Bob signs out — closes his connection; bob_auth is unusable afterwards
await adapter.release(bob_auth)

# App shutdown — close once. Drains all sessions + connections.
await adapter.close()
```

Internally the adapter keeps one connection per auth object (that user's ingest + retrieval clients, attached to the auth so a token refresh reaches them) over one shared, cookie-free HTTP pool, and one `SessionManager` per `(session_id, owner, connection)`.

#### 3.3.1 The ownership model: the owner comes from the auth

```
adapter.hooks(session_id, auth=alice_auth)   ← owner = alice_auth.user_id (or xid)
        │
        ▼
SessionManager(owner_id=<alice>)            ← frozen per session
        │
        ▼
retrieval.get_context(owner_id=<alice>)
```

| Operation | Owner |
|-----------|-------|
| `apply_to` / `hooks` / `mcp_server` / `default_tools` | from `auth=` |
| `start_session` / `push` / `ingest` / `get_context` / `get_session` | from `auth=` |
| `list_sessions(owner_id=None, *, auth=)` | from `auth=` — an owner-level query |

With `UserContextAuth` an `owner_id=` passed on the call must equal `auth.user_id` (else `ValueError`); with `ContextAuth` / `ApiKeyAuth` it is ignored and the owner is `xid`. A `session_id` is bound to the first owner that uses it: a different owner on the same id raises `ValueError` until `end_session(session_id)`. Take the user's identity from your own session, never from LLM tool arguments.

> **Migration note:** the constructor no longer takes `owner_id`, `auth`, inline credentials, `secrets_api_key` / `secrets_url`, `delivery_mode`, `conversation_id` or `session_id` (passing them raises `TypeError`), and `adapter.session_id` is gone. Replace a per-user or per-conversation adapter pool with one shared adapter plus per-call `auth=`.

### 3.4 Does this work for single-session chat apps?

**Yes — it's just the N=1 case:**

```python
auth = UserContextAuth.login(consumer_key=CONSUMER_KEY, login_url=LOGIN_URL, aid="bot")
adapter = ClaudeAdapter(agent_id="bot")

options = ClaudeAgentOptions(model="claude-sonnet-4-20250514")  # your existing Claude Agent SDK code
options = adapter.apply_to(options, session_id="my-only-conversation", auth=auth)

async for msg in query(prompt="hello", options=options):
    ...

await adapter.close()
```

Notes specific to single-session apps:

- `get_context(auth=auth)` / `get_session(auth=auth)` can omit `session_id` — they fall back to **that owner's** last-written session.
- `use_async=False` is available for purely synchronous apps (scripts, Streamlit). See [§3.12](#312-sync-mode).

> **Multi-session caveat:** when one user has several concurrent conversations, pass `session_id` explicitly to `get_context()` / `get_session()` (or just use `hooks()`, which always binds it). The fallback is per owner, so it never crosses users, but it is ambiguous across one user's parallel sessions.

### 3.5 How It Works (under the hood)

The Claude Agent SDK fires hooks around each agent turn. The adapter plugs into two of them:

| Hook | When | What the adapter does |
|------|------|-----------------------|
| `UserPromptSubmit` | Before each user message is processed | Calls `get_context()`, formats it, returns it as `additionalContext` so the model sees prior memory. |
| `Stop` | After each agent turn completes | Reads the new transcript lines, transforms them into records, and ingests them to Beacon. Uses `last_assistant_message` for the agent's reply (the transcript may not be flushed yet). |

You normally never touch these directly — `hooks()` builds them for you. The lower-level methods (`push`, `get_context`, `ingest`, …) exist for advanced/manual integrations and are documented in [§3.8](#38-method-reference).

---

### 3.6 Constructor

```python
from agentic_context import ClaudeAdapter  # Agentic Context SDK

# One adapter for every user. No credentials; each call passes the user's
# auth (apply_to / hooks / push(..., auth=auth)).
adapter = ClaudeAdapter(agent_id="support-bot", dataspace="default", use_async=True)
```

The constructor takes no credentials and no owner. Passing a removed kwarg
(`owner_id`, `auth`, `private_key`, `consumer_key`, `subject`, `login_url`,
`secrets_api_key`, `secrets_url`, …) raises `TypeError`.

| Parameter | Type | Required | Default | Description |
|-----------|------|:--------:|---------|-------------|
| `agent_id` | `str` | ✅ | — | Must match a registered agent config in Beacon |
| `dataspace` | `str \| None` | — | `CDP_DATASPACE` or `"default"` | Beacon dataspace name |
| `owner_type` | `str \| None` | — | `"individual"` | Owner type sent on conversation create |
| `use_async` | `bool` | — | `True` | `True` for FastAPI/async agents (recommended). `False` for sync scripts. |
| `http_observer` | `Callable[[dict], Any] \| None` | — | `None` | Optional. Fired for every Beacon HTTP call (request + response) so you can surface live traffic in a UI/console or tracer. Async-mode only. See [§3.11](#311-http-observability). |
| `context_mode` | `str` | — | `"auto"` | `"auto"` or `"manual"`; runtime-switchable via `set_context_mode()` |
| `agent_participant_variable` | `dict \| None` | — | Claude label | Full override for Beacon's `AiAgentParticipant` block |

**Mode is locked at construction.** With `use_async=True` (default), the per-conversation methods (`push`, `get_context`, `get_session`, `list_sessions`, `start_session`, `close`) are coroutines — use `await`. With `use_async=False` they are plain calls. `hooks()` is always synchronous to *call*; `hooks()` returns async or sync hook callbacks to match the adapter's mode.

> **No network at construction.** The adapter opens a user's connection on
> that user's first call (the token exchange runs then, ~1–2 s once per auth;
> later calls reuse the token and refresh in the background).

> **What changed:** there is no `delivery_mode` and no `conversation_id`/`session_id` constructor argument anymore. Delivery is always per-turn (the `Stop` hook fires every turn). The session identity is supplied per call, not at construction.

---

### 3.7 `hooks()` — the primary integration point

Returns a ready-made hooks dict for `ClaudeAgentOptions(hooks=...)`, wiring both memory retrieval and ingestion in one call.

**Signature:**

```python
def hooks(
    session_id: str,
    owner_id: str | None = None,
    *,
    context_formatter: Callable[[dict], str] | None = None,
    existing_hooks: dict[str, list[HookMatcher]] | None = None,
    inject_context_pack_instruction: bool = True,
    system_prompt: Any = None,
    auth: UserContextAuth | ContextAuth | ApiKeyAuth,   # required
) -> dict[str, list[HookMatcher]]
```

| Parameter | Type | Required | Default | Description |
|-----------|------|:--------:|---------|-------------|
| `session_id` | `str` | ✅ | — | The Beacon session ID for this conversation. Bound into both hook closures. |
| `auth` | per-call auth | ✅ | — | The user's auth. The owner is resolved from it each time a callback fires; a released auth makes the callbacks skip. |
| `owner_id` | `str \| None` | — | `None` | Ignored for `ContextAuth` / `ApiKeyAuth`; must equal `auth.user_id` for `UserContextAuth`. |
| `context_formatter` | `Callable[[dict], str] \| None` | — | `_default_context_formatter` | Custom formatter: turns the Beacon context payload into the string injected as `additionalContext`. |
| `existing_hooks` | `dict[str, list[HookMatcher]] \| None` | — | `None` | Your own hooks dict. The memory matchers are **appended alongside** yours (both run; nothing overwritten); your dict is not mutated. Matchers this adapter added earlier are replaced, not duplicated. See [Composing with your own hooks](#composing-with-your-own-hooks). |
| `inject_context_pack_instruction` | `bool` | — | `True` | Attach the context-pack instruction ahead of the catalog (only when the catalog lists at least one pack). `False` leaves it out. |
| `system_prompt` | `str \| dict \| None` | — | `None` | Your `ClaudeAgentOptions.system_prompt`. If it already contains the instruction (server or bundled text, in a `str`, a preset's `append`, or a custom `prompt`), the hook doesn't attach it again. `apply_to()` passes it for you. |

**Returns:** a dict suitable for `ClaudeAgentOptions(hooks=...)`. Without `existing_hooks`, it has exactly three keys — `"UserPromptSubmit"`, `"Stop"`, and `"PreCompact"` — each a list with one `HookMatcher(matcher=".*", hooks=[callback])`. With `existing_hooks`, it's your dict plus the memory matchers merged in.

**Behavior notes:**

- Calling `hooks()` makes no Beacon call and creates no manager: the `SessionManager` is created on the first callback, and the conversation on the first `Stop` (lazy lifecycle). It does check up front that `auth=` is present and not released, and — when the owner is already known — that the session isn't bound to another owner (`ValueError`).
- Both hooks are **best-effort and never raise** — a Beacon outage or expired token logs a warning and the agent turn proceeds normally. Memory is an enhancement, never a blocker.
- The hook callbacks are `async def` when `use_async=True`, plain `def` when `use_async=False`. Both produce the same dict shape.
- Requires `claude_agent_sdk` installed; otherwise raises a clear `ImportError`.

**`UserPromptSubmit` return shape:**

```python
{
    "hookSpecificOutput": {
        "hookEventName": "UserPromptSubmit",
        "additionalContext": "[Memory from prior conversations]\n- [Profile] Prefers vegetarian\n- ...",
    }
}
```

If there's nothing new to attach (no memory to seed, and the instruction and catalog are already in this Claude conversation), it returns `{}`.

**Custom context formatter:**

```python
def my_formatter(payload: dict) -> str:
    entries = payload.get("userContext", [])
    if not entries:
        return ""
    lines = ["<memory>"]
    for e in entries:
        lines.append(f"  <fact source='{e.get('sourceType', 'unknown')}'>{e.get('entry', '')}</fact>")
    lines.append("</memory>")
    return "\n".join(lines)

hooks = adapter.hooks("conv-123", auth=auth, context_formatter=my_formatter)
```

Return an empty string from your formatter to suppress injection.

#### Composing with your own hooks

If your agent already passes hooks to `ClaudeAgentOptions` (your own `PreToolUse` guardrails, a custom `Stop`, logging on `UserPromptSubmit`, …), hand them to `hooks()` as `existing_hooks` and the memory hooks are merged in for you — **no manual merge, nothing clobbered**:

```python
my_hooks = {
    "PreToolUse": [HookMatcher(matcher="Bash", hooks=[block_dangerous_cmds])],
    "Stop":       [HookMatcher(matcher=".*", hooks=[my_logging_stop])],
}

options = ClaudeAgentOptions(
    model="claude-sonnet-4-20250514",
    hooks=adapter.hooks("conv-123", auth=auth, existing_hooks=my_hooks),
)
```

Resulting hooks dict:

| Event | Matchers (in run order) |
|-------|--------------------------|
| `PreToolUse` | `[block_dangerous_cmds]` (yours, untouched) |
| `Stop` | `[my_logging_stop, <memory push>]` (yours first, ours appended) |
| `UserPromptSubmit` | `[<memory get_context>]` (ours) |

The Claude Agent SDK runs **every** matcher in an event's list, so for shared events (`Stop`, `UserPromptSubmit`) both your hook and ours fire. Your `existing_hooks` dict is copied, not mutated.

> **Why this matters:** without `existing_hooks` you'd have to merge by hand, and the obvious `{**my_hooks, **adapter.hooks(...)}` would *silently overwrite* your `Stop` with ours (or vice versa). Passing `existing_hooks` avoids that footgun.

---

### 3.8 Method Reference

> Most apps only need `hooks()` (or `apply_to()`) and `close()`. The methods below are for manual integrations (custom hook wiring, non-SDK event sources, or building your own UI lifecycle).

All per-conversation methods are coroutines in async mode (`await`), plain calls in sync mode. Every one takes `auth=` (required; `ValueError` without it) and an optional `owner_id=` with the rules in [§3.3.1](#331-the-ownership-model-the-owner-comes-from-the-auth).

#### `start_session` *(optional)*

Eagerly creates the conversation + session + participants in Beacon **before** the first message. Only needed if you want the lifecycle objects to exist up front (e.g. a UI that displays the session ID immediately). With `hooks()`, lifecycle is lazy and this is **not required**.

```python
# Async
async def start_session(session_id: str, *, owner_id: str | None = None, title: str = "", auth) -> dict[str, str]
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `session_id` | `str` | The conversation/session ID |
| `auth` | per-call auth | Required; supplies the owner |
| `title` | `str` | Optional human-readable title |

**Returns:** `{"sessionId": ..., "ownerId": ..., "agentId": ...}`. A 409 (already exists) is treated as success — returning users just work.

```python
await adapter.start_session("conv-123", title="Support Chat", auth=auth)
```

#### `push`

Ingests one turn's transcript into Beacon. Called automatically by the `Stop` hook from `hooks()` — call it directly only if you wire your own Stop hook.

```python
# Async
async def push(session_id: str, input_data: dict, *, owner_id: str | None = None, auth) -> None
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `session_id` | `str` | The Beacon session to push to |
| `input_data` | `dict` | The Claude Agent SDK `Stop` hook input dict |

`input_data` keys used: `transcript_path`, `session_id` (the SDK's internal ID), `last_assistant_message`. If `transcript_path` or `session_id` is missing, `push()` is a no-op. Lifecycle is lazy — the first `push()` for a session creates it.

```python
async def on_stop(input_data, tool_use_id, context):
    await adapter.push("conv-123", input_data, auth=auth)
    return {}
```

#### `ingest`

Ingests a list of `Record` objects directly — for custom event sources that aren't Claude transcripts. Most integrations use `push()` instead.

```python
# Async
async def ingest(session_id: str, records: list[Record], *, owner_id: str | None = None, auth) -> None
```

Empty list is a no-op.

```python
from datetime import datetime, timezone
from agentic_context import Record

await adapter.ingest("conv-123", [
    Record(
        event_id="msg-001",
        session_id="conv-123",
        agent_id="support-bot",
        event_type="user_message",
        participant_id=auth.user_id,        # the owner; Beacon marks role="owner"
        content="What's my order status?",
        category="Message",
        timestamp=datetime.now(timezone.utc),
    ),
], auth=auth)
```

#### `get_context`

Retrieves cross-session context from Beacon. Used automatically by the `UserPromptSubmit` hook; call directly only for manual injection.

```python
# Async
async def get_context(session_id: str | None = None, *, owner_id: str | None = None, auth) -> dict | None
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `session_id` | `str \| None` | The session to fetch context for. If `None`, falls back to the auth owner's most recently written session (never another owner's); `None` is returned when there is none. **Pass explicitly** when one user has parallel sessions. |
| `auth` | per-call auth | Required; picks the owner and connection. |
| `owner_id` | `str \| None` | Optional; must match a `UserContextAuth`'s user, ignored for `ContextAuth` / `ApiKeyAuth`. |

**Returns:** a context `dict`, or `None` if the Beacon read fails or no session resolves. Raises **before** any Beacon call for a missing `auth=`, a mismatched `owner_id`, a session owned by someone else (`ValueError`), or a released auth / closed adapter (`RuntimeError`). Requires the `agent_id` to be registered in Beacon.

```python
context = await adapter.get_context("conv-123", auth=auth)
if context:
    system_prompt += f"\n\nPrior context:\n{context}"
```

#### `get_session`

Retrieves the full session data (all entries, metadata) from Beacon. Same `session_id` / `owner_id` / `auth` semantics and errors as `get_context`. Returns `dict | None`.

```python
session = await adapter.get_session("conv-123", auth=auth)
```

#### `list_sessions`

Lists all conversations **for a given owner**. Returns `list[dict]`, or `[]` on error.

```python
# Async
async def list_sessions(owner_id: str | None = None, *, auth) -> list[dict]
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `auth` | per-call auth | Required. Lists the conversations of the owner it resolves to. |
| `owner_id` | `str \| None` | Optional; same rules as `get_context`. |

```python
for s in await adapter.list_sessions(auth=alice_auth):
    print(s.get("id"), s.get("name"))
```

#### `close`

Closes **all** session managers and every user's connection, then the shared HTTP client. Call once on app shutdown. In async mode it drains pending background deliveries before closing. Local cleanup only. Errors closing individual sessions are logged, not raised.

#### `end_session` / `release`

```python
async def end_session(session_id: str) -> None   # end_session_sync in sync mode
async def release(auth) -> None                  # release_sync in sync mode
```

`end_session` drops one session's local state and frees the `session_id` for another owner; it leaves the auth open. `release(auth)` closes that auth's connection; it is final — later calls (and hooks or tools built) with that auth object raise "was released". Build a new auth object for the user's next sign-in.

```python
# Async
async def close() -> None
```

**In FastAPI:**

```python
@app.on_event("shutdown")
async def shutdown():
    await adapter.close()
```

#### Properties

```python
adapter.agent_id      # → str
adapter.capabilities  # → Capabilities(working=True, persistent=False)
```

`adapter.session_id` was removed: there is no single session on a shared adapter.

---

### 3.9 End-to-End Example: FastAPI Agent (one shared adapter)

The production pattern: a **single** credential-free adapter created once at
startup, each request's user auth passed per call, `release()` when a user is
done, and `close()` on shutdown. This example uses the integration-user model
(`ContextAuth` with the end user's `xid`); with signed-in Salesforce users, swap
`auth_for()` for a lookup of that user's cached `UserContextAuth` (see
[§2](#acting-as-each-signed-in-user-usercontextauth-backend-hosted-login)).

```python
import os
from fastapi import FastAPI  # your existing app code
from pydantic import BaseModel  # your existing app code
from claude_agent_sdk import ClaudeAgentOptions, query  # your existing Claude Agent SDK code
from agentic_context import ClaudeAdapter, ContextAuth  # Agentic Context SDK

app = FastAPI()
AGENT_ID = "support-bot"
PEM = open(os.environ["BEACON_PRIVATE_KEY_FILE"]).read()

# One adapter for the whole process — no credentials, no owner.
adapter = ClaudeAdapter(agent_id=AGENT_ID, dataspace=os.environ.get("BEACON_DATASPACE", "default"))

# One ContextAuth per end user. They all share one leg-1 login (same
# credentials); each runs its own aid/xid exchange on first use.
_auths: dict[str, ContextAuth] = {}

def auth_for(user_id: str) -> ContextAuth:
    if user_id not in _auths:
        _auths[user_id] = ContextAuth(
            private_key=PEM,
            consumer_key=os.environ["BEACON_CONSUMER_KEY"],
            subject=os.environ["BEACON_SUBJECT"],
            login_url=os.environ.get("BEACON_LOGIN_URL", "login.salesforce.com"),
            aid=AGENT_ID,
            xid=user_id,          # owner of this user's conversations
        )
    return _auths[user_id]


class MessageRequest(BaseModel):
    text: str


@app.post("/users/{user_id}/conversations/{conversation_id}/messages")
async def send_message(user_id: str, conversation_id: str, body: MessageRequest):
    # user_id comes from YOUR authenticated session, never from the model.
    options = ClaudeAgentOptions(  # your existing Claude Agent SDK code
        model="claude-sonnet-4-20250514",
        system_prompt="You are a helpful support agent.",
    )
    options = adapter.apply_to(options, session_id=conversation_id, auth=auth_for(user_id))

    response = ""
    async for message in query(prompt=body.text, options=options):
        if hasattr(message, "result") and message.result:
            response = message.result
    return {"response": response}


@app.post("/users/{user_id}/logout")
async def logout(user_id: str):
    auth = _auths.pop(user_id, None)
    if auth:
        await adapter.release(auth)   # final for this auth object


@app.on_event("shutdown")
async def shutdown():
    await adapter.close()
```

### 3.10 Returning Users & Cross-Session Memory

Use the same `session_id` to continue a conversation; use the same owner (with a new `session_id`) to start a fresh conversation that still recalls the user across sessions. Beacon scopes cross-session context to the owner, which comes from the auth.

```python
adapter = ClaudeAdapter(agent_id="support-bot")   # owner = the auth's user on every call

# Conversation 1 — order inquiry
options1 = adapter.apply_to(options, session_id="conv-001", auth=auth)
# ... agent runs; Stop hook ingests each turn ...

# Later — SAME session_id continues the same conversation
options1_again = adapter.apply_to(options, session_id="conv-001", auth=auth)
ctx = await adapter.get_context("conv-001", auth=auth)   # includes prior turns

# Or a NEW conversation for the same user — cross-session recall by owner
options2 = adapter.apply_to(options, session_id="conv-002", auth=auth)
ctx2 = await adapter.get_context("conv-002", auth=auth)  # Beacon owner cache returns prior facts
```

A 409 from Beacon (session already exists) is treated as success, so reusing a `session_id` for a returning user just works. The user may come back with a new auth object (a fresh sign-in): same owner, so the session id is still theirs.

### 3.11 HTTP Observability

Pass `http_observer` to watch **every** Beacon HTTP call the adapter makes — both ingestion writes and retrieval reads. It's the seam for surfacing live Beacon traffic in a UI/console or wiring a request tracer. (Distinct from `IngestionCallbacks`, which are ingestion-only, per-batch, and carry records rather than HTTP metadata.)

```python
async def on_beacon_call(event: dict) -> None:   # may be sync or async
    # phase="request":  {"phase","callId","method","url","timestamp"}
    # phase="response": {"phase","callId","method","url","status","latencyMs","timestamp"}
    #                   (transport error → also "error")
    print(event["phase"], event["method"], event["url"], event.get("status"))

adapter = ClaudeAdapter(agent_id="support-bot", http_observer=on_beacon_call)
```

- **`callId`** pairs a request event with its response event.
- **`url` is path-only** — query strings (which carry tokens / owner_ids) are stripped before the event is built, so they never reach your observer/UI.
- **Best-effort** — observer exceptions are swallowed; observability never disrupts delivery.
- **Async-mode only** — wired via httpx event hooks. In sync mode the argument is ignored with a warning.
- **Labelling is yours** — the event carries `method` + `url`, not payloads. Map those to friendly labels (e.g. `…/entries` → "Add Entries", `…/context` → "Get Context").

The support demo uses this to drive a live "Beacon API Console" panel over SSE.

### 3.12 Sync Mode

For purely synchronous apps (scripts, Streamlit, CLIs), pass `use_async=False`. The per-conversation methods become plain calls and `hooks()` returns synchronous callbacks.

```python
adapter = ClaudeAdapter(agent_id="support-bot", use_async=False)

options = ClaudeAgentOptions(
    model="claude-sonnet-4-20250514",
    hooks=adapter.hooks("conv-123", auth=auth),
)

for message in query(prompt="Hello!", options=options):
    if hasattr(message, "result") and message.result:
        print(message.result)

adapter.close()   # no await
```

In sync mode, ingestion blocks until the POST completes (with retry). In async mode it's non-blocking — the transcript is parsed (<5ms) and delivery is scheduled as a background task with automatic retry, so the next turn starts immediately; `close()` drains pending deliveries.

### 3.13 Go-Live Checklist

- [ ] **One** adapter instance for the app (not one per conversation)
- [ ] `agent_id` matches a registered agent config in Beacon
- [ ] Every call passes the user's `auth=` (`UserContextAuth`, or `ContextAuth` with `aid` + `xid`); the identity comes from your session, not the model
- [ ] `session_id` passed explicitly to `get_context()` / `get_session()` when one user has parallel sessions
- [ ] `end_session(session_id)` when a conversation ends; `release(auth)` when a user is done
- [ ] `claude_agent_sdk` installed (required for `apply_to()` / `hooks()`)
- [ ] Handle `ReauthRequired` (`UserContextAuth`) by sending the user back through sign-in
- [ ] `adapter.close()` wired to your shutdown handler (one call drains all sessions)
- [ ] `use_async=False` only if running in a pure sync context (default is async)
- [ ] `get_context()` returns data (confirms the agent config exists in Beacon)

---

## 4. LangGraph Adapter

### 4.1 Installation

```bash
pip install agent-context-sdk
```

**Requirements:** Python 3.10+, plus `langgraph>=0.2` and `langchain-core>=0.3` — these are not bundled by `agent-context-sdk`; install them directly (`pip install langgraph langchain-core`) if your project doesn't already have them.

The distribution is `agent-context-sdk`. Import the adapter from the top-level package (`from agentic_context import LangGraphAdapter`); the per-package path `agentic_context_langgraph` also works and is where the helpers (`make_context_node`, `resolve_policy`, `TurnEvent`, …) live.

### 4.2 How It Works

The LangGraph adapter is a single class — `LangGraphAdapter` — with **one** construction path: pass `graph=` and `agent_id` (plus optional non-secret settings such as `dataspace`). It holds no credentials. One adapter serves every user: each `run()` / `stream()` / `ingest()` call passes that user's `auth=` (a `UserContextAuth`, or a `ContextAuth` / `ApiKeyAuth` with `aid` + `xid`) and runs on that auth's own connection. The owner comes from the auth. All connections share one HTTP pool. See 4.8.

The adapter constructs and owns the `AsyncIngestionClient`, `AsyncRetrievalClient`, and one `AsyncSessionManager` per `(session_id, owner, connection)` internally. Use it as an async context manager. Inside `stream()`, the adapter automatically calls `GET /agentic/context` (subject to the policy the resolved `context_mode` selects — see 4.11), prepends a `SystemMessage(id="agentic-memory-context")` to your inputs, drives the graph, and POSTs records per turn.

The adapter is the path that drops customer code to **~6 lines** in the minimum case:

```python
import asyncio
from agentic_context import LangGraphAdapter, UserContextAuth  # Agentic Context SDK

# my_compiled_graph = builder.compile()  — your existing LangGraph graph

async def main():
    auth = UserContextAuth.login(consumer_key=CONSUMER_KEY, login_url=LOGIN_URL, aid="support-bot")
    async with LangGraphAdapter(graph=my_compiled_graph, agent_id="support-bot") as adapter:
        await adapter.run("Hey, I'm back", session_id="ses-2", auth=auth)

asyncio.run(main())
```

That's the entire integration. The customer imports only the adapter and an auth class. They never construct `AsyncIngestionClient`, `AsyncRetrievalClient`, or `AsyncSessionManager`; they never call `get_context`, `ingest`, or `close`; they never normalize a LangChain message into a `Record`. The adapter wraps and hides all of it.

#### What you write vs. what the adapter handles

| Concern | You write | Adapter handles internally |
|---|---|---|
| Compiled `StateGraph` (your nodes, edges, model, tools) | ✅ | — |
| Connection identity: `agent_id`, `dataspace` on the constructor; the end user's `auth=` on each call | ✅ | — |
| Token exchange, `base_url` discovery, refresh | — | ✅ via `auth=` |
| Per-call `session_id` | ✅ | — |
| Construct `AsyncIngestionClient` | — | ✅ |
| Construct `AsyncRetrievalClient` | — | ✅ |
| Construct `AsyncSessionManager` (one per `session_id`) | — | ✅ |
| Decide when to GET `/agentic/context` | — | ✅ via `ContextPolicy` |
| Render Beacon payload → `SystemMessage(id="agentic-memory-context")` | — | ✅ via `context_to_system_message` |
| Inject the SystemMessage ahead of the graph | — | ✅ |
| Drive `astream_events(version="v3")` | — | ✅ |
| Normalize each LangChain v3 message → `Record` (stable `event_id`, role mapping, JSON-safe `usage`) | — | ✅ |
| POST records per turn | — | ✅ via `AsyncSessionManager.ingest()` |
| Close all per-session managers, drain in-flight POSTs (30 s budget) | — | ✅ via `__aexit__` |

#### Connection params

There are none on the constructor. The token and `base_url` come from each call's `auth=`; the adapter reads no `CDP_TOKEN` / `CDP_BASE_URL` env vars (they were removed). `dataspace` falls back to `CDP_DATASPACE`, then `"default"`. `agent_id` is always required (`ValueError` without it). Removed kwargs (`owner_id`, `auth`, `api_key`, `base_url`, `private_key`, `consumer_key`, `subject`, `login_url`, `user_participant_id`) raise `TypeError`.

#### `stream()` vs `run()`

Both drive one turn end-to-end (GET context → inject → drive graph → POST records). Pick by what you do with the records:

| Method | Returns | Use when |
|---|---|---|
| `await adapter.run(text_or_inputs, session_id=..., auth=auth)` | `list[Record]` | You don't need per-record observability — you just want the turn to complete. |
| `async for record in adapter.stream(text_or_inputs, session_id, auth=auth)` | async iterator of `Record` | You're forwarding records to a UI, server-sent events, audit tap, or want early-termination logic. |

`stream()` and `run()` accept a plain string (wrapped to `{"messages": [("human", ...)]}` automatically) or a full inputs dict. `session_id` is always required (there is no last-session fallback). The adapter spins up one `AsyncSessionManager` per `(session_id, owner, connection)` it sees, so a single adapter instance can drive any number of conversations and users; each `session_id` belongs to one owner.

The capability tier is fixed across all three paths:

```python
LangGraphAdapter.capabilities  # → Capabilities(working=True, persistent=False)
```

Working-tier turns (the messages flowing through `astream_events` or sitting in `StateSnapshot.values["messages"]`) are captured. Long-term store contents (`BaseStore`) are not — write a separate adapter against `store.search(...)` if you need that.

#### Terminology: LangGraph vs SDK

The adapter straddles two vocabularies. Keep them straight when reading the rest of this section — the LangGraph terms below are framework concepts you pass to the adapter; the SDK terms are what end up on every `Record` and on the wire to Beacon.

| LangGraph framework term | SDK / Beacon term | How the adapter maps them |
|--------------------------|-------------------|---------------------------|
| `thread_id` (the value under `config["configurable"]["thread_id"]`) | `session_id` on every emitted `Record`; `session_id` on `SessionManager` / `AsyncSessionManager` | The `session_id` you pass to `snapshot()` / `stream()` is interpolated into `{"configurable": {"thread_id": session_id}}` before driving the graph. One LangGraph thread = one Beacon session. |
| `StateGraph` / compiled graph | — | Passed via `graph=`. Adapter calls `graph.get_state(...)` (snapshot) and `graph.astream_events(..., version="v3")` (stream). |
| `StateSnapshot` (returned by `graph.get_state(cfg)`) | — | What `snapshot()` reads via `graph.get_state(cfg)` (needs a checkpointer). The adapter walks `StateSnapshot.values["messages"]`. |
| `BaseMessage` subclasses (`HumanMessage`, `AIMessage`, `ToolMessage`, `SystemMessage`) | `Record.event_type` (`user_message`, `agent_reasoning`, `tool_call`, `tool_result`, `agent_response`) | See the per-type mapping under `snapshot` in 4.4. |
| `BaseStore` (long-term store) | — | **Not** in scope. Adapter declares `Capabilities(working=True, persistent=False)`. |
| LangChain `@tool` runnables and their callbacks | `tool_call` + `tool_result` records (Trace category) | Always captured in streaming mode by the adapter's internal handler — no hook required (see 4.7). Plain Python functions called inside a node fire no callbacks and produce no tool records. |
| `astream_events(version="v3")` / `stream.messages` projection | — | Driven by `stream()`; one iteration = one fully-aggregated LLM utterance. |
| `add_messages` reducer | — | Not invoked by the adapter, but `make_context_node` (4.9) emits a `SystemMessage` with a stable `id="agentic-memory-context"` so the reducer replaces (not duplicates) the context block on each turn. |

In short: the SDK's `session_id` is the only identifier you provide. The adapter owns the `thread_id` ↔ `session_id` translation; you should never need to construct a `{"configurable": {"thread_id": ...}}` dict yourself for the adapter's own calls.

#### Retrieval — built in, or wired by you (`context_mode="manual"`)

Retrieval is handled inside `stream()` automatically. Before each turn the adapter consults the policy its `context_mode` selected (4.10–4.11), and on a fetch decision calls `GET /agentic/context`, renders the payload via `context_to_system_message`, and prepends the result as a `SystemMessage` with the stable id `"agentic-memory-context"`. The LangGraph `add_messages` reducer keeps that `SystemMessage` in state across subsequent turns, so cross-session memory survives without any explicit re-injection. A failed GET (network outage, 4xx, 5xx) is logged and swallowed — the graph still runs with no injected block, so a Beacon outage never breaks the user-facing turn.

With `context_mode="manual"` the adapter does **not** seed context or inject a prompt. To wire retrieval yourself:

| Approach | Use when |
|----------|----------|
| `make_context_node(client, agent_id=...)` from `agentic_context_langgraph` (see 4.9) | You want context injected into state automatically before each LLM turn. The factory returns an async LangGraph node you can `add_node(...)` directly onto your `StateGraph`. |
| Call `AsyncRetrievalClient.get_context(...)` (or the sync `RetrievalClient`) yourself, from `agentic_context` | You want manual control — fetch once at session start, cache it, format the prompt yourself. |

All three retrieval routes (built-in auto-fetch, `make_context_node`, manual `AsyncRetrievalClient.get_context`) hit the same Beacon endpoint (`GET /api/v1/agentic/context`) with the same `owner_id` / `agent_id` / `conversation_id` parameters. With `make_context_node` and the manual route you supply the client and owner yourself.

### 4.3 Constructor

```python
from agentic_context import LangGraphAdapter  # Agentic Context SDK

# No credentials; every call passes the user's auth=.
adapter = LangGraphAdapter(
    graph=my_compiled_graph,               # your existing LangGraph graph
    agent_id="my-agent",
    dataspace="default",
    context_mode="auto",                   # or "per-turn", "manual" (default "auto")
)
# ... await adapter.run("hi", session_id=sid, auth=user_auth)
```

| Parameter | Required | Default | Description |
|-----------|:--------:|---------|-------------|
| `agent_id` | yes | — | Must match a registered agent config in Beacon. Stamped on every emitted `Record`. |
| `graph` | yes | — | A compiled LangGraph graph (`StateGraph(...).compile()`), or a builder `(sdk_tools) -> compiled graph` that the adapter calls once with `default_tools()`. Use the builder to bind the SDK tools. Missing → `ValueError`. |
| `dataspace` | no | `CDP_DATASPACE` or `"default"` | Beacon dataspace for every connection. |
| `owner_type` | no | the auth's | Overrides each auth's advertised owner type (`individual` for `ContextAuth` / `ApiKeyAuth`, `employee` for `UserContextAuth`). |
| `context_mode` | no | `"auto"` | The one knob for context management: `"auto"` (seed fast once + tool + built-in prompt), `"per-turn"` (seed fast every turn + tool), `"manual"` (never seed + tool + no prompt — you own it). See 4.11. There is no `context_policy=` knob — for cadences the three modes don't cover, use `resolve_policy` + `make_context_node` (4.10). |
| `context_header` | no | `"Previous context about this customer"` | Header line on the auto-injected SystemMessage block. |
| `context_message_id` | no | `"agentic-memory-context"` | Stable id on the injected `SystemMessage`. The `add_messages` reducer uses this id to replace (not duplicate) the block on subsequent injections. Pass `None` to opt out and get fresh ids. |
| `context_dedupe` | no | `False` | Drop repeated `(text, type)` facts in the rendered block. |
| `context_rank_urgent` | no | `False` | Surface facts with `type` in `("open_case", "sla_breach", "churn_risk", "escalation")` ahead of others. |
| `reasoning_classifier` | no | `None` | Callable `(AIMessage) -> "reasoning" \| "reply"` deciding whether the text of an `AIMessage` that also has `tool_calls` is an `agent_reasoning` Trace or an `agent_response` Message, in `stream()` / `run()` and `snapshot()`. Default: any such text is reasoning. |
| `on_session_start` | no | `None` | Hook `(session_id: str) -> None`. Fires on **every** `stream()` call, before the graph runs. |
| `on_session_end` | no | `None` | Hook `(session_id: str \| None) -> None`. Fires from inside `close()` after the manager is closed. |
| `on_turn_start` | no | `None` | Hook `(TurnEvent) -> None`. Fires once per `stream()` call before the graph runs. |
| `on_tool_start` | no | `None` | Hook `(ToolEvent) -> None`. Fires when a LangChain tool runnable starts. Observation only — tool records are emitted whether or not it is set (see 4.7). |
| `on_tool_end` | no | `None` | Hook `(ToolEvent) -> None`. Fires when a tool ends successfully. |
| `on_error` | no | `None` | Hook `(ErrorEvent) -> None`. Fires when the stream loop or a tool callback raises (`phase` `"stream"` / `"tool"`), or on an ingest problem the adapter reports instead of raising (`phase="ingest"`): a cut-short turn's ingest failed, or records were produced after `close()` / `end_session()` already sent the turn. |
| `ingestion_callbacks` | no | `None` | `IngestionCallbacks` passed to every session manager. |
| `agent_participant_variable` | no | `AiAgentType="LangGraph"` | Full override for Beacon's `AiAgentParticipant` block. |

`user_message` records carry the turn's owner as `participant_id` (Beacon marks an entry `role="owner"` only when `participantId == ownerId`); `user_participant_id` was removed.

Every Beacon call must pass `auth=`; a call without it raises `ValueError`. Hooks are observation-only — exceptions inside a hook are caught and logged; the stream loop never aborts because of a bad hook.

**Async context manager.** Use `async with adapter:` — `__aenter__` opens nothing (each auth's connection opens on its first call); `__aexit__` is `close()`: it closes every connection, flushing unfinished turns and closing their managers. Before closing managers it ingests any unfinished `stream()` turn (one the caller abandoned without `aclose()`). A turn still running in another task is cut off at that point: records it produces afterwards are not ingested and are reported to `on_error(phase="ingest")`. Calls made before `__aenter__`, or after close, raise `RuntimeError`.

---

### 4.4 Method Reference

---

#### `snapshot`

Returns all records for a session in chronological order. Pure read — no Beacon traffic and no connection; pass the result to `await adapter.ingest(...)`.

**Signature:**

```python
def snapshot(session_id: str) -> list[Record]
```

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `session_id` | `str` | Used as the LangGraph `thread_id` (`{"configurable": {"thread_id": session_id}}`) and as the `session_id` on every emitted `Record`. |

**Returns:** `list[Record]` covering every message in the snapshot, sharing `interaction_id = f"turn-{session_id}-snapshot"`.

**Behavior:**

- Reads `graph.get_state({"configurable": {"thread_id": session_id}}).values["messages"]` — the graph needs a checkpointer.
- Branches per message type:
    - `HumanMessage` → `user_message` (Message)
    - `AIMessage` with content + `tool_calls`, `reasoning_classifier` returns `"reasoning"` (default) → `agent_reasoning` (Trace) **plus** one `tool_call` (Trace) per call
    - `AIMessage` with content + `tool_calls`, `reasoning_classifier` returns `"reply"` → `agent_response` (Message) **plus** one `tool_call` (Trace) per call
    - `AIMessage` with `tool_calls` only → one `tool_call` per entry
    - `AIMessage` with content only → `agent_response` (Message)
    - `ToolMessage` → `tool_result` (Trace)
    - Other `BaseMessage` (e.g. `SystemMessage`) → `agent_reasoning` (Trace fallback)
- `tool_call` `event_id`s are deterministic: `step-tool-call-{session_id}-{idx}-{tc_idx}-{tool_name}`. The framework `tool_call.id` (when present) is preserved in `metadata.tool_call_id` for cross-record correlation but is **not** used as the `event_id`, because LangGraph populates it lazily.
- Re-snapshotting the same session writes its entries again — `event_id`s are stable locally but not sent, so nothing is deduped.

**Usage:**

```python
from agentic_context import LangGraphAdapter  # Agentic Context SDK

async with LangGraphAdapter(graph=my_graph, agent_id="support-bot") as adapter:
    records = adapter.snapshot("ses-123")       # user records carry no participant
    await adapter.ingest(records, auth=user_auth)  # owner filled in from the auth
```

---

#### `stream`

Drives the graph and yields one or more `Record`s per turn. **Async only.**

**Signature:**

```python
async def stream(
    inputs: Any, session_id: str, *,
    owner_id: str | None = None, auth: PerCallAuth,   # required
) -> AsyncIterator[Record]
```

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `inputs` | `Any` | The input dict you would normally pass to `graph.astream_events(...)`. The adapter inspects `inputs["messages"][-1]` to extract the user message. Recognized shapes: `HumanMessage`, `("human", text)` tuples, and dicts of the form `{"role": "user"\|"human", "content": ...}` **or** `{"type": "user"\|"human", "content": ...}` (LangChain's standard alias for `role`). |
| `session_id` | `str` | Used as the `thread_id` and stamped on emitted records. |
| `auth` | `UserContextAuth \| ContextAuth \| ApiKeyAuth` | Required. The turn runs on that auth's connection. Owner = `auth.user_id` (`UserContextAuth`) or `xid` (`ContextAuth` / `ApiKeyAuth`). See 4.8. |
| `owner_id` | `str \| None` | Optional. Must match a `UserContextAuth`'s user (else `ValueError`); ignored for `ContextAuth` / `ApiKeyAuth`. |

A `session_id` already used by another owner raises `ValueError` (one session, one owner; `end_session()` frees it).

**Yields:** `Record`s in the order they are produced. The adapter ingests every yielded record itself — the whole turn in one batch when the turn ends — so callers can `async for record in adapter.stream(...): pass` without doing their own ingest. **Do not call `adapter.ingest(...)` on records yielded by `stream()`** — they are already ingested, and re-ingesting writes duplicate entries (`event_id` is not sent, so nothing is deduped).

**Behavior:**

- Generates a fresh per-turn `interaction_id = f"turn-{session_id}-{uuid}"` (unique per turn, so a session resumed after `end_session()` never reuses an earlier turn's id).
- Captures the running event loop so tool callbacks (which LangGraph may invoke on a worker thread) can schedule ingest tasks back onto it via `run_coroutine_threadsafe`.
- Yields a `user_message` Record first if `inputs` carries a recognizable user message; otherwise skips that step.
- Drives `await graph.astream_events(inputs, cfg, version="v3")` and iterates `stream.messages`. Each iteration corresponds to one fully-aggregated LLM utterance. The adapter classifies the awaited output:
    - Pending tool calls → `agent_reasoning` (Trace)
    - No pending tool calls → `agent_response` (Message), with metadata `{node, event: "utterance_complete", usage}` when available
- A single `stream()` call can yield multiple records — typically one `user_message`, any `tool_call` / `tool_result` records, and one or more reasoning/response records, in chronological order.
- Records are yielded in chronological order; a tool's records are yielded when the next model call starts streaming (or when the turn ends). The turn is ingested as **one batch — one `/entries` POST per turn** — when the turn ends. If the graph raises, the caller stops iterating early, or `close()` / `end_session()` runs while a turn is unfinished, the records captured so far are still ingested in that one batch. A process crash mid-turn loses the whole turn, user message included.
- If you `break` out of the loop, wrap the stream in `contextlib.aclosing(adapter.stream(...))` so the partial turn is ingested right away rather than at `close()`.
- If the underlying graph raises, the adapter fires `on_error(phase="stream")` and re-raises.
- Tool records (`tool_call`, `tool_result`) are captured by an internal callback handler that the adapter always registers on `cfg["callbacks"]`; no hook is required. See 4.7.
- The adapter constructs the LangGraph `RunnableConfig` itself (`{"configurable": {"thread_id": session_id}, "callbacks": [...]}`) and **does not merge** any callbacks the caller may want. If you have your own LangChain tracer or callback handler, attach it at graph compile time (`graph.with_config(config={"callbacks": [...]})`), not via the `inputs` argument to `stream()`.

**Usage:**

```python
import asyncio
from agentic_context import LangGraphAdapter  # Agentic Context SDK

async def run_turn(user_auth):
    async with LangGraphAdapter(graph=my_graph, agent_id="support-bot") as adapter:
        async for record in adapter.stream(
            {"messages": [("human", "what's my refund status?")]},
            session_id="ses-123",
            auth=user_auth,                 # the signed-in user's UserContextAuth
        ):
            pass  # already ingested
```

> **Caveat — v3 is upstream beta.** The adapter pins `langgraph>=0.2` and uses `astream_events(version="v3")`. The protocol is stable enough for production but is marked `LangChainBetaWarning` upstream. Adapter patch releases will track upstream changes.

---

#### `run`

Drains `stream()` internally and returns the collected records. Use when you don't need per-record observability — server handlers, batch drivers, anywhere you just want one turn to complete and one POST per turn to land. **Async only.**

**Signature:**

```python
async def run(
    inputs: Any, *, session_id: str,
    owner_id: str | None = None, auth: PerCallAuth,   # required
) -> list[Record]
```

**Parameters:** identical to `stream()` — `inputs` accepts the same shapes (string or dict), and `session_id` is keyword-only on `run()` to keep the call site readable. `owner_id` / `auth` (keyword-only) are forwarded to `stream()` to pick the turn's owner and connection — see `stream()` and 4.8.

**Returns:** `list[Record]` in the order they were emitted. Records are already in flight to Beacon by the time `run()` returns; the list is for inspection (e.g., audit metadata, response shaping) and **must not** be re-ingested.

**Behavior:** identical to `stream()` — same context fetch, same graph drive, same per-turn ingest. The only difference is that `run()` awaits the entire turn before returning instead of yielding records as they emit.

**Usage:**

```python
import asyncio
from agentic_context import LangGraphAdapter  # Agentic Context SDK

async def main():
    async with LangGraphAdapter(graph=my_graph, agent_id="bot") as adapter:
        await adapter.run("Hey, I'm back", session_id="ses-2", auth=user_auth)

asyncio.run(main())
```

That is the entire integration. The token and `base_url` come from `auth=`; only `dataspace` has an env fallback (`CDP_DATASPACE`).

---

#### `default_tools`

Returns the SDK-provided tools to splat into your agent's tool list. Returns `[recall_customer_context, get_context_pack]` in every self-driving `context_mode` (`auto` / `per-turn` / `manual`, including the bare `auto` default). See 4.11.

**Signature:**

```python
def default_tools() -> list[BaseTool]
```

**Usage:**

```python
# Pass a builder as graph=; the adapter calls it once with default_tools().
def build_graph(sdk_tools):
    # Called once by the adapter with default_tools(), before it drives the graph.
    tools = [*sdk_tools, *my_tools]
    return make_my_graph(model.bind_tools(tools), ToolNode(tools))  # returns compiled graph

adapter = LangGraphAdapter(graph=build_graph, agent_id="bot")
```

A pre-compiled graph has already bound its tools, so calling `adapter.default_tools()` after construction can't reach it. Use the builder form whenever you wire the SDK tools. The builder always receives `default_tools()` at graph-build time, in every `context_mode`, so you don't rewrite your graph wiring to switch modes.

---

#### `make_context_retrieval_tool`

Returns a LangChain `StructuredTool` wrapping an async `recall_customer_context(topic="")` — the on-demand, **agent-driven** counterpart to the per-turn context injection. Public regardless of `context_mode`, for callers who want the tool without the auto-wiring. See 4.11.

**Signature:**

```python
def make_context_retrieval_tool() -> StructuredTool
```

**Behavior:**

- Issues the same owner-scoped `GET /agentic/context` the per-turn path uses (~260 ms, pre-indexed profile facts). The optional `topic` is an LLM-visible hint only — it is not sent on the wire today.
- Resolves `session_id` from the per-invocation `RunnableConfig` (`configurable.thread_id`), so it is race-safe across concurrent multi-session streams — the LLM never supplies a conversation id.
- **Works only inside `stream()` / `run()`:** the turn's owner and connection ride in the run config. Invoked outside a turn (no run config from the adapter), it reads nothing.
- **Best-effort:** returns `{"userContext": []}` (never raises) when there is no turn connection, the session can't be resolved, or the GET fails. Emits exactly one INFO audit log recording `owner`/`session`/`topic`/`has_context` — never the retrieved payload.

---

#### `end_session`

Closes and forgets the per-session manager(s), policy state, and owner binding for a `session_id`. **Async.** Long-running adapters (web servers, schedulers) that drive many sessions through one instance should call this when a session ends so the pools don't grow unbounded. Local cleanup only — no `close_session` POST to Beacon.

**Signature:**

```python
async def end_session(session_id: str) -> None
```

Because the manager pool is keyed by `(session_id, owner, connection)`, `end_session(sid)` drops **every** manager for that `session_id` regardless of which connection(s) drove it, and frees the id's owner binding. The auths that served it stay open — release them with `release()`.

---

#### `ingest`

Direct ingest of a `list[Record]` you built yourself (e.g. from `snapshot()`), through the session's manager.

**Signature:**

```python
async def ingest(
    records: list[Record], *,
    owner_id: str | None = None, auth: PerCallAuth,   # required
) -> None
```

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `records` | `list[Record]` | One session's records, in chronological order. Empty list is a no-op; mixed `session_id`s raise `ValueError`. |
| `auth` | per-call auth | Required. Sends on that auth's connection; owner as in `stream()`. |
| `owner_id` | `str \| None` | Optional; same rules as `stream()`. |

**Returns:** `None`

**Behavior:**

- Non-blocking: schedules a background delivery task through the `(session_id, owner, connection)` manager and returns; `close()` / `end_session()` drain it.
- `user_message` records with no `participant_id` (all of `snapshot()`'s) are sent with the auth's owner, so Beacon marks them `role="owner"`.
- A session already bound to another owner raises `ValueError`.
- The adapter does no buffering — every non-empty call is one scheduled POST.

**Usage:**

```python
records = adapter.snapshot("ses-123")
await adapter.ingest(records, auth=user_auth)
```

---

#### `release`

Closes one auth's connection (e.g. on sign-out): flushes its unfinished turns, closes its session managers and clients, and detaches them from the `auth`. The sessions it served keep their owner (only `end_session` frees one for another owner). The shared HTTP pool stays open for everyone else. **Release is final:** a later call with the same auth object (or a tool of a turn still running on it) raises "was released" — build a new auth to serve the user again. The adapter never releases on its own. Repeat calls are no-ops.

```python
async def release(auth: PerCallAuth) -> None
```

---

#### `close`

Closes every connection and releases resources. **Must be called on shutdown** (or use `async with adapter:`) — without it, pending background deliveries are not drained.

**Signature:**

```python
async def close() -> None
```

**Behavior:**

- Closes every connection (each flushes its own unfinished turns and closes its managers), then the shared HTTP pool. Each manager drains its own queue with a 30-second budget. Local cleanup only — no `close_session` is posted. A turn still running in another task is cut off at that point: records it produces afterwards are not ingested and are reported to `on_error(phase="ingest")`.
- Always fires `on_session_end(last_session_id)` from a `finally` block — observability is delivered even when a manager close raises. The argument is `None` if `close()` runs before any `snapshot()` / `stream()` recorded a session.
- Idempotent; a no-op if `__aenter__` never succeeded. The adapter can't be reopened afterwards — later calls raise `RuntimeError`.

**Usage:**

```python
await adapter.close()
```

---

#### Properties

```python
adapter.agent_id        # → str — the agent id passed at construction
adapter.capabilities    # → Capabilities(working=True, persistent=False)
adapter.context_mode    # → Literal["auto", "per-turn", "manual"]
```

---

### 4.5 End-to-End Example: Snapshot

Snapshot is the simplest, most reliable model: let the agent run to completion, then ship the full session state in one batch.

```python
import asyncio
import os
from agentic_context import LangGraphAdapter  # Agentic Context SDK
from langgraph.graph import StateGraph  # your existing LangGraph code
from langgraph.checkpoint.memory import MemorySaver  # your existing LangGraph code

# --- Config ---
DATASPACE = os.environ.get("BEACON_DATASPACE", "default")
AGENT_ID = "support-bot"
SESSION_ID = "ses-2026-06-18-001"
# auth: the user's UserContextAuth (or ContextAuth(..., aid=AGENT_ID, xid=...)) — see §2


def build_graph() -> StateGraph:
    # ... your graph construction; ensure it has a checkpointer so
    # graph.get_state(cfg) returns the full message history.
    ...


async def main() -> None:
    graph = build_graph().compile(checkpointer=MemorySaver())

    # 1. Run the agent to completion under thread_id == SESSION_ID.
    cfg = {"configurable": {"thread_id": SESSION_ID}}
    await graph.ainvoke({"messages": [("human", "what's my refund status?")]}, cfg)

    # 2. Read the session state once and ship it in one batch.
    async with LangGraphAdapter(graph=graph, agent_id=AGENT_ID, dataspace=DATASPACE) as adapter:
        records = adapter.snapshot(SESSION_ID)
        await adapter.ingest(records, auth=auth)   # owner comes from the auth


if __name__ == "__main__":
    asyncio.run(main())
```

This makes four HTTP calls regardless of turn count: `create_conversation`, `create_session`, `add_participants`, one `add_entries`. No `close_session` is ever posted — `close()` is local cleanup only. Re-running the script writes duplicate entries — `event_id` is not sent, so nothing is deduped.

---

### 4.6 End-to-End Example: Streaming

Streaming is for live agents where you want each turn ingested as it happens. Use the async stack so the agent loop is never blocked by Beacon latency.

```python
import asyncio
import os
from agentic_context_langgraph import (
    ErrorEvent,
    LangGraphAdapter,
    ToolEvent,
    TurnEvent,
)
from langgraph.checkpoint.memory import MemorySaver  # your existing LangGraph code

# --- Config ---
DATASPACE = os.environ.get("BEACON_DATASPACE", "default")
AGENT_ID = "support-bot"
SESSION_ID = "ses-2026-06-18-002"
# auth: the user's UserContextAuth (or ContextAuth(..., aid=AGENT_ID, xid=...)) — see §2


def log_turn(event: TurnEvent) -> None:
    print(f"turn start: {event.session_id} @ {event.turn_started_at}")


def log_tool_start(event: ToolEvent) -> None:
    print(f"tool start: {event.tool_name}({event.args})")


def log_tool_end(event: ToolEvent) -> None:
    duration = (event.ended_at - event.started_at).total_seconds()
    print(f"tool end: {event.tool_name} -> {event.output!r} ({duration:.3f}s)")


def log_error(event: ErrorEvent) -> None:
    print(f"error in {event.phase} for {event.session_id}: {event.exception!r}")


async def main() -> None:
    # build_graph(): your own factory returning a StateGraph — see 4.5 for an example.
    graph = build_graph().compile(checkpointer=MemorySaver())

    async with LangGraphAdapter(
        graph=graph,
        agent_id=AGENT_ID,
        dataspace=DATASPACE,
        # Hooks are observation only; tool records are emitted either way.
        on_turn_start=log_turn,
        on_tool_start=log_tool_start,
        on_tool_end=log_tool_end,
        on_error=log_error,
    ) as adapter:
        # Each call = one turn. Multi-turn sessions call stream() repeatedly.
        async for record in adapter.stream(
            {"messages": [("human", "what's my refund status?")]},
            session_id=SESSION_ID,
            auth=auth,
        ):
            # Records are already ingested before they're yielded.
            # Use this loop to forward the assistant's text to your client UI.
            if record.event_type == "agent_response":
                print(f">> {record.content}")


if __name__ == "__main__":
    asyncio.run(main())
```

**Non-blocking guarantee.** Inside `stream()`, the one per-turn `await mgr.ingest(turn_records)` returns in well under a millisecond — `AsyncSessionManager.ingest` schedules an `asyncio.create_task` and returns. The agent loop is never stalled by Beacon latency. `close()` is the synchronization point: it ingests any unfinished turn, then calls `await mgr.close()`, which `asyncio.wait`s pending deliveries with a 30-second budget and cancels stragglers. No `close_session` is sent to Beacon on close.

---

### 4.7 Hooks

All hooks are optional keyword arguments to the constructor. Hook exceptions are caught and logged via the adapter's internal `_safe_call` — a bad hook never aborts the stream.

| Hook | Signature | Fires when | Notes |
|------|-----------|------------|-------|
| `on_session_start` | `(session_id: str) -> None` | **Every** `stream(...)` call, before the graph runs. | Streaming only. The adapter does not deduplicate per-session — gate your own callback if you need once-per-session semantics. |
| `on_session_end` | `(session_id: str \| None) -> None` | Inside `close()`, after the manager closes (in a `finally` block). | Argument is the last session id seen by the adapter, or `None` if `close()` is called before any `stream()`/`snapshot()`. |
| `on_turn_start` | `(event: TurnEvent) -> None` | Each `stream(...)` call, after `on_session_start`, before the graph runs. | `TurnEvent` carries `session_id`, `inputs`, `turn_started_at`. |
| `on_tool_start` | `(event: ToolEvent) -> None` | A LangChain tool runnable starts (callback-driven). | Observation only. `tool_call` / `tool_result` records are emitted whether or not this hook is set. |
| `on_tool_end` | `(event: ToolEvent) -> None` | The same tool ends successfully. | Same `tool_call_id` and `started_at` as the matching `on_tool_start`. |
| `on_error` | `(event: ErrorEvent) -> None` | The graph or a tool callback raises, or a reported ingest problem. | `phase="stream"` for graph-level errors; `phase="tool"` when a tool raises (not for `interrupt()`); `phase="ingest"` when a cut-short turn's ingest fails or records arrive after `close()` / `end_session()` sent the turn. |

> **Important.** Tool records depend on the tool being a real LangChain runnable (e.g., decorated with `@tool`). Plain Python functions called from inside a node do not fire LangChain tool callbacks and therefore produce no tool records.

`TurnEvent`, `ToolEvent`, and `ErrorEvent` are immutable, frozen dataclasses exported from `agentic_context_langgraph`:

```python
@dataclass(frozen=True)
class TurnEvent:
    session_id: str
    inputs: Any
    turn_started_at: datetime

@dataclass(frozen=True)
class ToolEvent:
    session_id: str
    tool_name: str
    tool_call_id: str | None
    args: dict[str, Any] | None
    output: Any | None
    started_at: datetime
    ended_at: datetime | None  # None on the start event

@dataclass(frozen=True)
class ErrorEvent:
    session_id: str
    phase: Literal["stream", "tool"]
    exception: BaseException
    occurred_at: datetime
```

---

### 4.8 Many Users (per-call `auth=`)

One adapter serves every user. Pass each user's auth per call — a `UserContextAuth`, or a `ContextAuth` / `ApiKeyAuth` with `aid` + `xid` — and the adapter opens that auth's connection on first use and reuses it after:

```python
from agentic_context import LangGraphAdapter, UserContextAuth  # Agentic Context SDK

# Built once for the app's lifetime. No constructor credentials: every call
# passes auth=.
async with LangGraphAdapter(graph=my_graph, agent_id="support-bot") as adapter:
    ...
    # Per request — `user_auth` is that user's auth, kept per user.
    records = await adapter.run(text, session_id=session_id, auth=user_auth)

    # On sign-out:
    await adapter.release(user_auth)
```

**Rules:**

- **Owner comes from the auth.** `UserContextAuth` → `auth.user_id` (an `owner_id=` passed must equal it, else `ValueError`); `ContextAuth` / `ApiKeyAuth` → `xid` (`owner_id=` ignored). A call without `auth=` raises `ValueError`.
- **One auth object per user, reused.** The connection is keyed by the `auth` instance; build a new auth per request and you open a new connection each time. `ContextAuth`s with the same four credentials share one leg-1 login anyway.
- **One session, one owner.** The first `stream()` / `run()` / `ingest()` binds a `session_id` to its owner; another owner on that id raises `ValueError`. The same owner with a new auth object is fine. `end_session(session_id)` frees the id and per-session state.
- **Release is final.** `release(auth)` closes the connection; later use of that auth object raises "was released".
- **Methods that take `auth=`:** `stream`, `run`, `ingest`, `get_context_pack_instruction`, `get_context_pack_list`. The SDK tools (`recall_customer_context`, `get_context_pack`) pick up the turn's connection from the run config, so they only work inside `stream()` / `run()`; outside a turn they return empty / `not_ready`.

**How it works.** Every user's connection sends through one shared, cookie-free `httpx.AsyncClient`; each user gets their own owner-tagged view of it, plus their own ingest and retrieval clients holding their token. The clients are `attach()`-ed to the user's `auth`, so a token refresh reaches them without re-reading it per request; `release()` detaches them. Managers are keyed `(session_id, owner, connection)`, so two users never share one. `close()` closes every connection, then the shared pool.

---

### 4.9 Retrieval Helpers

The adapter package re-exports four retrieval helpers for injecting prior-conversation memory back into the graph:

| Helper | Purpose |
|--------|---------|
| `make_context_node(client, *, agent_id, ...)` | LangGraph node factory that calls Beacon's `GET /agentic/context` and writes the result into state. |
| `format_context_block(payload, ...)` | Pure formatter: Beacon context payload → prompt-friendly string. |
| `context_to_system_message(payload, ...)` | Pure formatter: Beacon context payload → `SystemMessage` (or `None` if empty). |
| `conversation_to_messages(payload)` | Rehydrate a `GET /agentic/conversations/{id}?scope=all` payload back into `list[BaseMessage]` (`HumanMessage` / `AIMessage(tool_calls=...)` / `ToolMessage`). |

#### `make_context_node`

```python
def make_context_node(
    client: AsyncRetrievalClient,
    *,
    agent_id: str,
    owner_id_key: str = "customer_id",
    conversation_id_from_config: bool = True,
    conversation_id_key: str = "thread_id",
    into: str = "messages",
    owner_type: str = "individual",
    header: str = "Previous context about this customer",
    message_id: str | None = "agentic-memory-context",
    dedupe: bool = False,
    rank_urgent: bool = False,
    urgent_types: tuple[str, ...] = DEFAULT_URGENT_TYPES,
) -> Callable[[dict, RunnableConfig], Awaitable[dict]]
```

Returns an async LangGraph node `(state, config) -> dict`. The factory does not take ownership of `client`; you keep it open and close it yourself (typically via `async with AsyncRetrievalClient(...)`).

Default behavior (`into="messages"`) returns `{"messages": [SystemMessage(...)]}` so the standard `add_messages` reducer merges the context into the thread. The `SystemMessage` carries a stable `id="agentic-memory-context"` so re-injecting on every turn replaces the previous copy instead of accumulating duplicates. Pass `into="<state_field>"` to land the formatted block as a plain string in a custom state field instead — useful when your existing system prompt already interpolates a templated context variable.

The node is best-effort: any exception (network, parse, auth) is logged and swallowed. The node returns `{}` (no state change) so a Beacon outage never breaks the user-facing run.

**Wiring example:**

```python
from agentic_context import AsyncRetrievalClient
from agentic_context_langgraph import make_context_node
from langgraph.graph import START, StateGraph  # your existing LangGraph code

async def build_graph():
    client = AsyncRetrievalClient(
        base_url="https://beacon.example.com",
        api_key="...",
        dataspace="default",
    )

    workflow = StateGraph(MyState)
    workflow.add_node("recall_context", make_context_node(client, agent_id="support-bot"))
    workflow.add_node("llm", my_llm_node)
    workflow.add_edge(START, "recall_context")
    workflow.add_edge("recall_context", "llm")

    return workflow.compile(), client  # caller owns client lifetime
```

By default the node reads the conversation id from `config["configurable"]["thread_id"]` (where the LangGraph runtime puts it) and the owner id from `state["customer_id"]`. Override `conversation_id_key`, `owner_id_key`, or `conversation_id_from_config=False` if your state schema differs.

#### `format_context_block` and `context_to_system_message`

Pure functions over a Beacon `GET /agentic/context` payload (`{"summary": "...", "userContext": [...]}`). Use them when you fetch context yourself rather than via `make_context_node`. `context_to_system_message` returns `None` when the payload renders to an empty block, so you can write `if msg: state.append(msg)`.

Both accept the same `dedupe`, `rank_urgent`, and `urgent_types` knobs. `dedupe=True` drops repeats of `(text.lower().strip(), type)` tuples (Beacon can echo the same fact across working + persistent memory). `rank_urgent=True` surfaces facts whose `type` is in `urgent_types` (default: `open_case`, `sla_breach`, `churn_risk`, `escalation`) ahead of others, preserving original order within each group.

#### `conversation_to_messages`

Takes the response of `GET /api/v1/agentic/conversations/{id}?scope=all` and rebuilds `list[BaseMessage]`. Useful when you want to seed a fresh `StateGraph` thread with prior history rather than rely on a SystemMessage summary. `tool_call` / `tool_result` entries are paired into `AIMessage(tool_calls=...)` and `ToolMessage` instances; `agent_reasoning` entries are folded into the next `AIMessage`'s content as `[reasoning] ...` lines. Orphan `tool_result` entries (no `tool_call_id`) are dropped — `ToolMessage` requires the id.

---

### 4.10 Context Policies (the escape hatch under `context_mode`)

The adapter consults a `ContextPolicy` before each user turn to decide whether to call `GET /agentic/context`. You don't select one directly — `context_mode` (4.11) picks it for you (`auto` → `SessionFirstPolicy`, `per-turn` → `EveryTurnPolicy`, `manual` → `NoFetchPolicy`). Five built-ins ship with the adapter. For a cadence the three modes don't express — `TimeDecayPolicy`, `TopicShiftPolicy`, or a custom policy — there is **no constructor knob**: resolve one with the public `resolve_policy` helper and wire it into your own retrieval node via `make_context_node` (4.9).

| Policy | Slug | Behavior | Use when |
|--------|------|----------|----------|
| `SessionFirstPolicy` (default) | `"session_first"` | Fetch on the first call for a `session_id`, never again. The injected `SystemMessage(id="agentic-memory-context")` stays in state across subsequent turns via the `add_messages` reducer. | Default. One GET per session is enough for cross-session memory because the SystemMessage persists in state. |
| `EveryTurnPolicy` | `"every_turn"` | Fetch before every turn. The stable SystemMessage id makes the reducer replace (not duplicate) the prior block. | Highest fidelity, +1 GET per turn. Use when freshness matters more than latency. |
| `TimeDecayPolicy(ttl_seconds=60)` | `"time_decay"` | Cache the fetched payload for `ttl_seconds`; re-fetch on the first turn after expiration. | Bounded freshness with bounded cost. Tune `ttl_seconds` to your update cadence. Pass an instance for non-default TTL. |
| `TopicShiftPolicy(embedder, threshold=0.7)` | `"topic_shift"` | Embed the new user message and the cached `summary`; re-fetch when cosine similarity falls below `threshold`. Falls back to "fetch on first only" when no embedder is configured. | Customer agents whose conversations pivot — re-fetches when the topic shifts but otherwise reuses the in-state block. |

**Process-shared policy state.** Adapter instances share `last_fetched_at`, `last_payload`, `last_user_text`, and `turn_idx` through a class-level cache keyed by `(owner_id, agent_id, session_id, tenant)` — tenant is the connection's Beacon `base_url`, so two orgs that reuse an owner id and session id never share state. This is what makes `SessionFirstPolicy` honor its "one GET per session" contract under the common per-request adapter pattern (FastAPI handler constructs a fresh `LangGraphAdapter` per request) — without it, every request would see an empty state and `last_fetched_at is None` would always be true. State is automatically isolated per `owner_id`, so multi-tenant deployments don't leak across customers.

**Custom policies.** Implement the `ContextPolicy` Protocol:

```python
from agentic_context_langgraph import ContextPolicy

class MyPolicy:
    def should_fetch(
        self,
        *,
        session_id: str,
        turn_idx: int,
        last_user_text: str | None,
        last_payload: dict | None,
        last_fetched_at,         # datetime | None
    ) -> bool:
        ...
```

The adapter feeds `should_fetch` the per-session state it has tracked (`turn_idx`, `last_user_text`, `last_payload`, `last_fetched_at`) and routes the decision to whatever your implementation returns.

```python
from agentic_context_langgraph import resolve_policy, TimeDecayPolicy, make_context_node

# Slug form — defaults to no-arg constructor.
policy = resolve_policy("time_decay")

# Instance form — pass arbitrary configuration.
policy = resolve_policy(TimeDecayPolicy(ttl_seconds=120))

# Wire the resolved policy into your own retrieval node; the adapter
# constructor does not take a policy kwarg. Call policy.should_fetch(...)
# yourself inside the node body (make_context_node handles the GET + inject).
node = make_context_node(client, agent_id=...)
```

A failed fetch (network outage, 4xx, 5xx) is logged and swallowed — `stream()` continues without an injected SystemMessage that turn. The graph still runs.

**Checkpointer requirement for `session_first` and `time_decay`.** Both policies fetch once and rely on the LangGraph `add_messages` reducer to keep the injected `SystemMessage` in state for subsequent turns of the same `session_id`. That reducer only persists across `stream()` calls when your graph was compiled with a checkpointer:

```python
from langgraph.checkpoint.memory import MemorySaver  # your existing LangGraph code
graph = builder.compile(checkpointer=MemorySaver())   # or SqliteSaver / PostgresSaver
```

Without a checkpointer, every `stream()` call starts from a fresh state — the SystemMessage from turn 1 vanishes and turn 2 sees no injected context. If your deployment cannot run a checkpointer (stateless serverless, one-shot calls), use `context_mode="per-turn"` (backed by `EveryTurnPolicy`) so the adapter re-injects on every turn.

`every_turn` and `topic_shift` work equally well with or without a checkpointer — they re-inject the latest payload each time they decide to fetch.

Empirical comparison on the three bug-bash scenarios (with `MemorySaver`, 3 sessions × {1,2,3} turns each):

| Policy | Total GETs | Avg Recall | Notes |
|--------|------------|------------|-------|
| `session_first` (default) | 6 | 83% | One GET per session. Misses only within-session fact updates (same `session_id`, new fact appearing turn 2+). |
| `every_turn` | 8 | 100% | +33% GETs vs `session_first`. Always sees the freshest payload. |
| `time_decay` (`ttl=60`) | 6 | 83% | Same shape as `session_first` for short benchmarks; diverges as scenarios grow longer than the TTL. |
| `topic_shift` (with embedder) | 8 | 100% | Matches `every_turn` here because the bench scenarios pivot topics every turn. |

---

### 4.11 Memory mode (the one knob)

`context_mode=` is the whole API for context management — one value, no granular knobs. It composes the adapter's two levers: the **policy-driven per-turn injection** (4.10, the automatic fast seed) and the **agent-driven `recall_customer_context` tool** (4.4). Each mode picks a point in the (seed cadence, tool, injected prompt) space:

| `context_mode` | Adapter seeds fast context? | `recall_customer_context` tool | Injected instruction | Backing policy |
|---|---|---|---|---|
| `"auto"` **(default)** | once, on turn 1 | installed | built-in — "call it when you need memory" | `SessionFirstPolicy` |
| `"per-turn"` | **every turn** | installed | built-in — "retrieve fresh context every turn" | `EveryTurnPolicy` |
| `"manual"` | never | installed | none — **you own the prompt** | `NoFetchPolicy` |

```python
def build_graph(sdk_tools):
    # Called once by the adapter with default_tools(), before it drives the graph.
    tools = [*sdk_tools, *my_tools]
    return make_my_graph(model.bind_tools(tools), ToolNode(tools))  # returns compiled graph

async with LangGraphAdapter(
    graph=build_graph, agent_id="bot",
    context_mode="auto",              # the default — shown for clarity
) as adapter:
    await adapter.run("Hey, I'm back", session_id="ses-2", auth=auth)
```

**Design notes:**

- **`auto` (default)** seeds fast profile context once per session and hands the agent the tool + a built-in prompt so it can recall more context when it decides to. A bare `LangGraphAdapter(graph=…)` resolves to `auto`.
- **`per-turn`** seeds fast context on **every** turn (a deterministic fallback — the adapter cannot force a tool call, so even if the agent ignores the tool the turn still has fresh context).
- **`manual`** never seeds and injects no prompt — the tool is installed but you own all prompting in your graph nodes.
- **You compose the tool into your graph; the adapter never reaches in.** Your `graph=` builder receives `default_tools()` and binds it via `bind_tools`/`ToolNode`.

The tool issues the same fast owner-scoped read every call (see `make_context_retrieval_tool` in 4.4); the optional `topic` is an LLM-visible hint only and is not sent on the wire.

---

### 4.12 Delivery Modes

| Aspect | Snapshot | Streaming |
|--------|----------|-----------|
| Trigger | One `snapshot()` + one `await adapter.ingest()` after the agent finishes | Per-turn `async for` over `stream()` |
| HTTP calls per session | 4 (`create_conversation` + `create_session` + `add_participants` + 1×`add_entries`) | 3 + N (`create_conversation` + `create_session` + `add_participants` + N×`add_entries`), where N is the number of turns — one `add_entries` per turn; +1 `GET /agentic/context` per fetch decision. No `close_session` is posted. |
| Tool records | Always emitted from snapshot state | Always emitted, in the turn's batch |
| Crash recovery | Re-run the snapshot — duplicates already-written entries | Re-stream the session (or fall back to a snapshot) |
| Best for | End-of-session shipping, batch jobs, replays | Live agents needing near-real-time ingestion |

**Default to streaming for new integrations.** The customer-facing surface is smallest and the adapter handles fetch + inject + post automatically. Use snapshot when you ship a finished session in one batch.

---

### 4.13 Multi-Tenant Servers

There is no constructor owner and no per-turn `owner_id=` override any more: a multi-tenant server constructs **one adapter** and passes each tenant user's auth per turn.

```python
async with LangGraphAdapter(graph=my_graph, agent_id="bot") as adapter:
    await adapter.run("hi", session_id="ses-a", auth=auth_for("alice"))   # ContextAuth(..., xid="alice")
    await adapter.run("hi", session_id="ses-b", auth=auth_for("bob"))
```

**What the resolved owner scopes:**

- The per-turn `GET /agentic/context` `owner_id` param and the injected context block.
- The per-session **manager pool**, keyed by `(session_id, owner, connection)`, and the process-shared policy state, keyed by `(owner, agent_id, session_id, tenant)`. The owner each `stream()` resolves is carried explicitly through the ingest path, so concurrent turns never cross-route.
- The SDK tools (`recall_customer_context`, `get_context_pack`) read the turn's owner and connection from the `RunnableConfig` that `stream()` builds. Outside `stream()` there is no turn connection and they return empty / `not_ready`; they never fall back to another session or owner.

**Cleanup:** call `end_session(session_id)` when a conversation ends (drops its managers, owner binding and policy state) and `release(auth)` when a user is done.

---

### 4.14 Go-Live Checklist

- [ ] `agent_id` matches a registered agent config in Beacon
- [ ] Every `stream()` / `run()` / `ingest()` passes the user's `auth=`; the identity (`user_id` / `xid`) comes from your session, not the model — see 4.8
- [ ] The agent-driven `recall_customer_context` tool is installed in every self-driving `context_mode` — pass `graph=` a builder that binds the `sdk_tools` it receives (see 4.11)
- [ ] One `auth` object per user, reused; `end_session(session_id)` per conversation and `release(auth)` on sign-out
- [ ] Chosen `context_mode` matches your latency-vs-freshness target (default `"auto"` = 1 fast GET per session; `"per-turn"` = 1 fast GET per turn). Wired `async with adapter:` around your turn loop so connections close cleanly
- [ ] Picked the right delivery pattern: streaming is the default; snapshot for batch shipping
- [ ] Tools are real LangChain runnables (`@tool`-decorated or equivalent); plain Python functions called inside a node do not fire tool callbacks
- [ ] `close()` is wired to your shutdown handler (`await adapter.close()`, or `async with adapter:`). It awaits each manager's `close()` (30-second drain budget for pending deliveries)
- [ ] Token refresh needs nothing from you: each auth refreshes its own token (before expiry and on a 401) and pushes it to that connection's clients. For `UserContextAuth`, handle `ReauthRequired` by sending the user back through sign-in
- [ ] If a 401 / 403 surfaces, verify the dataspace + token combination; the underlying clients log a warning when `base_url` uses `http://` (no TLS) and accept it only for testing
- [ ] If you expect persistent-tier (`BaseStore`) data in Beacon, that is not in scope — the adapter declares `Capabilities(working=True, persistent=False)`. Ship store contents via a separate adapter

**Further reading:** the LangGraph section of `docs/DEVELOPER_GUIDE.md` is the integration guide and includes verification recipes for each mode.

---

## 5. Google ADK Adapter

### 5.1 Quickstart — 3 steps

**Step 1 — Install:**
```bash
pip install agent-context-sdk   # + google-adk, if your project doesn't already have it
```

**Step 2 — Construct, then bind each session's auth:**
```python
from agentic_context import GoogleAdkAdapter  # Agentic Context SDK

adapter = GoogleAdkAdapter(agent_id="Agent_Data_Cloud", dataspace="default")

# Per session, before runner.run_async(...): that user's auth.
await adapter.bind_auth(session_id, user_auth)   # UserContextAuth, or ContextAuth(..., aid=, xid=) — see §2
```

ADK calls the adapter's callbacks and tools itself with only the session in hand, so the auth is bound to the session up front instead of passed per call. The bound auth supplies the token and Beacon URL and refreshes automatically; the owner is `auth.user_id` (`UserContextAuth`) or `xid` (`ContextAuth` / `ApiKeyAuth`). The constructor takes no credentials or owner (`owner_id`, `auth`, inline credentials and `agent_api_key` raise `TypeError`). A session with no bound auth records and reads nothing.

**Step 3 — Wire into LlmAgent:**
```python
from google.adk.agents import LlmAgent  # your existing Google ADK code

agent = LlmAgent(
    name="my_agent",
    model="gemini-3-flash-preview",
    instruction="You are a helpful support agent.",
    tools=[*adapter.default_tools()],
    **adapter.callback_kwargs(),
)
```

That's it. Context is fetched from Beacon and injected into the system prompt before every turn. Every turn is ingested automatically.

---

### 5.2 How It Works

The Google ADK adapter integrates via ADK's four callback hooks (`before_model`, `after_model`, `before_tool`, `after_tool`). It automatically ingests every turn and retrieves cross-session context before each LLM call — no manual wiring needed beyond construction.

- **`wrap_before_model`** — resolves the session's bound auth and owner, fetches `get_context()` from Beacon and injects it into the system prompt, and buffers the incoming user message as a `user_message` record. ADK's `session.user_id` is never used as an owner
- **`wrap_after_model`** — awaits ingest directly inside the callback, flushing the full turn (user message + agent response + tool traces) to Beacon before the turn response returns — data is in Beacon before the next turn starts
- **`wrap_before_tool` / `wrap_after_tool`** — capture tool call inputs and results as `tool_call` / `tool_result` records

**Owner identity.** The owner is always the bound auth's: one shared adapter, `await adapter.bind_auth(session_id, auth)` before the session's turn. `set_owner()` and `make_start_session_tool()` were removed, and `apply()` has no `owner_id` parameter (an `owner_id` override is ignored; for a `UserContextAuth` session, one naming anyone else raises `ValueError`). Identity must come from an authenticated source, never from the model or `session.user_id`.

**Binding rules.** A bound session runs on its auth's connection until `end_session`. One session, one owner: binding an auth for a different owner raises `ValueError` (use a new `session_id`); binding a new auth object for the same owner (the user signed in again) re-routes the session to it. A hook-returned owner is dropped with a warning. All auths share one cookie-free HTTP pool; each keeps its own token and clients, managers are keyed `(session_id, owner, connection)`, and `close()` closes every connection.

### 5.2.1 Deterministic User Identification (ADK Limitation)

Google ADK's web UI hardcodes `user_id="user"` on every HTTP request regardless of URL parameters — the Angular frontend creates the session before any `?userId=` query param is parsed, so the real user identity never reaches the agent via standard ADK mechanisms.

To work around this, the TaskFlow integration uses a **FastAPI Referer middleware** in `main.py`: the login page redirects to `/dev-ui/?app=taskflow&userId=<email>`, which keeps the email in the browser's URL bar. Every subsequent same-origin request from the ADK UI includes a `Referer` header containing that email — the middleware extracts it and rewrites both the session path (`/users/user/sessions` → `/users/<email>/sessions`) and the `run_sse` request body (`user_id: "user"` → `user_id: "<email>"`) before the request reaches ADK. The app then uses that identity to pick the user's auth and `bind_auth(session_id, auth)` before the turn — no LLM prompt extraction involved. (The adapter itself never reads `session.user_id` as an owner.)

> **Do not rely on the LLM to extract the user's email from their messages.** The LLM can misidentify a third-party email mentioned in conversation (e.g. "forward this to bob@...") as the user's own identity. Always derive the user's identity (and so which auth you bind) from an authenticated source — a session token, cookie, or middleware-rewritten header as shown here.

### 5.3 Constructor

```python
from agentic_context import GoogleAdkAdapter  # Agentic Context SDK

# One adapter for every user — no credentials.
adapter = GoogleAdkAdapter(agent_id="Agent_Data_Cloud", dataspace="default")
# ... per session, before runner.run_async(...):
await adapter.bind_auth(session_id, auth)   # the user's UserContextAuth / ContextAuth
```

| Parameter | Type | Required | Default | Description |
|-----------|------|:--------:|---------|-------------|
| `agent_id` | `str` | ✅ | — | Must match a registered agent config in Beacon |
| `dataspace` | `str \| None` | — | `CDP_DATASPACE` or `"default"` | Beacon dataspace name |
| `owner_type` | `str \| None` | — | the auth's | Overrides each auth's advertised owner type |
| `context_mode` | `"auto" \| "manual"` | — | `"auto"` | `auto` seeds context at conversation-open; `manual` registers the recall tool but injects nothing. Runtime-switchable via `set_context_mode()` |
| `http_observer` | `Callable[[dict], Any] \| None` | — | `None` | Fired for every Beacon HTTP call (request + response, no headers) |
| `agent_participant_variable` | `dict \| None` | — | `AiAgentType="GoogleADK"` | Full override for Beacon's `AiAgentParticipant` block |

Removed: `owner_id`, `auth`, `private_key` / `consumer_key` / `subject` / `login_url`, `agent_api_key`, `secret_server_url` — passing them raises `TypeError`.

### 5.4 Method Reference

---

#### `get_context`

Retrieves cross-session context for the current owner from Beacon. Called automatically by `wrap_before_model`.

**Signature:**

```python
async def get_context(*, auth=None) -> dict | None
```

**Returns:** A context dict from Beacon, or `None` if no prior context exists (new user / DLO sync not yet run).

**Notes:**
- Called automatically by `wrap_before_model` — you only need to call this directly if you are not using `wrap_before_model`
- Inside a bound turn, `auth=` is optional (the session's bound auth is used). Outside a turn it is required (`ValueError` otherwise), and the read runs on the conversation that auth's owner last wrote (`None` if there is none)

---

#### `bind_auth` / `release` / `end_session`

```python
async def bind_auth(session_id: str, auth: UserContextAuth | ContextAuth | ApiKeyAuth) -> None
async def release(auth) -> None
async def end_session(session_id: str) -> None
```

- **`bind_auth`** — call before a session's turn (right before `runner.run_async(..., session_id=session_id)`). Every Beacon call that turn makes — conversation open, ingest, recall, context packs — uses that auth's token; the owner is the auth's. Repeat calls with the same auth are cheap; a new auth object for the **same** owner re-routes the session; an auth for a **different** owner raises `ValueError`.
- **`release`** — on sign-out: flushes the auth's unfinished turn, closes its managers and clients, and detaches them. Its sessions record nothing until bound again. Final: that auth object is refused afterwards (`bind_auth` with it raises `RuntimeError`); the user's next sign-in brings a new auth. Unknown or repeat calls are no-ops.
- **`end_session`** — flushes the session's unfinished turn and drops its managers, owner binding, routing and local state. Does not release the auth. Call it when a conversation ends.

`get_context()`, `add_participant()` and `get_context_pack_instruction()` also take `auth=` (optional inside a bound turn).

---

#### `wrap_before_model` / `wrap_after_model` / `wrap_before_tool` / `wrap_after_tool`

Returns an ADK-compatible callback that can be passed directly to `LlmAgent`. Each method accepts an optional `existing=` parameter to compose with your own callbacks.

**Signature:**

```python
def wrap_before_model(existing: Callable | None = None) -> Callable
def wrap_after_model(existing: Callable | None = None) -> Callable
def wrap_before_tool(existing: Callable | None = None) -> Callable
def wrap_after_tool(existing: Callable | None = None) -> Callable
```

Your existing callback runs first; the adapter's ingestion logic runs after. Both sync and async existing callbacks are supported.

---

#### `close`

Closes every connection (flushing unfinished turns), then the shared HTTP pool. Local cleanup only. Idempotent; call when the process ends.

**Signature:**

```python
async def close() -> None
```

---

### 5.5 End-to-End Example: Google ADK Support Agent

Complete example — one adapter for every signed-in user, each session bound with `bind_auth`:

```python
import asyncio
from google.adk.agents import LlmAgent  # your existing Google ADK code
from google.adk.runners import Runner  # your existing Google ADK code
from google.adk.sessions import InMemorySessionService  # your existing Google ADK code
from google.genai import types as genai_types  # your existing Google ADK code
from agentic_context import GoogleAdkAdapter, UserContextAuth  # Agentic Context SDK

CONSUMER_KEY = "3MVG..."
LOGIN_URL = "login.salesforce.com"
BEACON_AGENT_ID = "your-registered-agent-id"
BEACON_DATASPACE = "default"


# One adapter, agent and runner for every user — no credentials on the adapter.
adapter = GoogleAdkAdapter(agent_id=BEACON_AGENT_ID, dataspace=BEACON_DATASPACE)
agent = LlmAgent(
    name="support_agent",
    model="gemini-3-flash-preview",
    instruction="You are a helpful support agent.",
    **adapter.callback_kwargs(),
)
session_service = InMemorySessionService()
runner = Runner(agent=agent, app_name="myapp", session_service=session_service)


async def run_session(auth: UserContextAuth, user_message: str) -> str:
    user_id = auth.user_id
    session = await session_service.create_session(
        app_name="myapp",
        user_id=user_id,
    )
    # This session runs on the user's own connection; owner = auth.user_id.
    await adapter.bind_auth(session.id, auth)

    message = genai_types.Content(role="user", parts=[genai_types.Part(text=user_message)])
    response = ""
    async for event in runner.run_async(
        user_id=user_id, session_id=session.id, new_message=message
    ):
        if hasattr(event, "content") and event.content:
            for part in (event.content.parts or []):
                if getattr(part, "text", None):
                    response += part.text

    await adapter.end_session(session.id)
    return response


# Multi-session memory: same signed-in user, two separate sessions
async def main():
    auth = UserContextAuth.login(
        consumer_key=CONSUMER_KEY, login_url=LOGIN_URL, aid=BEACON_AGENT_ID,
    )

    # Session 1
    resp1 = await run_session(auth, "I'm on the Pro plan and have a billing issue")
    print(f"Session 1: {resp1}")

    # Session 2 — Beacon returns context from Session 1
    resp2 = await run_session(auth, "What did we talk about last time?")
    print(f"Session 2: {resp2}")

    await adapter.release(auth)   # on sign-out
    await adapter.close()         # on shutdown

asyncio.run(main())
```

The adapter handles context retrieval and ingestion automatically on every turn. One adapter serves every signed-in user — `bind_auth(session_id, user_auth)` before each session's turn is the only identity step. Call `await adapter.release(auth)` when a user signs out and `await adapter.close()` on shutdown.

### 5.6 Multi-Session Memory

Each ADK session creates a fresh Beacon conversation (`conversation_id = session_id`), matching the convention used by the LangGraph and Claude adapters. Cross-session memory is returned by Beacon's owner-level context cache — `get_context()` scopes results to the bound auth's owner across all conversations for that user.

```python
adapter = GoogleAdkAdapter(agent_id="my-agent")   # one adapter for everyone

# Session 1 — alice signs in, run conversation
await adapter.bind_auth("ses-1", alice_auth)
# ... turns flushed to Beacon per turn ...
await adapter.end_session("ses-1")

# Session 2 — new session, same user
# Beacon returns prior context from Session 1 automatically via wrap_before_model
await adapter.bind_auth("ses-2", alice_auth)
# → get_context() returns facts from Session 1 on first turn
```

### 5.7 Go-Live Checklist

- [ ] `agent_id` matches a registered agent config in Beacon
- [ ] `bind_auth(session_id, auth)` before every session's turn, with the auth of the user identified by your own authenticated session (unbound sessions record nothing)
- [ ] `end_session(session_id)` when a conversation ends; `release(auth)` wired to sign-out
- [ ] `callback_kwargs()` unpacked into `LlmAgent` — wires all four callbacks
- [ ] `get_context()` returns `userContext` entries (confirms agent config exists in Beacon and prior data is ingested)
- [ ] (Optional) `close()` called on process shutdown to release HTTP connections — not required for data safety since ingestion is synchronous per turn

---

## 6. AgentContextClient

> **Preview.** Exported from `agentic_context` but not yet semver-committed.

Deep reference for `agentic_context.AgentContextClient` — the adapter-free client
(Design.md §8 for why lifecycle vs mid-turn tools). Import from
`agentic_context`; no framework SDK required. Same Beacon stack and `auth`
objects as the adapters (`ContextAuth` / `UserContextAuth`). For the
customer-facing integration guide (API reference, wiring patterns), see
[AGENT_CONTEXT_CLIENT.md](AGENT_CONTEXT_CLIENT.md).

```python
from agentic_context import AgentContextClient

ace = AgentContextClient()
opened = ace.start_conversation(title="chat", auth=auth, agent_id=agent_id)
# Inject opened["system_prompt_suffix"]; register ace.tool_specs()
ace.ingest_customer_message(user_text)
# on model tool call: ace.call_tool(name, arguments)
ace.ingest_agent_message(agent_reply)
```

### 6.1 Lifecycle methods

| Method | Role | Notes |
|--------|------|-------|
| `authenticate(...)` | Bind auth / agent / owner | Usually folded into `start_conversation`. |
| `start_conversation(conversation_id=None, *, title="", auth=..., agent_id=..., owner_id=..., owner_type=..., ...)` | Open + seed | Auth if needed; `get_initial_context` → `POST /api/v1/agentic/context` + `GET …/runtime-context-packs`; create conversation/session; returns `system_prompt_suffix`, `context`, `pack_ids`. Idempotent rebound when already open. |
| `ingest_customer_message(content, conversation_id=None, ...)` | Pre-turn write | `POST …/entries` as customer. Omit `conversation_id` when bound. |
| `ingest_agent_message(content, conversation_id=None, ...)` | Post-turn write | `POST …/entries` as agent. |

Lower-level host helpers (prefer `start_conversation` unless splitting open):
`allocate_session_id`, `get_initial_context`, `open_conversation`,
`bind_conversation`, `ingest`, `list_conversations`, `get_conversation`.
`reset()` clears local sessions + auth (no Beacon close) — same hygiene
pattern as adapter `close()`.

### 6.2 Mid-turn tools

| Method | Role | Notes |
|--------|------|-------|
| `tool_specs()` | Schema list | Deep copy of `ace_get_context` + `ace_get_context_pack` only. |
| `call_tool(name, arguments=None)` | Dispatch | Host lifecycle methods are **not** valid here. Strips `owner_id` / `agent_id`; normalizes camelCase. |
| `tool_skill_name()` / `tool_skill_dir()` | Skill packaging | Skill id `ace-mid-turn-tools`. |
| `get_context` / `get_context_pack` | Direct equivalents | Same Beacon calls `call_tool` uses; prefer `call_tool` when wiring model tools. |

**`call_tool` / pack status values**

| `status` | Meaning |
|----------|---------|
| `ok` | Use `context` |
| `not_ready` | Transport / preview failure — fall back; do not retry in a loop |
| `invalid_pack` | Unknown id — see `valid_pack_ids` |

### 6.3 Identity and concurrency

- One `AgentContextClient` instance per auth identity (`agent_id` / `owner_id` /
  `owner_type` / `dataspace`). Passing a different identity after
  authenticate raises. A later `auth` object must be provably the same
  identity without a token fetch: same auth class, agent id, login host,
  consumer key, `subject` / `xid`, and, for `UserContextAuth`, a resolved
  `user_id` equal to the bound one. A fresh `UserContextAuth` (no `user_id`
  yet) raises. Pass the bound auth object, or omit `auth`.
- Not thread-safe. The active conversation and open-turn state have no
  locks, and the HTTP clients share one `requests.Session`. Don't run
  lifecycle calls on one instance from several threads (or concurrent
  `asyncio.to_thread` calls) at once. LangGraph's `ToolNode` runs parallel
  tool calls from one model reply in threads against the same instance.
  The mid-turn tools only read state, but `requests.Session` is not
  documented as thread-safe.
- Pass `conversation_id` when multiple conversations are open on the same
  client; omit it when a single conversation is bound.
- The owner resolves in this order: the auth's `xid` (`ContextAuth` /
  `ApiKeyAuth`; `owner_id=` ignored) → the auth's `user_id` (`UserContextAuth`;
  an `owner_id=` passed must match, else `ValueError`) → `owner_id=` (only for
  an auth with neither). Mid-turn tools can't override it (`call_tool` strips
  `owner_id`).

### 6.4 Demos

- `examples/client_direct_demo/` — direct method calls from a LangGraph host
- `examples/client_hooks_demo/` — lifecycle hooks + MCP mid-turn tools on
  Claude Agent SDK

Also: [QUICKSTART.md](./QUICKSTART.md), Design.md §8.

---


## 7. Troubleshooting

### HTTP 401 Unauthorized

Every auth (`UserContextAuth`, `ContextAuth`, `ApiKeyAuth`) refreshes its token
automatically, both before expiry and on a `401`. A persistent 401 means the
credentials themselves are wrong: check the consumer key, login URL (a bare
`*.salesforce.com` host), scopes, and that `aid` / `agent_id` is registered.

With `UserContextAuth`, a `ReauthRequired` exception means the refresh token was
revoked or expired. Send the user back through `UserContextAuth.login()` (or your
backend authorize flow).

### `ValueError` / `RuntimeError` before any Beacon call

| Message | Cause | Fix |
|---------|-------|-----|
| `... auth= is required` | A Beacon call without `auth=` (or an ADK session never bound) | Pass the user's auth (ADK: `bind_auth(session_id, auth)`) |
| owner mismatch | `owner_id=` differs from a `UserContextAuth`'s `user_id` | Drop `owner_id=`; the owner comes from the auth |
| session belongs to another owner | One `session_id` used for two owners | Use a new `session_id`, or `end_session()` first |
| `... was released` | The auth was passed to `release()` | Build a new auth for the user's next sign-in |
| `TypeError: unexpected keyword` on the constructor | A removed credential/owner kwarg | Move it to a per-call auth (§2) |

### `get_context()` Returns `None` or Empty `userContext`

| Cause | Fix |
|-------|-----|
| Agent config not registered in Beacon | Register your `agent_id` in Beacon admin |
| No data ingested yet | Ingest at least one turn first |
| Wrong auth / owner | Context is keyed on the owner — check the auth's `user_id` / `xid` is the user who wrote the data |
| Session fallback picked nothing | With no `session_id`, the owner's last-written session is used; pass `session_id` explicitly |
| Cross-session `get_context()` returns empty | Known Beacon server limitation — owner-level context cache not yet active in test environments. In-session context works correctly. |

### Records Not Appearing

| Check | Fix |
|-------|-----|
| Is `agent_id` correct? | Must match exactly (case sensitive) |
| Is `dataspace` correct? | Default is `"default"` |
| Is `close()` being called? | Without it, background POSTs may not complete |
| Are you getting errors in logs? | Enable debug logging (see below) |

### Enable Debug Logging

```python
import logging
logging.basicConfig(level=logging.DEBUG)
logging.getLogger("agentic_context").setLevel(logging.DEBUG)
```

### "Session already closed" Error

You called `push()` after `close()` (after `close()`, an adapter can't be reopened). The lifecycle is one-directional:

```
start → push → push → ... → close  ✓
start → push → close → push        ✗ Error
```

---

**End of Advanced Guide**

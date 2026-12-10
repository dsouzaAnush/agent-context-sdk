# Agentic Context SDK — Quickstart

Give your agent cross-session context in one screen. Deep reference lives in
[ADVANCED.md](ADVANCED.md); prerequisites in [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md).

## Install

```bash
pip install agent-context-sdk
```

That's the whole install. All eight adapters ship inside this one distribution.
The agent-framework SDKs themselves (`claude-agent-sdk`, `google-adk`,
`langgraph`/`langchain-core`, `agent-framework-foundry`, `openai-agents`,
`pydantic-ai-slim`, `semantic-kernel`, `boto3`) are
**not** bundled — you're expected to already have the one your agent runs on.
If you don't, install it directly, e.g. `pip install claude-agent-sdk`.
Requires Python 3.10+.

The distribution is `agent-context-sdk`; the import package is `agentic_context`.
Every adapter is re-exported from the top-level package, so one import line
reaches all eight:

```python
from agentic_context import (
    ClaudeAdapter, GoogleAdkAdapter, LangGraphAdapter, FoundryAdapter, OpenAIAdapter,
    PydanticAIAdapter, SemanticKernelAdapter, BedrockAgentsAdapter,
)
```

These are resolved lazily — importing a name only loads that framework's SDK, so
you can pull `ClaudeAdapter` without LangGraph/ADK present. If a framework SDK is
missing, the adapter tells you exactly which package to install. Per-package
imports work too if you prefer them — `from agentic_context_claude import
ClaudeAdapter`, `from agentic_context_adk import GoogleAdkAdapter`,
`from agentic_context_langgraph import LangGraphAdapter`,
`from agentic_context_foundry import FoundryAdapter`,
`from agentic_context_openai import OpenAIAdapter`,
`from agentic_context_pydantic_ai import PydanticAIAdapter`,
`from agentic_context_semantic_kernel import SemanticKernelAdapter`,
`from agentic_context_bedrock_agents import BedrockAgentsAdapter`,
`from agentic_context_agentforce import AgentforceAdapter`,
`from agentic_context_heroku import HerokuAdapter`, and
`from agentic_context_fin import FinAdapter`. Agentforce, Heroku and Fin need
no framework SDK: the adapters call those services over HTTP.

## Credentials

Every adapter authenticates through a Salesforce Connected App. Build
**one** adapter for the whole app — constructors take no credentials — and pass
an end user's auth **per call** (`auth=...`). Pick the auth that matches who
the end user is:

- **Signed-in Salesforce user (`UserContextAuth`)** — the owner of their turns
  is `auth.user_id`.
- **Your customer, via a service account (`ContextAuth`)** — one per end user,
  built with `aid=` and `xid=`; the owner is `xid`.
- **Portal-minted key (`ApiKeyAuth(api_key, aid=, xid=)`)** — like
  `ContextAuth`, one per end user; the owner is `xid`.

A call without `auth=` raises `ValueError("... auth= is required ...")`. The
examples below use a signed-in user's `user_auth`; any of the three works in
its place.

### Option A — `UserContextAuth.login()` (Salesforce user, OAuth + PKCE)

Opens the Salesforce login page in a browser, catches the callback on a short-lived
loopback listener, and returns an `auth` holding the user's refresh token.

```python
from agentic_context import UserContextAuth

user_auth = UserContextAuth.login(
    consumer_key="3MVG...",                  # Connected App consumer key
    login_url="login.salesforce.com",        # login host, no scheme
    aid="your_agent_id",                     # Registered agent id
)
# user_auth.user_id is the signed-in user's 005… — the owner of their turns.
```

The ECA referenced by `consumer_key` must register
`http://localhost:53682/callback` as a callback URL, enable the web-server
flow with **Require secret for web server flow** → off, and grant the scopes
`api refresh_token cdp_ingest_api`. Pass a different `port=` to
`UserContextAuth.login()` if 53682 is unavailable; register the matching
callback.

Salesforce may rotate the refresh token on each refresh. For a long-running
process, hand `UserContextAuth.login()` an `on_refresh_token=…` callback and
persist the new value — otherwise the token lives only in this process. For a
backend serving users (not a local CLI), skip `.login()` and host your own
callback with `UserContextAuth.authorization_request()` /
`UserContextAuth.redeem_code()`; see [ADVANCED.md](ADVANCED.md) for the full
backend flow and `RefreshTokenStore` wiring.

A `ReauthRequired` exception from any adapter call means the refresh token
has been revoked — route the user back through `UserContextAuth.login()`.

### Option B — `ContextAuth` (Service account, JWT bearer)

A backend acts for your customers under one service identity. No browser; the
Connected App's RSA private key proves identity. Build one `ContextAuth` **per
end user**, naming that user with `xid=`:

```python
from agentic_context import ContextAuth

customer_auth = ContextAuth(
    private_key=open("server.key").read(),  # PEM RSA private key
    consumer_key="3MVG...",                  # Connected App consumer key
    subject="you@example.com",               # Salesforce username (JWT bearer)
    login_url="login.salesforce.com",        # login host, no scheme
    aid="your_agent_id",                     # Registered agent id
    xid=customer_id,                         # End user's external id = the owner
)
```

Pass it per call as `auth=customer_auth`, exactly like `user_auth` in the
examples below. The owner is `xid` (an `owner_id=` passed alongside is
ignored). `ContextAuth`s built from the same credentials share the JWT login,
so many users don't multiply logins against your org's rate limits; the
per-user token exchange stays separate. Call `await adapter.release(customer_auth)`
when that user is done.

## Wiring an adapter

### Claude Agent SDK

```python
from claude_agent_sdk import ClaudeAgentOptions, query  # your existing Claude Agent SDK code
from agentic_context import ClaudeAdapter  # Agentic Context SDK

adapter = ClaudeAdapter(agent_id=your_agent_id)  # one, shared by every user

options = ClaudeAgentOptions(model="<claude-model>")  # your existing Claude Agent SDK code
options = adapter.apply_to(options, session_id=session_id, auth=user_auth)

async for message in query(prompt=user_prompt, options=options):  # your existing Claude Agent SDK code
    ...


```

Prefer to wire the pieces yourself? Skip `apply_to`, build
`adapter.mcp_server(...)` and `adapter.hooks(session_id, auth=user_auth)` yourself, and
pass them to `ClaudeAgentOptions`. `apply_to` does both for you and leaves your
`system_prompt` alone. `adapter.context_system_prompt_guidance()` is optional
text you can append to your own prompt to teach the agent when to recall
memory.

### LangGraph

```python
from agentic_context import LangGraphAdapter  # Agentic Context SDK

def build_graph(sdk_tools):  # your existing LangGraph code, wrapped in a function
    tools = [*sdk_tools, *my_tools]
    model_with_tools = model.bind_tools(tools)
    ...  # add nodes (e.g. ToolNode(tools)) and edges as usual
    return builder.compile()

async with LangGraphAdapter(graph=build_graph, agent_id=your_agent_id) as adapter:
    await adapter.run(user_input, session_id=session_id, auth=user_auth)
```

`graph=` takes a builder: the adapter calls it once with its SDK tools
(`recall_customer_context` and `get_context_pack`) and drives the compiled graph
it returns. That way the tools are bound to your model before the graph is
compiled. Add your own tools alongside them in the same list. If your graph
doesn't need the SDK tools, you can pass an already-compiled graph instead.

The adapter is shared by every user; each `run()` passes that user's
`auth=` and an explicit `session_id`. `run()` drives one turn and ingests all
of its records (user message, reasoning, tool calls/results, reply) in one POST
when the turn ends; use
`async for r in adapter.stream(...)` to see each record as it's produced.

### Google ADK

```python
from google.adk.agents import LlmAgent  # your existing Google ADK code
from agentic_context import GoogleAdkAdapter  # Agentic Context SDK

adapter = GoogleAdkAdapter(agent_id=your_agent_id)  # one, shared by every user

agent = LlmAgent(
    name="my_agent",
    model="<gemini-model>",
    tools=[*adapter.default_tools()],
    **adapter.callback_kwargs(),
)

# Before each user's turn (ADK callbacks have no per-call auth=):
await adapter.bind_auth(session_id, user_auth)
```

Context is fetched from ACE (Agent Context Engine) and every turn is ingested automatically via the
ADK callbacks. `default_tools()` adds the agent-driven `recall_customer_context`
and `get_context_pack` tools.

### Microsoft Foundry

```python
from agent_framework import Agent, AgentSession  # your existing Microsoft Foundry code
from agent_framework_foundry import FoundryChatClient  # your existing Microsoft Foundry code
from agentic_context import FoundryAdapter  # Agentic Context SDK

adapter = FoundryAdapter(agent_id=your_agent_id)  # one, shared by every user
agent = Agent(FoundryChatClient(), instructions=MY_PROMPT)
session = AgentSession(session_id=session_id)
await adapter.run(agent, user_input, session=session, auth=user_auth)
```

The first `run`/`stream` for a `session_id` seeds FAST context once. Every turn
registers `recall_customer_context` and `get_context_pack`. There is no
`context_mode` knob.


### OpenAI Agents SDK

```python
from agents import Agent, Runner  # your existing OpenAI Agents SDK code
from agentic_context import OpenAIAdapter  # Agentic Context SDK

adapter = OpenAIAdapter(agent_id=your_agent_id)  # one, shared by every user

agent = Agent(
    name="my_agent",
    model="<gpt-model>",
    instructions=adapter.instructions_provider(
        base=MY_PROMPT,
        session_id=session_id,
        auth=user_auth,
    ),
    tools=[*adapter.default_tools(session_id, auth=user_auth)],
)

hooks = adapter.run_hooks(session_id, user_input=user_input, auth=user_auth)
try:
    result = await Runner.run(agent, user_input, hooks=hooks)
finally:
    await hooks.flush()
```

`instructions_provider` fetches the agent's context-pack catalog once per
`session_id` and appends `[Available context packs]` to `base` on every turn.
`run_hooks(session_id, user_input=...)` captures the run as one turn: the user
message, the agent's replies, reasoning, and tool calls share one
`interaction_id` and go to ACE in one POST when the run finishes. The hooks
never see the run's input, so pass it as `user_input`. `flush()` in `finally`
posts a run that ended without a final output (an exception, max turns); after
a normal finish it is a no-op. With `Runner.run_streamed`, put the
`stream_events()` loop inside the `try` instead, so `flush()` runs after the
stream is consumed. `default_tools()` adds
`recall_customer_context` and `get_context_pack`. Rebuild (or re-call
`instructions_provider`) per new `session_id`.

> **Why `base` flows through the adapter.** `Agent(instructions=…)` is a single
> slot — the string (or callable returning the string) is the whole system
> message. Claude's `ClaudeAgentOptions` splits this in two: `system_prompt`
> (customer, static) and the `UserPromptSubmit` hook's `additionalContext`
> (adapter, dynamic), merged by the SDK at turn time. OpenAI has no second
> slot, so whatever emits `instructions` emits the whole thing — the adapter
> needs `base` to produce `f"{base}\n\n{pack_list_block}"`.

### Pydantic AI

```python
from pydantic_ai import Agent  # your existing Pydantic AI code
from agentic_context import PydanticAIAdapter  # Agentic Context SDK

adapter = PydanticAIAdapter(agent_id=your_agent_id)  # one, shared by every user
agent = Agent("<model>", instructions=MY_PROMPT)

result = await agent.run(
    user_input,
    message_history=history,
    capabilities=[adapter.capability(session_id, auth=user_auth)],
)
```

The capability adds `recall_customer_context`, adds the conversation's FAST
context to the instructions (read once per `session_id`; `context_mode="manual"`
turns that off), and posts the run's new messages when it finishes: the user
prompt, thinking, tool calls and results, and the answer (a structured output
is the answer). Works with `run`, `run_stream` and `iter`. To post messages
yourself, `await adapter.push(session_id, result.new_messages(), auth=user_auth)`;
stored histories (`ModelMessagesTypeAdapter` JSON) map the same way. Needs
Python 3.11+.

### Microsoft Semantic Kernel

```python
from semantic_kernel.agents import ChatCompletionAgent  # your existing SK code
from agentic_context import SemanticKernelAdapter  # Agentic Context SDK

adapter = SemanticKernelAdapter(agent_id=your_agent_id)  # one, shared by every user

response = await adapter.run(
    agent, user_input, session_id=session_id, thread=thread, auth=user_auth,
)
thread = response.thread
```

`run()` invokes a copy of the agent whose kernel has the `agent_context` plugin
(`recall_customer_context`) and whose instructions carry the context; your
agent and kernel are not changed. Each function call and result is collected
through `on_intermediate_message` (yours still runs) and the turn goes out in
one POST. Kernel-only apps add `adapter.plugin(session_id, auth=user_auth)` to
their kernel and call `adapter.push_chat_history(session_id, history,
start=..., auth=user_auth)` after each turn.

### Amazon Bedrock Agents

Add the recall tool to your Bedrock agent once, as a `RETURN_CONTROL` action
group (no Lambda), then prepare the agent:

```python
import boto3
from agentic_context import BedrockAgentsAdapter

boto3.client("bedrock-agent").create_agent_action_group(
    agentId=BEDROCK_AGENT_ID, agentVersion="DRAFT", **BedrockAgentsAdapter.action_group(),
)
```

Then run each turn through the adapter:

```python
adapter = BedrockAgentsAdapter(
    your_agent_id,  # one, shared by every user
    client=boto3.client("bedrock-agent-runtime"),
    bedrock_agent_id=BEDROCK_AGENT_ID,
    bedrock_agent_alias_id=BEDROCK_ALIAS_ID,
)
turn = await adapter.invoke(user_input, session_id=session_id, auth=user_auth)
print(turn.text)
```

`invoke()` passes the context as the `agent_context` prompt session attribute,
answers `recall_customer_context` in your process, and posts the turn with its
traces: rationale, reasoning, action group, knowledge base, code interpreter
and collaborator calls with their results. When the agent calls one of your own
`RETURN_CONTROL` action groups, `turn.return_control` is set; answer with
`adapter.invoke(None, session_id=..., return_control_results=[...],
invocation_id=turn.return_control["invocationId"], auth=user_auth)`.
For AgentCore-hosted agents, use the adapter of the framework you host there
(Strands has none yet).

### Agentforce

Agentforce runs the agent in Salesforce; the adapter talks to it through the
Agent API. Add a Text context variable named `customer_context` to the agent
and reference it in the agent's instructions. Then send each turn:

```python
from agentic_context import AgentforceAdapter

adapter = AgentforceAdapter(
    your_agent_id,  # one, shared by every user
    agentforce_agent_id=AGENTFORCE_AGENT_ID,          # 0Xx...
    instance_url="https://your-domain.my.salesforce.com",
)
turn = await adapter.send(user_input, session_id=session_id, auth=user_auth,
                          agentforce_token=agent_api_token)
print(turn.text)
...
await adapter.end(session_id, auth=user_auth, agentforce_token=agent_api_token)
```

The first `send()` opens an Agent API session with the conversation's context
in `customer_context`; later turns reuse it. Each turn is posted with the
agent's replies. `agentforce_token` is the Agent API access token from your
own connected app; the adapter stores none. Agentforce runs its actions in
Salesforce, so there is no client-side recall tool.

### Heroku Managed Inference and Agents

The adapter reads the add-on's `INFERENCE_URL` and `INFERENCE_KEY`, and the
model from `INFERENCE_MODEL_ID` (set it to the model you attached, such as
`claude-4-5-haiku`, or pass `model=`). `run()` calls `/v1/agents/heroku`, where Heroku runs
the agent loop and its `heroku_tool` and `mcp` tools:

```python
from agentic_context import HerokuAdapter

adapter = HerokuAdapter(your_agent_id)
turn = await adapter.run(
    history,  # the chat so far, ending with the user's message
    session_id=session_id, auth=user_auth,
    tools=[{"type": "heroku_tool", "name": "dyno_run_command",
            "runtime_params": {"target_app_name": "my-app", "tool_params": {...}}}],
)
history += turn.messages
```

The context goes in the system message, and the turn is posted with each tool
call and result. `chat()` calls `/v1/chat/completions` instead and runs the
tool loop in your process: it answers `recall_customer_context` and calls your
`tool_handlers={"name": fn}`.

### Intercom Fin

Fin runs in Intercom and calls your backend. Serve its data connector and
Intercom's webhook with the adapter:

```python
from agentic_context import FinAdapter

adapter = FinAdapter(your_agent_id)

# POST /fin/context: Fin asks for the verified customer's context
answer = await adapter.context(conversation_id, auth=customer_auth)
answer = await adapter.context(conversation_id, auth=customer_auth,
                               context_pack="Order_and_Delivery", params={"order_id": order_id})

# POST /intercom/webhook: save the conversation's new messages
if not FinAdapter.verify_signature(raw_body, x_hub_signature, INTERCOM_CLIENT_SECRET):
    raise PermissionError
conversation = await adapter.fetch_conversation(conversation_id, access_token=INTERCOM_TOKEN)
customer = FinAdapter.customer_id(conversation)  # map to your verified user, then their auth
await adapter.push_conversation(conversation, auth=customer_auth)
```

The Intercom conversation maps to `intercom-<id>`. Each `context()` call is
saved there as Fin's tool call (`fin_data_connector`) with its result, so the
conversation keeps what Fin looked up as well as what it said
(`record_lookups=False` turns that off). Intercom sends the whole
conversation on every webhook, so the adapter posts only parts it has not
posted before; pass `store=` to keep that record in your database across
workers. Internal notes are never posted. Bind `auth` and pack `params` from
the verified Intercom user, never from Fin's input.

## Context packs (preview)

A **context pack** is a named bundle of structured detail — a plan's rules, a
customer's claims — that the agent pulls on demand, in addition to the fast
context seeded at conversation open. Every adapter offers a `get_context_pack`
tool, so any agent built from this Quickstart can offer packs. The tools you
already wired include it: `default_tools()` on ADK, OpenAI, and Claude
(`apply_to` registers it for you), the `sdk_tools` passed to your `graph=`
builder on LangGraph, and `run` / `stream` on Foundry.
LangGraph and Foundry also have an adapter method, `get_context_pack_list()`,
that reads the catalog from `GET /api/v1/agentic/runtime-context-packs`. It is
a method, not a tool.

The tool accepts only the pack ids in the server-advertised catalog. An id
outside it is rejected without a network call. Where the adapter takes a
`valid_pack_ids` list, ADK, LangGraph, and OpenAI use it only as the fallback
for when the catalog is empty. Foundry is different: a `valid_pack_ids` you pass
to `make_get_context_pack_tool(...)` replaces the catalog, so an id that is in
the catalog but not in your list is rejected. Claude always uses the catalog,
which the `UserPromptSubmit` hook fetches. `make_get_context_pack_tool(...)` builds
the tool on its own if you assemble a custom tool list. Its arguments differ per
adapter:

| Adapter | `make_get_context_pack_tool` arguments |
|---|---|
| Google ADK, LangGraph | `(valid_pack_ids, *, param_defaults, timeout)` — auth comes from `bind_auth` (ADK) or the `run`/`stream` call (LangGraph) |
| OpenAI Agents SDK | `(valid_pack_ids, session_id, *, auth, param_defaults, timeout)` |
| Microsoft Foundry | `(session_id, *, valid_pack_ids, auth, param_defaults, timeout)` |
| Claude Agent SDK | `(session_id, *, auth, param_defaults, timeout)` — no id list |

The tool is **best-effort and never raises**. It returns one of:

- `{"status": "ok", "context": {...}}` — the pack payload.
- `{"status": "not_ready", "detail": ...}` — the pack endpoint isn't live here
  yet (this is a **preview** capability), or the read failed/timed out.
- `{"status": "invalid_pack", "valid_pack_ids": [...]}` — the id isn't advertised.
- `{"status": "invalid_version", "message": ...}` — the model passed a
  `context_pack_version` that isn't an integer (Claude, Google ADK, LangGraph,
  OpenAI; Foundry's tool schema types it as an integer).
- `{"status": "version_expired", "latest_version": ..., "latest": ...}` — the
  pack has been republished since this agent saw the catalog. See
  [Context-pack versioning](#context-pack-versioning-preview) below.

The owner/subject is bound **server-side** from the resolved session — the LLM
only ever supplies `context_pack_id`, an optional `params`, and a
`context_pack_version` (**required** whenever the catalog entry advertises a
`version`; see below).

Every adapter also injects `CONTEXT_PACK_INSTRUCTION` for you.
It is a shared, domain-neutral system-prompt block that tells the model when to
reach for a pack, to fetch once and reuse, to echo `context_pack_version`
whenever the catalog carries one, and to degrade gracefully on `not_ready` /
`version_expired`. It goes ahead of the `[Available context packs]` catalog and
after your own prompt. It's only added when the session's catalog lists at
least one pack, since otherwise there's nothing to fetch. **Don't add it to your
prompt yourself.**

The first turn of each session fetches the server-published copy
(`GET /api/v1/agentic/prompts/system/context_pack_instruction`) and pins it, so
the text never changes mid-conversation. If the fetch fails or the server has no
copy, the session uses the bundled constant instead and the turn carries on.
After a failed fetch, new sessions skip the fetch for 10 s, so a ACE outage
doesn't slow every new session's first turn.

Where the instruction lands, per adapter:

| Adapter | Injected by | Turn it off |
|---|---|---|
| Google ADK | `callback_kwargs()` (the system instruction) | — |
| Claude Agent SDK | the `UserPromptSubmit` hook (`additionalContext`) | `apply_to(..., add_system_prompt_guidance=False)` or `hooks(..., inject_context_pack_instruction=False)` |
| LangGraph | the injected `SystemMessage` that carries the catalog | — |
| OpenAI Agents SDK | `instructions_provider(base=...)` | — |
| Microsoft Foundry | `context_provider()` / `run()` | — |

Most adapters add the instruction and catalog on every turn. Claude adds them
once per Claude conversation, because hook `additionalContext` stays in Claude's
history. It adds them again after a compaction, for a new conversation, or when
the catalog changes. A turn that ends before its `Stop` hook fires gets them
again on the next turn.

If your prompt already contains the instruction (the server copy or the bundled
text), the adapter doesn't add it a second time. Claude looks in
`system_prompt` when it is a `str`, a preset's `append`, or a custom `prompt` (not
a file prompt). `apply_to()` passes `system_prompt` to the hook for you; with
manual `hooks()` wiring, pass `system_prompt=` yourself. LangGraph can't see the
prompt inside your graph, so if you upgrade from an older setup, remove any
`CONTEXT_PACK_INSTRUCTION` you added to it yourself.

So wiring packs is just a matter of offering the tool. Use `default_tools()`
**or** your own `make_get_context_pack_tool(...)`, not both — both register a
tool named `get_context_pack`, and duplicate tool names are rejected or
ambiguous.

**Google ADK** — `default_tools()` already includes the tool. To set a fallback
id list, build the list yourself instead:

```python
agent = LlmAgent(
    name="my_agent",
    model="gemini-3-flash-preview",
    instruction=MY_PROMPT,
    tools=[
        adapter.make_context_retrieval_tool(),
        adapter.make_get_context_pack_tool(["PlanRules", "Claims"]),
    ],
    **adapter.callback_kwargs(),
)
```

**Claude Agent SDK** — `apply_to` (above) already registers and allows
`get_context_pack`. If you wire it yourself, register `default_tools()` on the
MCP server, allow both tools, and pass `hooks(...)` (with your `system_prompt`)
so the instruction and catalog are injected:

```python
from claude_agent_sdk import ClaudeAgentOptions, create_sdk_mcp_server  # your existing Claude Agent SDK code

server = create_sdk_mcp_server(
    name="context", version="1.0.0",
    tools=[*adapter.default_tools(session_id, auth=user_auth)],  # recall + get_context_pack
)
options = ClaudeAgentOptions(
    system_prompt=MY_PROMPT,
    mcp_servers={"context": server},
    allowed_tools=[
        "mcp__context__recall_customer_context",
        "mcp__context__get_context_pack",
    ],
    hooks=adapter.hooks(session_id, auth=user_auth, system_prompt=MY_PROMPT),
)
```

**LangGraph** — nothing extra to wire. The `sdk_tools` the adapter passes to
your `graph=` builder already include `get_context_pack` (see
[LangGraph](#langgraph)), so don't add a second `make_get_context_pack_tool(...)`
to the list you bind.

```python
def build_graph(sdk_tools):
    tools = [*sdk_tools, *my_tools]   # sdk_tools = recall + get_context_pack
    model_with_tools = model.bind_tools(tools)
    ...
```

**OpenAI Agents SDK** — `default_tools()` already includes the tool. Pass
`valid_pack_ids=` to set the fallback id list.
`instructions_provider` builds `base`, then the instruction, then the catalog,
on every turn:

```python
agent = Agent(
    name="my_agent",
    model="gpt-4.1",
    instructions=adapter.instructions_provider(
        base=MY_PROMPT,
        session_id=session_id,
        auth=user_auth,
    ),
    tools=[
        *adapter.default_tools(
            session_id, valid_pack_ids=["PlanRules", "Claims"], auth=user_auth,
        ),
    ],
)
```

**Microsoft Foundry** — nothing extra. `run` / `stream` register the pack
tools and inject the instruction and catalog each turn:

```python
agent = Agent(FoundryChatClient(), instructions=MY_PROMPT)
```

Building your own prompt with injection turned off? Call
`await adapter.get_context_pack_instruction(session_id, auth=user_auth)` to get
the text pinned for that session. It never raises; without `auth=` (or when the
fetch fails) it returns the bundled text.

Two optional knobs on `make_get_context_pack_tool(...)` (all five adapters;
`default_tools()` doesn't take them, so build the tool yourself to use them):
`param_defaults={...}` merges fixed pack `params` into every call (a key the
model also sends overrides the default; if the model's value is blank the key
is dropped, default included), and `timeout=` overrides the per-call HTTP budget — a pack POST
fans out across slow sources, so it defaults to `CONTEXT_PACK_TIMEOUT_S`
(60s), independent of the fast-read client timeout.

> **Preview.** The pack read is `POST /api/v1/agentic/context`, which may not be
> deployed in every environment yet — hence the `not_ready` status and the
> "degrade, never fail" guidance baked into `CONTEXT_PACK_INSTRUCTION`.

### Context-pack versioning (preview)

A pack's shape (description, data needs, parameters) can change at any time
when the catalog owner republishes it. If the agent plans against one revision
and ACE has moved on since, the fetched pack may no longer carry the data
needs the plan assumed. **Versioning** gives the agent a way to detect that
and recover. Every adapter — Claude, Google ADK, LangGraph, Foundry, and
OpenAI — wires this through the pack tool schema as a `context_pack_version`
argument, and the shared `CONTEXT_PACK_INSTRUCTION` teaches the LLM when to
pass it (**required** whenever the catalog entry carries a `version`;
omitted only when the entry has no `version` field).

The flow:

1. The pack catalog block (`[Available context packs]`) carries a `version`
   on every pack entry the server knows a revision for.
2. `CONTEXT_PACK_INSTRUCTION` tells the LLM to echo that `version` back to
   `get_context_pack` as `context_pack_version` so it only gets back the same
   revision it planned against.
3. If ACE has republished the pack, it returns a
   `{"status": "version_expired", "latest_version": ..., "latest": "..."}`
   envelope — `latest` is a TOON description of the new pack (id,
   description, version, dataNeeds). The LLM compares its plan to the new
   dataNeeds and either retries with the new version or tells the user which
   piece is no longer available. Guidance caps the retry at once per turn.

Whenever the catalog entry for a pack carries a `version`, the LLM instruction
makes `context_pack_version` mandatory — it MUST be echoed back on every call so
the agent gets the exact revision it planned against. Only omit it when the
catalog entry has no `version` field. The SDK defends the MUST at the tool
boundary: if the model forgets to pass `context_pack_version`, the adapter
auto-fills it from the cached catalog so a pinned call still goes out. ACE
also accepts a bare call without `context_pack_version` and serves the live
revision — that path is reserved for pre-versioned deployments where the server
has not yet started advertising `version` in the catalog.

## Shared defaults

The examples above pass only the essentials. The adapters share a set of
optional knobs, so you can stay on the defaults until you need to tune them.
These are the same across Claude, Google ADK, LangGraph, Foundry, and OpenAI
unless noted:

| Parameter | Default | What it controls |
| --- | --- | --- |
| `context_mode` | `"auto"` | `"auto"` seeds fast context once, then lets the agent call recall on demand. `"manual"` turns off automatic injection; the recall tool stays registered. Claude, ADK, LangGraph, and OpenAI accept both; LangGraph also accepts `"per-turn"`. Foundry has no mode knob — it always seeds once and always registers the tools. |
| `dataspace` | `CDP_DATASPACE`, then `"default"` | The CDP dataspace records are written to and read from. Foundry doesn't read `CDP_DATASPACE`; it defaults straight to `"default"`. |
| `owner_type` | from the per-call `auth` | Identity kind of the owner: `"employee"` with `UserContextAuth`, `"individual"` with `ContextAuth` or `ApiKeyAuth`. Exposed on all five adapters. |

Claude and OpenAI also take `use_async` (default `True`). None of these are
required to get started; pass them only to override the default shown here.


## One adapter, many users

Every example above keeps **one** adapter and passes each user's auth on the
call. Adapter constructors take no credentials.

```python
async with LangGraphAdapter(graph=build_graph, agent_id=your_agent_id) as adapter:
    await adapter.run(user_input, session_id=session_id, auth=user_auth)
    ...
    await adapter.end_session(session_id)   # conversation over
    await adapter.release(user_auth)        # user logged out / done
```

- **One session, one owner.** The first call on a `session_id` binds it to that
  auth's owner (`user_id` for `UserContextAuth`, `xid` for `ContextAuth` /
  `ApiKeyAuth`). A call on it with a different owner raises `ValueError`; a new
  auth for the same owner (the user signed in again) is fine.
  `end_session(session_id)` frees the id.
- **Your app owns the lifecycle.** Reuse one auth object per user. Call
  `release(auth)` when they are done — it is final, so their next sign-in
  brings a new auth. `end_session` does not close auths. Call `close()` (or
  leave the `async with`) at shutdown.
- **Omitting `session_id`.** Claude, OpenAI, and Google ADK fall back to that
  owner's most recently written session. LangGraph and Foundry always need an
  explicit `session_id`.
- **Framework callbacks without `auth=`.** Google ADK binds per session:
  `await adapter.bind_auth(session_id, user_auth)` before the turn. Foundry
  does the same before a direct `agent.run()`; its own `run` / `stream(auth=)`
  bind for you.
- **The context-pack catalog is per agent**, shared by all users.

See [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md#one-adapter-many-signed-in-users-per-call-auth)
for which methods take `auth=` on each adapter.


## Without an adapter — `AgentContextClient` (preview)

If your runtime has no adapter, or you need to own the lifecycle yourself,
`AgentContextClient` exposes the same ingestion lifecycle and mid-turn tools the
adapters use internally. Same `auth` as above. See
[AGENT_CONTEXT_CLIENT.md](AGENT_CONTEXT_CLIENT.md).


## Next steps

- Prerequisites, Connected App setup, env vars → [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md)
- Full constructor tables, sync mode, snapshot handoff, HTTP observability, go-live checklists, troubleshooting → [ADVANCED.md](ADVANCED.md)

# agentic-context-openai

OpenAI adapter for agent-context-sdk. Normalizes Chat Completions
messages or OpenAI Agents SDK Responses items into Beacon `Record`s and ships
them through the shared `SessionManager` lifecycle.

Primary runtime target: the OpenAI Agents SDK (`openai-agents`), the direct
analog of `claude-agent-sdk` / `google-adk` / `langgraph`. Also accepts a plain
Chat Completions messages list for the simple snapshot path — teams that only
drive `openai.chat.completions.create(messages=...)` can ship transcripts
without adopting a new runtime.

## Install

The adapter ships inside the root `agent-context-sdk` wheel. Install the core
plus the OpenAI Agents SDK:

```bash
pip install agent-context-sdk
pip install openai-agents  # only required for make_context_retrieval_tool()
```

## Usage — snapshot (Chat Completions)

The adapter holds no credentials. One adapter serves every end user; each
Beacon call passes that user's auth as `auth=`.

```python
from agentic_context import ContextAuth
from agentic_context_openai import OpenAIAdapter

adapter = OpenAIAdapter(agent_id="support-bot")

# One auth per end user, reused for all of that user's conversations.
# aid and xid are required; the owner is xid.
auth = ContextAuth(
    private_key=open("server.key").read(),
    consumer_key="3MVG...",
    subject="user@org.com",
    login_url="login.salesforce.com",
    aid="support-bot",
    xid="customer@corp.com",
)

messages = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi, how can I help?"},
]
await adapter.push("conv-123", messages=messages, auth=auth)
await adapter.release(auth)   # when this user is done
await adapter.close()         # at app shutdown
```

## Usage — snapshot (OpenAI Agents SDK)

```python
from agents import Agent, Runner

agent = Agent(name="support", instructions="…")
result = await Runner.run(agent, "Hello")
await adapter.push("conv-123", items=result.to_input_list(), auth=auth)
```

Push a finished transcript once. Event ids are not sent, so nothing is
deduped: pushing the full transcript again every turn re-writes all earlier
turns. For per-turn ingestion, push only the new items (or use `run_hooks`).

## Per-call `auth=`

Every Beacon call takes `auth=` — `push`, `ingest`, `run_hooks`,
`instructions_provider`, `default_tools`, `get_context`, `get_session`, … — and
a call without it raises `ValueError`. It can be a `ContextAuth(..., aid=,
xid=)` (owner = `xid`), an `ApiKeyAuth(api_key, aid=, xid=)`, or a signed-in
user's `UserContextAuth` (`aid=` required; owner = the user, and an
`owner_id=` passed too must match).

- **Reuse one auth object per end user.** Connections are keyed by the auth
  object. ContextAuths sharing the same service-account credentials share the
  JWT login; the CDP exchange is per `xid`.
- **One session serves one owner.** Another owner on a known `session_id`
  raises `ValueError`; the same owner with a new auth (re-sign-in) is fine.
- **The app owns the lifecycle.** `release(auth)` is final — later calls with
  that object raise. `end_session(session_id)` is local cleanup for a finished
  conversation and leaves the auth open. `close()` releases everyone.
- The context-pack catalog is per agent, shared by all users.

## Shape conformance

```python
from agentic_context import ContextSource
assert isinstance(adapter, ContextSource)
```

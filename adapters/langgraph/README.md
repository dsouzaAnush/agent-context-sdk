# agentic-context-langgraph

LangGraph adapter for the [agent-context-sdk](https://github.com/salesforce-misc/agent-context-sdk) SDK.

Provides `LangGraphAdapter` — one instance serves every user. The adapter holds
no credentials: every Beacon call (`run`, `stream`, `ingest`) passes the end
user's auth as `auth=` — a `ContextAuth(..., aid=, xid=)`, an
`ApiKeyAuth(api_key, aid=, xid=)` or a signed-in user's `UserContextAuth`
(`aid=` required). A call without it raises `ValueError`.

- **Snapshot** — `snapshot(sid)` reads the messages of a checkpointed `StateGraph`; send them with `await adapter.ingest(records, ...)`. Implements `ContextSource`.
- **Streaming** — drive `graph.astream_events(version="v3")`, yield each `Record` of the turn in order (user message, tool calls and results, replies), and ingest the whole turn in one POST when it ends. Tool records are always captured; no hook is needed.

Optional observation hooks (`on_session_start`, `on_session_end`, `on_turn_start`, `on_tool_start`, `on_tool_end`, `on_error`) fire during a stream without blocking it; hook exceptions are logged and swallowed.

## Install

```bash
pip install agent-context-sdk
```

## Quick start

```python
import asyncio
from agentic_context import ContextAuth
from agentic_context_langgraph import LangGraphAdapter

async def main():
    # One auth per end user, reused for all of that user's conversations.
    # aid and xid are required; the owner is xid.
    auth = ContextAuth(
        private_key=open("server.key").read(),
        consumer_key="3MVG...",
        subject="you@example.com",
        login_url="login.salesforce.com",
        aid="my-agent",
        xid="user@org.com",
    )
    # The adapter must be entered as an async context manager.
    async with LangGraphAdapter(graph=graph, agent_id="my-agent") as adapter:
        async for r in adapter.stream(inputs, session_id="sid-1", auth=auth):
            ...
        await adapter.release(auth)   # when this user is done (final)

asyncio.run(main())
```

Reuse one auth object per end user (connections are keyed by it). One session
serves one owner: another owner on a known `session_id` raises `ValueError`.
`end_session(session_id)` is local cleanup and leaves the auth open; leaving
the `async with` block closes every connection.

For end-of-session snapshot drains, signed-in users (`auth=` per call), and
full integration guidance — required flow, hook
reference, mode constraints, common pitfalls, verification — see
[`docs/DEVELOPER_GUIDE.md`](../../docs/DEVELOPER_GUIDE.md).

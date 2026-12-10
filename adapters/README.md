# Adapters

One subpackage per agent framework. Each adapter:

- Depends on `agentic_context` core for `Record`, `Capabilities`, `ContextSource`.
- Imports the framework's own SDK as its only other heavy dep.
- Is published as its own optional install — users who only need LangGraph don't pull in `anthropic`, etc.

| Subpackage | Framework | Class |
|---|---|---|
| `agentic_context_langgraph` | LangGraph | LangGraphAdapter |
| `agentic_context_claude` | Claude Agent SDK | ClaudeAdapter |
| `agentic_context_adk` | Google ADK | GoogleAdkAdapter |
| `agentic_context_foundry` | Microsoft Agent Framework | FoundryAdapter |
| `agentic_context_openai` | OpenAI Agents SDK | OpenAIAdapter |
| `agentic_context_semantic_kernel` | Microsoft Semantic Kernel | SemanticKernelAdapter |
| `agentic_context_pydantic_ai` | Pydantic AI | PydanticAIAdapter |
| `agentic_context_bedrock_agents` | Amazon Bedrock Agents | BedrockAgentsAdapter |
| `agentic_context_agentforce` | Agentforce (Agent API) | AgentforceAdapter |
| `agentic_context_heroku` | Heroku Managed Inference and Agents | HerokuAdapter |
| `agentic_context_fin` | Intercom Fin | FinAdapter |

An adapter whose transcript fits Responses API items (user and assistant
text, reasoning, tool calls and results) can subclass
`agentic_context_openai.items_adapter.ItemsAdapterBase`: it converts the
framework's objects to items and inherits per-call auth, owner checks,
lifecycle and record mapping from `OpenAIAdapter`.

## Contract

Every adapter MUST satisfy the `ContextSource` Protocol from `agentic_context.models`:

```python
class ContextSource(Protocol):
    agent_id: str
    capabilities: Capabilities
    def snapshot(self, session_id: str) -> list[Record]: ...
```

Verify with `isinstance(adapter, ContextSource)` — it's `@runtime_checkable`.

## Rules (non-negotiable)

1. **Order is the caller's contract.** Records returned from `snapshot()` MUST be in event order. Downstream consumers depend on it.
2. **`id` must be stable across re-reads.** Same event, same id. It is a local id (logs, callbacks) — not sent, so nothing is deduped on it.
3. **`content` is always a string.** Flatten structured payloads (tool-call args, JSON outputs); put the structured form in `metadata` if it matters.
4. **`metadata` must be JSON-serializable.** No model objects, no datetimes (use isoformat strings), no bytes. Coerce at the boundary.
5. **Don't import the transport.** Adapters never POST. They produce records; user code or `ship()` posts them.
6. **Don't catch errors silently.** If reading framework state fails, raise. The caller decides retry.

## Layout for a new adapter

```
adapters/
└── <framework>/
    ├── pyproject.toml          # name = agentic_context_<framework>
    ├── src/agentic_context_<framework>/
    │   ├── __init__.py         # re-export the adapter class
    │   └── adapter.py          # the ContextSource implementation
    └── tests/
```

The adapter's `pyproject.toml` should list `agent-context-sdk` as a dependency and the framework's SDK as its other runtime dep. Keep optional features (e.g., persistent-tier readers) behind `[project.optional-dependencies]`.

## Streaming

If your framework emits live turn events, expose an `async def stream(inputs, session_id) -> AsyncIterator[Record]` alongside `snapshot()`. Streaming is opt-in per adapter; the core does not require it. One record per turn — never per token.

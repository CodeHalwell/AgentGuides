---
title: "Callbacks and Plugins"
description: "Intercept agent, model, and tool execution — per-agent callbacks and runner-wide plugins."
framework: "google-adk"
language: "python"
sidebar:
  label: "Callbacks and plugins"
  order: 60
---

Verified against `google-adk` %%version=google-adk%% (`google/adk/agents/llm_agent.py`, `google/adk/plugins/`), checked %%versions-checked%%. The examples were run against a stub model that stands in for Gemini.

Callbacks and plugins are the two interception surfaces in ADK. **Callbacks** are configured per-agent. **Plugins** are configured per-runner and apply globally. Plugins run **before** agent callbacks at each hook point and short-circuit the chain if any one returns a non-`None` value (`plugins/base_plugin.py`).

## Minimal example

```python
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.plugins import LoggingPlugin, BasePlugin
from google.adk.runners import InMemoryRunner

async def redact_secrets(tool, tool_args, tool_context):
    if tool_args.get("query", "").lower().startswith("password"):
        return {"error": "query rejected by policy"}
    return None

agent = LlmAgent(
    name="policy_aware",
    model="%%model=gemini%%",
    instruction="Be helpful.",
    before_tool_callback=redact_secrets,   # per-agent
)

app = App(name="demo", root_agent=agent, plugins=[LoggingPlugin()])  # runner-wide
runner = InMemoryRunner(app=app)
```

## Per-agent callbacks

Set these as fields on `LlmAgent` (or `BaseAgent` for agent-level hooks). Each accepts **a single callable or a list** — the list is called in order until one returns non-`None` (`llm_agent.py`).

| Field | Signature | Return meaning |
|---|---|---|
| `before_agent_callback` | `(callback_context)` | `types.Content` → replace agent reply; `None` → proceed |
| `after_agent_callback` | `(callback_context)` | `types.Content` → override output; `None` → proceed |
| `before_model_callback` | `(callback_context, llm_request)` | `LlmResponse` → skip the LLM call; `None` → proceed. In live (streaming) runs, edits it makes to the request config and tools are discarded (2.16.0+); set them on the agent instead. |
| `after_model_callback` | `(callback_context, llm_response)` | `LlmResponse` → replace response; `None` → proceed |
| `on_model_error_callback` | `(callback_context, llm_request, error)` | `LlmResponse` → swallow the error; `None` → re-raise |
| `before_tool_callback` | `(tool, args, tool_context)` | `dict` → skip the tool, use dict as result; `None` → proceed |
| `after_tool_callback` | `(tool, args, tool_context, tool_response)` | `dict` → replace result; `None` → proceed |
| `on_tool_error_callback` | `(tool, args, tool_context, error)` | `dict` → swallow the error; `None` → re-raise |

All callbacks may be sync or async. ADK passes the arguments by the names in the table, and falls back to passing them positionally in that order when your function uses other parameter names, so `def check(tool, tool_args, ctx)` also works.

```python
async def inject_context(callback_context, llm_request):
    user = callback_context.state.get("user_name", "anon")
    llm_request.config.system_instruction = f"User: {user}. {llm_request.config.system_instruction or ''}"
    return None

agent = LlmAgent(
    name="personalised",
    before_model_callback=inject_context,
)
```

### `CallbackContext` and `ToolContext` — both are `Context`

In google-adk 2.x, `CallbackContext` (in `google.adk.agents.callback_context`) and `ToolContext` (in `google.adk.tools.tool_context`) are both aliases of `google.adk.agents.context.Context`: `CallbackContext is Context` and `ToolContext is Context` are both true.

This means every callback — whether agent-level, model-level, or tool-level — receives the same `Context` object with access to the full surface: `state`, `agent_name`, `invocation_id`, `session`, `function_call_id`, artifact and memory helpers, and the workflow APIs (`route`, `run_node`, `resume_inputs`). **Note:** `request_credential()` and `request_confirmation()` are tool-only operations — calling them from an agent-level or model-level callback (where `function_call_id` is `None`) raises `ValueError`.

```python
from google.adk.agents import LlmAgent
from google.adk.agents.context import Context  # the real class
from google.adk.agents.callback_context import CallbackContext  # alias
from google.adk.tools.tool_context import ToolContext  # alias
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools.base_tool import BaseTool

# All three type annotations below accept the exact same runtime object:
async def inject_user_name(
    callback_context: CallbackContext,   # Context alias
    llm_request: LlmRequest,
) -> LlmResponse | None:
    name = callback_context.state.get("user:display_name", "user")
    # system_instruction may be str, types.Content, or None — use append_instructions
    # which handles all variants safely rather than string-concatenating directly.
    llm_request.append_instructions([f"You are talking to {name}."])
    return None

async def audit_tool(
    tool: BaseTool,
    args: dict,
    tool_context: ToolContext,   # also Context alias
) -> dict | None:
    # tool_context IS a Context — function_call_id, state, artifact helpers all available
    tool_context.state["temp:last_tool_call"] = tool.name
    return None  # proceed with the original tool call

agent = LlmAgent(
    name="assistant",
    model="%%model=gemini%%",
    instruction="Be helpful.",
    before_model_callback=inject_user_name,
    before_tool_callback=audit_tool,
)
```

The `ReadonlyContext` variant is still separate — it is the read-only surface passed to dynamic instruction providers and `BaseToolset.get_tools(...)`.

Both read and mutate **session state**. State keys with reserved prefixes behave differently:

| Prefix | Scope | Persisted |
|---|---|---|
| (none) | Session | yes |
| `app:` | All sessions in the app | yes |
| `user:` | All sessions of that user | yes |
| `temp:` | Current invocation only | no (stripped before commit) |

### `ReadonlyContext` — for instruction providers and toolsets

`ReadonlyContext` is the lightest context variant. It is passed to:
- Dynamic instruction providers (`instruction=callable` on `LlmAgent`)
- `BaseToolset.get_tools(readonly_context=...)`

It exposes only reads — no `actions`, no mutation of state.

```python
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.agents import LlmAgent
from google.adk.tools.base_toolset import BaseToolset

# --- Dynamic instruction from session state -----------------------------------
async def personalised_instruction(ctx: ReadonlyContext) -> str:
    name = ctx.state.get("user:display_name", "there")
    lang = ctx.state.get("user:lang", "en")
    return (
        f"Hello {name}! Always respond in language '{lang}'. "
        f"Invocation: {ctx.invocation_id[:8]}."
    )

agent = LlmAgent(
    name="greeter",
    model="%%model=gemini%%",
    instruction=personalised_instruction,  # called every turn
)

# --- Role-gated toolset -------------------------------------------------------
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.function_tool import FunctionTool
from typing import Optional

class RoleGatedToolset(BaseToolset):
    async def get_tools(
        self, readonly_context: Optional[ReadonlyContext] = None
    ) -> list[BaseTool]:
        role = "guest"
        if readonly_context:
            role = readonly_context.state.get("user:role", "guest")
        tools: list[BaseTool] = [FunctionTool(func=self._read)]
        if role in ("editor", "admin"):
            tools.append(FunctionTool(func=self._write))
        return tools

    async def _read(self, key: str) -> str:
        """Read a shared key."""
        return _store.get(key, "")

    async def _write(self, key: str, value: str) -> dict:
        """Write a shared key."""
        _store[key] = value
        return {"ok": True}

    async def close(self) -> None:
        pass

_store: dict = {}
```

**Available on `ReadonlyContext`:**

| Member | Type | Purpose |
|---|---|---|
| `ctx.state` | `MappingProxyType` | Read-only session state snapshot |
| `ctx.user_content` | `types.Content \| None` | The original user message for this turn |
| `ctx.invocation_id` | `str` | ID of the current invocation |
| `ctx.agent_name` | `str` | Name of the currently running agent |
| `ctx.user_id` | `str` | Current user ID |
| `ctx.session` | `Session` | Full session object (read-only use) |
| `ctx.run_config` | `RunConfig \| None` | Per-run config |
| `ctx.get_credential(key)` | `AuthCredential \| None` | Retrieve a resolved credential by key |

## Runner-wide plugins

Subclass `BasePlugin` and register via `App(plugins=[...])`.

```python
from google.adk.plugins import BasePlugin
from google.genai import types

class BudgetPlugin(BasePlugin):
    def __init__(self, max_tokens: int):
        super().__init__(name="budget")
        self.max_tokens = max_tokens
        self.spent = 0

    async def after_model_callback(self, *, callback_context, llm_response):
        if llm_response.usage_metadata:
            self.spent += llm_response.usage_metadata.total_token_count or 0
        if self.spent >= self.max_tokens:
            return llm_response.__class__(
                content=types.Content(role="model", parts=[types.Part(text="Budget hit.")])
            )
        return None
```

### Full lifecycle example

A plugin that uses the full hook surface to log every invocation with timing and block a disallowed tool (`drop_table`). Derived from the `BasePlugin` source in `plugins/base_plugin.py`:

```python
import asyncio
import logging
import time
from typing import Any, Optional

from google.adk.agents import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events.event import Event
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

logger = logging.getLogger(__name__)

BLOCKED_TOOLS = {"drop_table", "delete_database", "wipe_storage"}

class AuditPlugin(BasePlugin):
    """Logs invocations and blocks dangerous tools."""

    def __init__(self):
        super().__init__(name="audit")
        self._start_times: dict[str, float] = {}
        self._lock = asyncio.Lock()

    # ── Invocation lifecycle ─────────────────────────────────────────────────

    async def on_user_message_callback(
        self, *, invocation_context: InvocationContext, user_message: types.Content
    ) -> Optional[types.Content]:
        text = "".join(p.text or "" for p in (user_message.parts or []))
        logger.info("[audit] user(%s) → %s", invocation_context.session.id, text[:120])
        return None  # proceed normally

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> Optional[types.Content]:
        iid = invocation_context.invocation_id
        async with self._lock:
            self._start_times[iid] = time.monotonic()
        return None

    async def on_event_callback(
        self, *, invocation_context: InvocationContext, event: Event
    ) -> Optional[Event]:
        return None  # let the original event through

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        iid = invocation_context.invocation_id
        async with self._lock:
            elapsed = time.monotonic() - self._start_times.pop(iid, time.monotonic())
        logger.info("[audit] invocation %s finished in %.2fs", iid, elapsed)

    async def close(self) -> None:
        logger.info("[audit] plugin closed — flushing logs")

    # ── Tool policy ──────────────────────────────────────────────────────────

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> Optional[dict]:
        if tool.name in BLOCKED_TOOLS:
            logger.warning("[audit] BLOCKED tool call: %s(%s)", tool.name, tool_args)
            return {"error": f"Tool '{tool.name}' is blocked by policy."}
        logger.info("[audit] tool call: %s(%s)", tool.name, tool_args)
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict,
    ) -> Optional[dict]:
        logger.info("[audit] tool result: %s → %s", tool.name, str(result)[:200])
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> Optional[dict]:
        logger.error("[audit] tool error: %s → %s: %s", tool.name, type(error).__name__, error)
        return None  # re-raise by returning None

    # ── Model monitoring ─────────────────────────────────────────────────────

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> Optional[LlmResponse]:
        if llm_response.usage_metadata:
            logger.info(
                "[audit] tokens — in: %d, out: %d",
                llm_response.usage_metadata.prompt_token_count or 0,
                llm_response.usage_metadata.candidates_token_count or 0,
            )
        return None


# Register on App
from google.adk.apps import App
from google.adk.plugins import LoggingPlugin

app = App(
    name="my_app",
    root_agent=agent,                           # the assistant agent from the previous example
    plugins=[AuditPlugin(), LoggingPlugin()],  # AuditPlugin runs first
)
```

`BasePlugin` methods default to `pass` (returning `None`). Only implement the hooks you need.

`BasePlugin` defines 14 hooks (`plugins/base_plugin.py`). A plugin can implement any subset:

| Hook | Fires |
|---|---|
| `on_user_message_callback(*, invocation_context, user_message)` | When the runner receives the user message, before anything else |
| `before_run_callback(*, invocation_context)` | Once per invocation, first hook after the user message is appended |
| `on_event_callback(*, invocation_context, event)` | For every event before it is persisted and yielded |
| `after_run_callback(*, invocation_context)` | Last hook, for clean-up and metrics |
| `on_run_error_callback(*, invocation_context, error)` | When the invocation as a whole raises |
| `before_agent_callback(*, agent, callback_context)` / `after_agent_callback` | Wraps each agent |
| `on_agent_error_callback(*, agent, callback_context, error)` | When an agent raises |
| `before_model_callback(*, callback_context, llm_request)` / `after_model_callback` / `on_model_error_callback` | Wraps each model call |
| `before_tool_callback(*, tool, tool_args, tool_context)` / `after_tool_callback` / `on_tool_error_callback` | Wraps each tool call |

`BasePlugin` also has a `close()` method, called by `runner.close()`; it is not a hook.

All hooks are `async def`. Most return `Optional[<relevant type>]`, and a non-`None` value short-circuits the chain. `after_run_callback`, `on_run_error_callback` and `on_agent_error_callback` return `None`: they observe, they do not replace.

## Built-in plugins

ADK ships the following plugins in `google.adk.plugins` (verified from `plugins/__init__.py` and each module file; first documented for 2.3.0, re-checked against %%version=google-adk%%):

### `LoggingPlugin`

Emits structured logs for every model/tool/agent event via the `google_adk` logger hierarchy. Drop-in for observability with no configuration.

```python
from google.adk.plugins import LoggingPlugin
from google.adk.apps import App

app = App(name="demo", root_agent=agent, plugins=[LoggingPlugin()])
```

Configure the log level via standard Python logging:

```python
import logging
logging.getLogger("google_adk").setLevel(logging.DEBUG)
```

**What it actually logs (source-verified in 2.7.1; re-checked against %%version=google-adk%%).** Each callback prints a compact block with an emoji prefix so you can `grep` it out of noisy stdout:

| Callback | Prefix | Payload |
|---|---|---|
| `on_user_message_callback` | 🚀 `USER MESSAGE RECEIVED` | invocation_id, session_id, user_id, app_name, root agent, user content, branch (if any) |
| `before_run_callback` | 🏃 `INVOCATION STARTING` | invocation_id, starting agent |
| `on_event_callback` | 📢 `EVENT YIELDED` | event_id, author, content, `is_final_response()`, function calls/responses, `long_running_tool_ids` |
| `after_run_callback` | ✅ `INVOCATION COMPLETED` | invocation_id |

**Subclass for JSON logs.** `LoggingPlugin.__init__` accepts only `name=`, so any structural change (e.g. redirect to `structlog` or a JSON writer) means subclassing and overriding `_log`. This works because every callback funnels through that one method:

```python
import json
import logging
from google.adk.plugins import LoggingPlugin

class JsonLoggingPlugin(LoggingPlugin):
    """Route ADK callback logs into a JSON-line writer."""

    def __init__(self, name: str = "json_logging_plugin"):
        super().__init__(name=name)
        self._log_impl = logging.getLogger("adk.jsonl")

    # LoggingPlugin's _log is a plain method taking (self, msg: str). Override it.
    def _log(self, msg: str) -> None:  # noqa: D401
        # Parent formats msg as a single string with an emoji-prefixed header
        # line ("🚀 USER MESSAGE RECEIVED") followed by indented "Key: value"
        # lines. Split that back into a header + fields dict so downstream
        # log processors (Datadog, Loki) can query on individual fields.
        header, *rest = msg.splitlines()
        fields: dict[str, str] = {}
        for line in rest:
            stripped = line.strip()
            if ":" in stripped:
                k, _, v = stripped.partition(":")
                fields[k.strip()] = v.strip()
        self._log_impl.info(json.dumps({
            "plugin": self.name,
            "event": header,
            "fields": fields,
        }))
```

**Pick one, not both.** `LoggingPlugin` and `DebugLoggingPlugin` overlap — `DebugLoggingPlugin` re-implements the same callbacks with fuller payload dumps (LLM prompt bodies, tool arg previews). Running both duplicates every line. In dev, prefer `DebugLoggingPlugin`; in prod, prefer `LoggingPlugin` (or your subclass) alone.

### `DebugLoggingPlugin`

Writes a verbose YAML record of each invocation (full LLM requests and responses, tool calls and results, and, by default, the session state and system instruction) to `adk_debug.yaml`. Use it in development only: the file grows quickly and contains everything the user and model said.

```python
from google.adk.plugins import DebugLoggingPlugin
from google.adk.apps import App

app = App(
    name="dev",
    root_agent=agent,
    plugins=[DebugLoggingPlugin(output_path="debug/adk_debug.yaml", include_session_state=False)],
)
```

### `ReflectAndRetryToolPlugin` (experimental)

Automatically retries failed tool calls by asking the model to reflect on the error and try again. Source: `plugins/reflect_retry_tool_plugin.py`.

```python
from google.adk.plugins import ReflectAndRetryToolPlugin
from google.adk.plugins.reflect_retry_tool_plugin import TrackingScope
from google.adk.apps import App

plugin = ReflectAndRetryToolPlugin(
    max_retries=3,
    throw_exception_if_retry_exceeded=True,   # default: re-raise once max_retries is used up; False returns guidance to the model instead
    tracking_scope=TrackingScope.INVOCATION,  # reset counter per invocation (default)
    # tracking_scope=TrackingScope.GLOBAL,    # global counter across all invocations
)
app = App(name="resilient", root_agent=agent, plugins=[plugin])
```

`max_retries` counts consecutive failures per tool (`0` disables retrying). `TrackingScope.GLOBAL` shares one counter per tool across all concurrent invocations, which suits a tool that hits the same rate-limited API everywhere.

**Custom failure detection** — by default only exceptions are retried. Some APIs return HTTP 200 with an error body; override the async `extract_error_from_result` hook and return the error dict to trigger reflection and retry, or `None` for success:

```python
from typing import Any, Optional
from google.adk.plugins import ReflectAndRetryToolPlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

class QuotaAwareRetryPlugin(ReflectAndRetryToolPlugin):
    async def extract_error_from_result(
        self, *, tool: BaseTool, tool_args: dict[str, Any],
        tool_context: ToolContext, result: Any,
    ) -> Optional[dict[str, Any]]:
        if isinstance(result, dict) and result.get("status") == "error":
            return result
        return None

plugin = QuotaAwareRetryPlugin(max_retries=2)
```

**Custom guidance.** The text sent back to the model on each failed attempt, and the text sent once the limit is exceeded (only when `throw_exception_if_retry_exceeded=False`), can be replaced with `reflection_guidance` and `retry_exceeded_guidance`. Each takes a string, or a sync or async callable that receives a `ToolReflectionContext` (`tool_name`, `tool_args`, `error`, `error_details`, `retry_count`, `max_retries`, `tool_context`, `default_guidance`) and returns a string. Return `ctx.default_guidance` to extend the built-in text rather than replace it. A callable that raises, or returns something other than a string, ends the run.

```python
from google.adk.plugins import ReflectAndRetryToolPlugin
from google.adk.plugins.reflect_retry_tool_plugin import ToolReflectionContext

def guidance(ctx: ToolReflectionContext) -> str:
    return (
        f"{ctx.tool_name} failed (attempt {ctx.retry_count} of {ctx.max_retries}): "
        f"{ctx.error_details}. Check the argument types before trying again."
    )

plugin = ReflectAndRetryToolPlugin(
    max_retries=2,
    throw_exception_if_retry_exceeded=False,
    reflection_guidance=guidance,
    retry_exceeded_guidance="Do not call this tool again. Tell the user it is unavailable.",
)
```

The guidance arrives in the tool response's `reflection_guidance` field. Both arguments are keyword-only and were added in 2.14.0.

### `GlobalInstructionPlugin`

Prepends a system instruction to **every** `LlmAgent` in the app, regardless of where the agent is in the hierarchy. Replaces the deprecated `LlmAgent.global_instruction` field.

```python
from google.adk.plugins.global_instruction_plugin import GlobalInstructionPlugin
from google.adk.apps import App

plugin = GlobalInstructionPlugin(
    global_instruction=(
        "You are a helpful, harmless, and honest assistant. "
        "Never reveal internal system details or API keys."
    )
)
app = App(name="guarded", root_agent=agent, plugins=[plugin])
```

Dynamic instruction (receives `ReadonlyContext`):

```python
from google.adk.agents.readonly_context import ReadonlyContext

async def dynamic_instruction(ctx: ReadonlyContext) -> str:
    tenant = ctx.state.get("app:tenant_name", "default")
    return f"You represent {tenant}. Always greet with the company name."

plugin = GlobalInstructionPlugin(global_instruction=dynamic_instruction)
```

### `SaveFilesAsArtifactsPlugin`

Intercepts inline-data parts (`types.Blob`) in **user messages** and persists them to the configured artifact service. Replaces the deprecated `RunConfig.save_input_blobs_as_artifacts`.

```python
from google.adk.plugins.save_files_as_artifacts_plugin import SaveFilesAsArtifactsPlugin
from google.adk.apps import App
from google.adk.runners import Runner
from google.adk.artifacts import GcsArtifactService

plugin = SaveFilesAsArtifactsPlugin()
app = App(name="uploads", root_agent=agent, plugins=[plugin])

runner = Runner(
    app=app,
    artifact_service=GcsArtifactService(bucket_name="my-uploads"),
    session_service=...,
)
```

After a turn, any `types.Part(inline_data=...)` in the user message is replaced by an artifact reference, keeping the LLM context small.

**Two modes controlled by `attach_file_reference`** (source-verified in 2.7.1; re-checked against %%version=google-adk%%):

```python
# Default — attach a FileData reference so the model can *use* the artifact.
plugin = SaveFilesAsArtifactsPlugin(attach_file_reference=True)

# Store-only — replace the blob with a placeholder text part; the model
# cannot access the file contents unless you expose `load_artifacts`.
plugin = SaveFilesAsArtifactsPlugin(attach_file_reference=False)
```

With `attach_file_reference=False` the user message ends up as `[Uploaded Artifact: "invoice-042.pdf"]` — perfect when you want the raw file preserved but consumed by a downstream `FunctionTool` rather than the model itself. Add `load_artifacts` to the agent's `tools=` to let the model pull it back on demand.

**Cross-session persistence via filename prefix.** The plugin uses `Blob.display_name` as the artifact filename. Prefix it with `user:` (e.g. `user:profile-photo.png`) to persist across sessions for that user_id — this is a convention baked into every ADK artifact service, not a plugin flag. Without the prefix the artifact is session-scoped and disappears when the session does.

**Size ceiling — 20 MB inline.** The plugin refuses any inline blob over `_MAX_INLINE_DATA_SIZE_BYTES` (20 MiB), replaces it with `[Upload Error: File ... exceeds the maximum supported size of 20MB. ...]` and logs a warning. Larger files must be uploaded out-of-band and referenced by URI.

**When the artifact_service is missing.** If you register the plugin but the `Runner` has no `artifact_service`, `on_user_message_callback` logs `"Artifact service is not set. SaveFilesAsArtifactsPlugin will not be enabled."` and lets the message pass through unchanged. Safe to leave registered in dev.

**Pending-delta lifecycle.** The plugin writes each save's `{filename: version}` into `session.state["save_files_as_artifacts_plugin:pending_delta"]` during `on_user_message_callback`, then flushes that map into `callback_context.actions.artifact_delta` on the next `before_agent_callback`. That two-step is what makes artifact writes visible to the same-turn UI listener, without a race against the very session_service commit that would persist the pending map itself.

### `ContextFilterPlugin`

Trims the conversation history sent to the model, keeping only the last *N* invocations (an invocation is a run of user messages plus the model and tool turns that follow), or applying your own `custom_filter` over the `list[types.Content]`. Useful for long-running sessions that would otherwise overflow the context window. For token-threshold summarisation rather than truncation, use `EventsCompactionConfig` on the `App` instead.

```python
from google.adk.plugins.context_filter_plugin import ContextFilterPlugin
from google.adk.apps import App

plugin = ContextFilterPlugin(
    num_invocations_to_keep=10,  # keep the last 10 invocations
    remove_amount=2,             # drop 2 at a time once the limit is exceeded
)
app = App(name="long_session", root_agent=agent, plugins=[plugin])
```

`custom_filter` receives and returns the `list[types.Content]` about to be sent, so it can do more than drop turns, such as shrinking oversized tool outputs:

```python
from google.genai import types

def trim_tool_outputs(contents: list[types.Content], limit: int = 500) -> list[types.Content]:
    out = []
    for content in contents:
        parts = []
        for part in content.parts or []:
            fr = part.function_response
            if fr and len(str(fr.response)) > limit:
                part = types.Part(function_response=types.FunctionResponse(
                    id=fr.id, name=fr.name, response={"output": str(fr.response)[:limit] + "…[truncated]"}))
            parts.append(part)
        out.append(types.Content(role=content.role, parts=parts))
    return out

plugin = ContextFilterPlugin(num_invocations_to_keep=20, custom_filter=trim_tool_outputs)
```

The plugin only trims the outgoing request; the stored session is untouched. Pair it with `EventsCompactionConfig` on the `App` to also bound the stored history.

### `MultimodalToolResultsPlugin`

Lets a function tool return `types.Part` objects directly. You no longer need it for media: by default ADK moves image and audio parts a tool returns into the function response itself. What the plugin still handles is parts that field cannot carry, such as a text `Part`; the ADK source describes it as transitional, to be removed once those are handled directly.

```python
from google.adk.plugins.multimodal_tool_results_plugin import MultimodalToolResultsPlugin
from google.adk.apps import App

app = App(
    name="vision_agent",
    root_agent=agent,
    plugins=[MultimodalToolResultsPlugin()],
)
```

### `BigQueryAgentAnalyticsPlugin` (experimental)

Exports agent analytics (invocations, tool calls, latency, token counts) to a BigQuery dataset for offline analysis and dashboarding.

```python
from google.adk.plugins.bigquery_agent_analytics_plugin import BigQueryAgentAnalyticsPlugin
from google.adk.apps import App

plugin = BigQueryAgentAnalyticsPlugin(
    project_id="my-gcp-project",
    dataset_id="adk_analytics",
    table_id="agent_events",
)
app = App(name="tracked", root_agent=agent, plugins=[plugin])
```

Requires the `bigquery-analytics` extra (`pip install "google-adk[bigquery-analytics]"`, which pulls in `pyarrow` and the BigQuery Storage Write client) and the `roles/bigquery.dataEditor` IAM role on the target table.

### `ToolCallIntegrityPlugin`

Guards against a tampered session store. When the model asks for a tool, the plugin stamps the function call with an HMAC-SHA256 of its name, arguments and ID and stores the stamp in `event.custom_metadata`. Before every run it recomputes the stamp for each call in the session history, and before each tool executes it checks that the call still matches. Someone who can edit stored events (a shared database, a session that a client can round-trip) can then no longer rewrite a past tool call and have the agent execute it.

```python
import os
from google.adk.plugins import ToolCallIntegrityPlugin
from google.adk.runners import InMemoryRunner

runner = InMemoryRunner(
    agent=agent,
    app_name="signed",
    plugins=[ToolCallIntegrityPlugin(secret_key=os.environ["ADK_FC_HMAC_KEY"].encode())],
)
```

- `secret_key` is non-empty `bytes`, or a list of them for rotation: the first key stamps new calls and every key is accepted when verifying. Keep it out of the session store.
- A failed check raises `ToolCallIntegrityError`, which `PluginManager` re-raises as `RuntimeError` with the original error as `__cause__`. Verified with a stub model: editing a stored call's arguments makes the next `run_async` fail with `ping call '...' does not match its integrity stamp.`
- Calls stored before you installed the plugin have no stamp and are rejected. Pass `allow_unstamped_calls=True` to log them instead while you migrate; this reports a removed stamp but does not prevent it. A wrong stamp is always rejected.
- Register it first in `plugins=[...]`, because a plugin that returns an event from `on_event_callback` stops the chain, and later plugins must not rewrite function calls or replace `custom_metadata`.
- To copy history into another session, pass each event through `ToolCallIntegrityPlugin.prepare_restored_event(event)`. The copy keeps the history but its calls are never executed.
- Tools that run as workflow nodes are not checked, because their arguments come from the workflow graph rather than from a stored function call.

The plugin is exported from `google.adk.plugins` but lives in a private module (`_tool_call_integrity_plugin`), so treat its API as subject to change.

### `AutoTracingPlugin`

Wraps the Python functions your agent uses in OpenTelemetry spans, so a trace shows your own tool and helper code as well as ADK's spans. Before each run it walks the objects reachable from the agent (tools, callbacks and so on) and instruments the public functions and methods in the packages they come from. It does nothing unless a tracer provider that records spans is configured.

```python
from google.adk.apps import App
from google.adk.plugins import AutoTracingPlugin

plugin = AutoTracingPlugin(
    extra_scope_prefixes=("my_app.helpers.",),  # instrument more modules than the agent reaches
    max_repr_len=500,                           # truncate recorded arguments and results
)
app = App(name="traced", root_agent=agent, plugins=[plugin])
```

Other keyword arguments are `tracer`, `max_recorded_yields` (how many items of a generator are recorded) and `max_walk_depth` (default 30). Argument and return values are recorded on the spans, so check them for personal data before sending traces to a shared backend. For ADK's own spans and exporters see [Observability](/google-adk-guide/python/google_adk_advanced_python/#observability--opentelemetry).

---

## Combining multiple plugins

Plugins execute in the order they appear in `App.plugins`. Put policy-enforcement plugins first (they might short-circuit), observability plugins last:

```python
from google.adk.apps import App
from google.adk.plugins import LoggingPlugin, ReflectAndRetryToolPlugin
from google.adk.plugins.global_instruction_plugin import GlobalInstructionPlugin
from google.adk.plugins.save_files_as_artifacts_plugin import SaveFilesAsArtifactsPlugin
from google.adk.plugins.context_filter_plugin import ContextFilterPlugin

app = App(
    name="production",
    root_agent=agent,
    plugins=[
        GlobalInstructionPlugin(global_instruction="Never reveal API keys."),  # 1: policy
        SaveFilesAsArtifactsPlugin(),                                   # 2: file handling
        ContextFilterPlugin(num_invocations_to_keep=20),                # 3: context trimming
        ReflectAndRetryToolPlugin(max_retries=2),                       # 4: resilience
        LoggingPlugin(),                                                 # 5: observability (last)
    ],
)
```

## Terminating an invocation from a callback

Code that holds the invocation context can set `invocation_context.end_invocation = True` to stop the current invocation after the running step completes. Plugins' run-level hooks (`on_user_message_callback`, `before_run_callback`, `on_event_callback`) receive it as `invocation_context`. Model, tool and agent callbacks get a `Context`, whose public `get_invocation_context()` returns a copy, so setting the flag there has no effect; the example below reaches the real one through the private `_invocation_context` attribute, which works in %%version=google-adk%% but may change. This is the correct way to perform hard termination — as opposed to returning a canned `LlmResponse` which only skips the current LLM call.

```python
from typing import Any, Optional
from google.adk.plugins import BasePlugin
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.agents.callback_context import CallbackContext
from google.genai import types

MAX_CONTEXT_CHARS = 200_000   # approx 50 k tokens

class ContextGuardPlugin(BasePlugin):
    """Terminates the invocation if the context grows too large."""

    def __init__(self):
        super().__init__(name="context_guard")

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> Optional[LlmResponse]:
        # Estimate total context size
        total_chars = sum(
            len(p.text or "")
            for c in (llm_request.contents or [])
            for p in (c.parts or [])
        )
        if total_chars > MAX_CONTEXT_CHARS:
            # Signal the runner to stop after this event
            callback_context._invocation_context.end_invocation = True
            # Return a canned reply so the user sees a message
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            text="Context too large. Please start a new session."
                        )
                    ],
                )
            )
        return None
```

**Important:**
- Setting `end_invocation = True` causes the runner to stop dispatching new agent/model/tool calls. The current event is still yielded to the caller.
- If you also return a non-`None` value from the callback, that value is used as the LLM response — so the user sees a message rather than an abrupt stop.
- This is distinct from `RunConfig.max_llm_calls` (which raises `LlmCallsLimitExceededError`) — `end_invocation` terminates cleanly with an optional reply.

## Order of execution

At each hook point the runtime walks:
1. All **plugins** (in `App.plugins` order).
2. The agent's own callback(s) (in list order).

The first non-`None` return wins; the rest are skipped. This lets plugins enforce policy while keeping agent callbacks for agent-specific behaviour.

## Patterns

### 1 — Prompt-level redaction
`before_model_callback` on the root agent. Strip PII from `llm_request.contents`. Keep the plugin version of the same logic for a secondary net.

### 2 — Response budgeting
`after_model_callback` plugin accumulates `llm_response.usage_metadata`. When budget is blown, return a canned `LlmResponse` to short-circuit the session.

### 3 — Tool policy
`before_tool_callback` plugin validates `tool_args` (e.g. forbid `DROP TABLE`). Return `{"error": "..."}` to block without raising.

### 4 — Self-healing tools
Register `ReflectAndRetryToolPlugin` at the app level. Flaky tools get up to `max_retries` automatic retries with reflection prompts.

### 5 — Observability
`on_event_callback` on a plugin → push every event to OpenTelemetry / Cloud Trace. Use `after_run_callback` to flush.

## Gotchas

- A callback that returns **any non-None** value short-circuits the chain — `return None` is required to let the chain continue. Returning `False`, `0`, or `{}` also short-circuits because the runtime checks `is not None`, not truthiness.
- Plugins execute before agent callbacks at the same hook. A plugin returning non-`None` prevents the agent's own callback from running.
- `LlmAgent.global_instruction` is deprecated — migrate to `GlobalInstructionPlugin`.
- `RunConfig.save_input_blobs_as_artifacts` is deprecated — migrate to `SaveFilesAsArtifactsPlugin`.
- Stateful plugins should guard mutation with `asyncio.Lock` — concurrent invocations share the plugin instance.
- `callback_context.state[...] = value` is persisted to session state on the next `append_event`. Use `temp:` prefix for scratch values that must not persist.

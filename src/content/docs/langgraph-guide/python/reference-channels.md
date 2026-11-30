---
title: "Channels — API reference"
description: "The six channel types underlying LangGraph state: LastValue, BinaryOperatorAggregate, Topic, EphemeralValue, NamedBarrierValue, and AnyValue — how each is declared with Annotated[], what happens on concurrent writes, and when to pick each."
framework: "langgraph"
language: "python"
sidebar:
  label: "Ref · Channels"
  order: 37
---

Verified against **`langgraph==%%version=langgraph%%`** (module: `langgraph.channels`).

Every key in a `StateGraph` state schema is backed by a **channel**. Channels define how values are stored and how concurrent writes within the same super-step are resolved. Most users interact with channels only through `Annotated[type, reducer]` syntax; this page documents what those annotations actually create, their semantics under parallel execution, and when to choose each one.

## Minimal runnable example

```python
import operator
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.channels import Topic


class State(TypedDict):
    # BinaryOperatorAggregate: accumulate a running sum across parallel writers
    total: Annotated[int, operator.add]
    # Topic: collect all writes in a step into a list
    events: Annotated[list[str], Topic(str)]


def node_a(state: State) -> dict:
    return {"total": 10, "events": "node_a ran"}


def node_b(state: State) -> dict:
    return {"total": 5, "events": "node_b ran"}


# Run a and b in parallel
builder = StateGraph(State)
builder.add_node("a", node_a)
builder.add_node("b", node_b)
builder.add_edge(START, "a")
builder.add_edge(START, "b")
builder.add_edge(["a", "b"], END)

graph = builder.compile()
result = graph.invoke({"total": 0, "events": []})
print(result["total"])   # 15  (10 + 5, applied in order)
print(result["events"])  # ['node_a ran', 'node_b ran']
```

> `LastValue` (the default channel for plain, unannotated keys) rejects concurrent writes with `InvalidUpdateError`. If both `node_a` and `node_b` wrote to an unannotated `status: str` key, the graph would crash. Use `BinaryOperatorAggregate` or `Topic` for channels that parallel nodes all write to.

## Imports at a glance

| Channel | Import path | `Annotated` shorthand |
|---|---|---|
| `LastValue` | `langgraph.channels.last_value` | `T` (no annotation) |
| `BinaryOperatorAggregate` | `langgraph.channels.binop` | `Annotated[T, operator_fn]` |
| `Topic` | `langgraph.channels.topic` | `Annotated[list[T], Topic(T)]` |
| `EphemeralValue` | `langgraph.channels.ephemeral_value` | `Annotated[T, EphemeralValue(T)]` |
| `NamedBarrierValue` | `langgraph.channels.named_barrier_value` | `Annotated[None, NamedBarrierValue(str, names={...})]` |
| `AnyValue` | `langgraph.channels.any_value` | `Annotated[T, AnyValue(T)]` |
| `UntrackedValue` | `langgraph.channels.untracked_value` | `Annotated[T, UntrackedValue(T)]` |
| `DeltaChannel` (beta) | `langgraph.channels.delta` | `Annotated[T, DeltaChannel(reducer)]` |
| `LastValueAfterFinish` | `langgraph.channels.last_value` | used internally |
| `NamedBarrierValueAfterFinish` | `langgraph.channels.named_barrier_value` | used internally |

All of these are also accessible via `langgraph.channels` (top-level re-export).

## Channel comparison

| Channel | Concurrent writes | Cleared after step | Checkpointed | Use case |
|---|---|---|---|---|
| `LastValue` | Error — at most one write per super-step | No | ✅ Yes | Normal scalar/message state |
| `BinaryOperatorAggregate` | Allowed — applied in arrival order | No | ✅ Yes | Running counters, message lists |
| `Topic` | Allowed — all collected into a list | Yes (`accumulate=False`) | ✅ Yes | Fan-in event buffers |
| `EphemeralValue` | Error (`guard=True`) or last wins (`guard=False`) | Yes — cleared if not written to | ✅ Yes | One-step trigger signals |
| `NamedBarrierValue` | Required — must see every named write | After consumed | ✅ Yes | N-source fan-in barriers |
| `AnyValue` | Allowed — takes the last value | No | ✅ Yes | Parallel-safe shared flags |
| `UntrackedValue` | Error (`guard=True`) or last wins (`guard=False`) | No | ❌ No | Computed values, secrets, large blobs |
| `DeltaChannel` (beta) | Allowed — the whole batch goes to the reducer | No | Sentinel plus periodic snapshots | Large, append-heavy values (long logs, message lists) |

---

## `LastValue`

```python
from langgraph.channels.last_value import LastValue
```

The default channel for every state key that has no `Annotated` wrapper. Stores exactly one value and raises `InvalidUpdateError` if two nodes write to the same key in the same super-step.

```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END


class S(TypedDict):
    value: str   # LastValue — one write per step only


def step(state: S) -> dict:
    return {"value": "hello"}


graph = StateGraph(S).add_node("step", step).add_edge(START, "step").add_edge("step", END).compile()
print(graph.invoke({"value": ""}))  # {'value': 'hello'}
```

**When two parallel nodes both write to a `LastValue` channel in one super-step, the graph raises immediately.** This is intentional — it forces the author to pick an explicit merge strategy (a reducer or a barrier) rather than silently losing writes.

```python
# This raises InvalidUpdateError at runtime:
class Bad(TypedDict):
    x: int  # LastValue, no reducer

def node_a(state): return {"x": 1}
def node_b(state): return {"x": 2}

builder = StateGraph(Bad)
builder.add_node("a", node_a)     # nodes must exist before edges refer to them
builder.add_node("b", node_b)
builder.add_edge(START, "a")
builder.add_edge(START, "b")
builder.add_edge(["a", "b"], END)
graph = builder.compile()
# graph.invoke({"x": 0}) → InvalidUpdateError: At key 'x': Can receive only one value per step.
```

---

## `BinaryOperatorAggregate`

```python
from langgraph.channels.binop import BinaryOperatorAggregate
```

Created whenever you write `Annotated[T, fn]` where `fn` is any callable `(current: T, update: T) -> T`. The standard library `operator` module provides the common cases.

```python
import operator
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class State(TypedDict):
    # Integer counter — each write adds to the running total
    hits: Annotated[int, operator.add]

    # String log — each write concatenates
    log: Annotated[str, lambda a, b: a + "\n" + b if a else b]

    # Chat messages — merge by id (add_messages is a BinaryOperatorAggregate internally)
    messages: Annotated[list[AnyMessage], add_messages]
```

Multiple concurrent writes in the same super-step all apply in order:

```python
def worker_a(state): return {"hits": 3}
def worker_b(state): return {"hits": 5}
# After both run in parallel: hits = 0 + 3 + 5 = 8
```

The initial value for `BinaryOperatorAggregate` is the zero value of the declared type (`0` for `int`, `""` for `str`, `[]` for `list`, etc.). For types whose zero value is not constructable, the channel starts as `MISSING` and the first write sets it directly.

### `Overwrite` — bypassing the reducer for a single write

`Overwrite` (from `langgraph.types`) lets one write **replace** the accumulated value rather than being merged through the reducer. This is useful when you need to reset a counter or clear an accumulated list mid-run.

```python
import operator
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Overwrite


class State(TypedDict):
    hits: Annotated[int, operator.add]     # accumulates on every write
    log: Annotated[list[str], operator.add]


def accumulate(state: State) -> dict:
    return {"hits": 1, "log": ["event"]}


def reset(state: State) -> dict:
    # Overwrite bypasses operator.add and replaces the value outright
    return {
        "hits": Overwrite(value=0),
        "log": Overwrite(value=[]),
    }


builder = StateGraph(State)
builder.add_node("accumulate", accumulate)
builder.add_node("reset", reset)
builder.add_edge(START, "accumulate")
builder.add_edge("accumulate", "reset")
builder.add_edge("reset", END)

graph = builder.compile()
result = graph.invoke({"hits": 5, "log": ["old_event"]})
print(result["hits"])   # 0  — reset by Overwrite, not 6
print(result["log"])    # []  — replaced, not appended
```

`Overwrite` also works in JSON-serialised form when crossing an API boundary (for example, the Agent Server API):

```python
# These three forms are all equivalent; LangGraph recognises all of them:
{"hits": Overwrite(value=0)}                     # typed dataclass
{"hits": {"__overwrite__": 0}}                   # sentinel-key dict
{"hits": {"value": 0, "type": "__overwrite__"}}  # JSON-serialized form
```

Only **one** `Overwrite` per channel per super-step is allowed; a second raises `InvalidUpdateError`.

### `add_messages` reducer

`add_messages` from `langgraph.graph.message` is the canonical message-list reducer. It merges by message `id`: messages with the same `id` overwrite the older version; new-id messages append.

```python
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages, REMOVE_ALL_MESSAGES
from langchain_core.messages import RemoveMessage


class Chat(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


# Remove a specific message by id
def prune(state: Chat) -> dict:
    return {"messages": [RemoveMessage(id=state["messages"][0].id)]}

# Wipe the entire history at once
def reset(state: Chat) -> dict:
    return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)]}
```

---

## `Topic`

```python
from langgraph.channels.topic import Topic
```

A fan-in channel that collects **all** values written to it in one super-step into a list, rather than erroring on concurrent writes. After the step completes, the list is cleared (unless `accumulate=True`).

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.channels import Topic


class State(TypedDict):
    # Collect every event written by any node this step
    events: Annotated[list[str], Topic(str)]
    # Accumulate events across ALL steps (unbounded growth — use carefully)
    all_events: Annotated[list[str], Topic(str, accumulate=True)]
```

Each node can write a single value or a list of values to a `Topic` channel:

```python
def node_a(state): return {"events": "a_finished"}           # single value
def node_b(state): return {"events": ["b_result", "b_warn"]} # list of values
# After both run: state["events"] == ["a_finished", "b_result", "b_warn"]
```

The `accumulate` parameter:

- `accumulate=False` (default) — the list is reset to `[]` at the start of each super-step before new writes are applied. Use this for per-step event buffers.
- `accumulate=True` — values are appended across all steps. The list grows indefinitely unless you explicitly reset it with `Overwrite([])`.

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.channels import Topic
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send


class Pipeline(TypedDict):
    items: list[str]
    results: Annotated[list[str], Topic(str)]   # cleared each step; collects all writes


def process(state: dict) -> dict:
    # Each parallel worker writes one result; Topic collects them all
    return {"results": f"processed:{state['item']}"}


builder = StateGraph(Pipeline)
builder.add_node("process", process)
# Fan out directly from START: one Send per item, all run in parallel
builder.add_conditional_edges(
    START,
    lambda s: [Send("process", {"item": item, "results": []}) for item in s["items"]],
)
builder.add_edge("process", END)

graph = builder.compile()
result = graph.invoke({"items": ["a", "b", "c"], "results": []})
print(result["results"])  # ['processed:a', 'processed:b', 'processed:c']
```

---

## `EphemeralValue`

```python
from langgraph.channels.ephemeral_value import EphemeralValue
```

Stores the value written to it in the **previous** step, then clears itself at the start of the next step if no new write arrives. Use it for one-shot trigger signals that should only be visible for a single step.

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.channels import EphemeralValue


class State(TypedDict):
    data: str
    # trigger is set by one node and visible to the next node only
    trigger: Annotated[str | None, EphemeralValue(str)]
```

Full constructor signature:

```text
EphemeralValue(typ: Any, guard: bool = True)
```

- `guard=True` (default) — raises `InvalidUpdateError` if two nodes write to the channel in the same super-step.
- `guard=False` — silently takes the last write when multiple nodes write concurrently.

```python
from langgraph.graph import StateGraph, START, END
from langgraph.channels import EphemeralValue
from typing import Annotated
from typing_extensions import TypedDict


class S(TypedDict):
    msg: str
    flag: Annotated[bool | None, EphemeralValue(bool)]


def setter(state: S) -> dict:
    # Sets flag; it will be visible to downstream nodes this step
    return {"flag": True, "msg": "set"}


def reader(state: S) -> dict:
    # flag is True here (written by setter in the previous step)
    print("flag:", state.get("flag"))
    return {}


def clearer_check(state: S) -> dict:
    # The channel was cleared because nothing wrote to it in the last step,
    # so the key is absent from state: use .get(), not state["flag"].
    print("flag after clear:", state.get("flag"))
    return {}


builder = StateGraph(S)
builder.add_node("setter", setter)
builder.add_node("reader", reader)
builder.add_node("check", clearer_check)
builder.add_edge(START, "setter")
builder.add_edge("setter", "reader")
builder.add_edge("reader", "check")
builder.add_edge("check", END)

graph = builder.compile()
graph.invoke({"msg": ""})
# Prints:
#   flag: True
#   flag after clear: None
```

---

## `NamedBarrierValue`

```python
from langgraph.channels.named_barrier_value import NamedBarrierValue
```

A synchronization channel that becomes **available** only after every string in a predefined `names` set has been written to it at least once; until then `get()` raises `EmptyChannelError`. After it is consumed, the `seen` set resets, so it works as a reusable barrier.

This is the channel `StateGraph` creates for you when you write `add_edge(["a", "b"], "c")`: the barrier decides when `c` is triggered. Declared as a **state key**, it does not schedule anything. Nodes still run when their edges say so, the key reads as `None`, and the only effect is that writes are checked against `names`. Use `add_edge([...], target)` for fan-in; declare the channel yourself only if you want that validation.

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.channels import NamedBarrierValue


class Pipeline(TypedDict):
    # This channel becomes available only once BOTH "fetch" and "validate" have written to it
    ready: Annotated[None, NamedBarrierValue(str, names={"fetch", "validate"})]
    data: str
    valid: bool
```

Writing to a `NamedBarrierValue` channel:

```python
def fetch(state): return {"ready": "fetch", "data": "raw_data"}
def validate(state): return {"ready": "validate", "valid": True}

# Each writer sends its own name. A token not in `names` raises
# InvalidUpdateError: At key 'ready': Value ... not in {...}
```

Any write that is not in `names` raises `InvalidUpdateError` immediately.

Full constructor:

```text
NamedBarrierValue(typ: type[str], names: set[str])
```

- `typ` — the element type. In practice always `str` (the token strings each writer sends).
- `names` — the complete set of expected writers. Every element in this set must be written before `get()` returns.

```python
from langgraph.graph import StateGraph, START, END
from langgraph.channels import NamedBarrierValue
from typing import Annotated
from typing_extensions import TypedDict


class S(TypedDict):
    result_a: str
    result_b: str
    # Barrier: wait for both workers before the combiner runs
    done: Annotated[None, NamedBarrierValue(str, names={"worker_a", "worker_b"})]


def worker_a(state: S) -> dict:
    return {"result_a": "from_a", "done": "worker_a"}


def worker_b(state: S) -> dict:
    return {"result_b": "from_b", "done": "worker_b"}


def combiner(state: S) -> dict:
    # The barrier edge below is what makes this wait for both workers;
    # the "done" key only validates the tokens (it reads as None here).
    print("Both done:", state["result_a"], state["result_b"])
    return {}


builder = StateGraph(S)
builder.add_node("worker_a", worker_a)
builder.add_node("worker_b", worker_b)
builder.add_node("combiner", combiner)
builder.add_edge(START, "worker_a")
builder.add_edge(START, "worker_b")
# The barrier edge (an internal NamedBarrierValue) gates the combiner
builder.add_edge(["worker_a", "worker_b"], "combiner")
builder.add_edge("combiner", END)

graph = builder.compile()
# Do not seed the barrier key in the input: None is not one of the expected names.
graph.invoke({"result_a": "", "result_b": ""})   # Both done: from_a from_b
```

---

## `DeltaChannel` (beta)

```python
class DeltaChannel(BaseChannel):
    def __init__(
        self,
        reducer: Callable[[Any, Sequence[Any]], Any],
        typ: type | None = None,          # inferred from the Annotated type
        *,
        snapshot_frequency: int = 100,
    ) -> None: ...
```

A reducer channel built for values that grow large while each step adds only a little. Instead of writing the full accumulated value into every checkpoint blob, it stores a sentinel and rebuilds the value by replaying ancestor writes through the reducer. This makes checkpoints much smaller for long event logs or message histories. It is beta: the API and on-disk format may change, though existing threads stay readable.

Two things differ from `BinaryOperatorAggregate`:

- The reducer receives the current value and the **whole batch** of writes for the step (`reducer(state, writes)`), not one write at a time.
- The reducer must be **batching-invariant**, so that replay can fold writes in larger batches: `reducer(reducer(s, xs), ys) == reducer(s, xs + ys)`.

To bound replay depth, a full snapshot blob is written every `snapshot_frequency` updates, or after `DELTA_MAX_SUPERSTEPS_SINCE_SNAPSHOT` supersteps (default 5000, env `LANGGRAPH_DELTA_MAX_SUPERSTEPS_SINCE_SNAPSHOT`). The default is 100 (it was 1000 before 1.2.18). Lower `snapshot_frequency` for high-write channels to keep replay short. `Overwrite(...)` works as it does on `BinaryOperatorAggregate`: it becomes the new base, and later writes fold on top of it.

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.channels import DeltaChannel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END


def append(state: list[str], writes: list[str]) -> list[str]:
    return state + list(writes)        # batching-invariant


class State(TypedDict):
    log: Annotated[list[str], DeltaChannel(append, snapshot_frequency=50)]
    step: int


def worker(state: State) -> dict:
    return {"log": f"step-{state['step']}-ran", "step": state["step"] + 1}


graph = (
    StateGraph(State)
    .add_node("worker", worker)
    .add_edge(START, "worker")
    .add_edge("worker", END)
    .compile(checkpointer=InMemorySaver())
)
cfg = {"configurable": {"thread_id": "delta-demo"}}

r = graph.invoke({"step": 0}, cfg)
r = graph.invoke({"step": r["step"]}, cfg)
print(r["log"])   # ['step-0-ran', 'step-1-ran'] — rebuilt from the stored writes
```

### Message histories on `DeltaChannel`

`langgraph.graph.message` ships a batch reducer, `_messages_delta_reducer`, for message lists. It is underscore-prefixed and documented as experimental, so treat it as unstable. It handles the same cases as `add_messages` that matter for long histories: de-duplication by id, `RemoveMessage` for one id, and `RemoveMessage(id=REMOVE_ALL_MESSAGES)` to reset (only writes after the reset are kept). It also coerces dicts, strings and tuples to message objects. It does not replicate everything: a `RemoveMessage` with an unknown id is ignored rather than raising, and messages without an id are not given one. From langgraph 1.2.24 it handles `REMOVE_ALL_MESSAGES` inside a batch correctly and tolerates a `None` checkpoint value in `DeltaChannel`.

```python
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.channels import DeltaChannel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import _messages_delta_reducer


class State(TypedDict):
    messages: Annotated[list, DeltaChannel(_messages_delta_reducer)]


def reply(state: State) -> dict:
    return {"messages": [AIMessage("hi", id="a1")]}


def trim(state: State) -> dict:
    return {"messages": [RemoveMessage(id="h1")]}


graph = (
    StateGraph(State)
    .add_node("reply", reply)
    .add_node("trim", trim)
    .add_edge(START, "reply")
    .add_edge("reply", "trim")
    .add_edge("trim", END)
    .compile(checkpointer=InMemorySaver())
)
cfg = {"configurable": {"thread_id": "delta-messages"}}
r = graph.invoke({"messages": [HumanMessage("hello", id="h1")]}, cfg)
print([m.id for m in r["messages"]])   # ['a1']
r = graph.invoke({"messages": [{"role": "user", "content": "again", "id": "h2"}]}, cfg)
print([m.id for m in r["messages"]])   # ['a1', 'h2']
```

Give every message an id when you use this reducer, since nothing assigns one. Prefer `MessagesState` unless checkpoint size is a measured problem.

For a numeric counter or a short list, `BinaryOperatorAggregate` is lighter. `DeltaChannel.from_checkpoint` also accepts a plain value, so you can switch an existing `BinaryOperatorAggregate` field over without losing thread state.

---

## `LastValueAfterFinish` and `NamedBarrierValueAfterFinish`

Two-phase variants that add an explicit "release" step. The runtime uses them for deferred nodes (`add_node(defer=True)`) and barrier edges into them. You rarely declare them yourself, but they help when reading channel dumps:

- **`LastValueAfterFinish(typ)`** accepts writes like `LastValue`, but `is_available()` stays `False` until `finish()` is called. `get()` doesn't clear the value; `consume()` clears both the value and the finished flag. It checkpoints as a `(value, finished)` tuple.
- **`NamedBarrierValueAfterFinish(typ, names)`** waits for every name in `names`, like `NamedBarrierValue`, and then additionally waits for `finish()`. `finish()` returns `True` only when all names have been seen. `consume()` resets it for the next round.

```python
from langgraph.channels import NamedBarrierValue, NamedBarrierValueAfterFinish

nv = NamedBarrierValue(str, {"a", "b"})
nv.update(["a"]); nv.update(["b"])
print(nv.is_available())   # True — opens as soon as every name is seen

bv = NamedBarrierValueAfterFinish(str, {"a", "b"})
bv.update(["a"]); bv.update(["b"])
print(bv.is_available())   # False — all seen, but not finished
print(bv.finish())         # True
print(bv.is_available())   # True
bv.consume()
print(bv.is_available())   # False — reset for the next cycle
```

---

## `AnyValue`

```python
from langgraph.channels.any_value import AnyValue
```

Like `LastValue`, but accepts multiple concurrent writes without raising. When two or more nodes write in the same super-step, the last write wins. The channel assumes all concurrent writers produce the same value — if they differ, the result is non-deterministic (last write depending on execution order).

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.channels import AnyValue


class State(TypedDict):
    # All parallel workers write the same config flag; AnyValue avoids the concurrent-write error
    debug_mode: Annotated[bool, AnyValue(bool)]
    result: str
```

Usage:

```python
def node_a(state): return {"debug_mode": True, "result": "from_a"}
def node_b(state): return {"debug_mode": True, "result": "from_b"}
# Both write True to debug_mode — no error; result uses LastValue semantics and would error
```

`AnyValue` is appropriate for:
- Global flags that all nodes in a parallel fan-out write identically (e.g., a run-level `debug` or `dry_run` boolean).
- Computed properties derived from input that any node could reconstruct.

It is **not** appropriate when parallel nodes may write different values — use a reducer (`BinaryOperatorAggregate`) or a barrier (`NamedBarrierValue`) instead.

---

## Using channels without `StateGraph`: `Pregel` and `NodeBuilder`

`StateGraph` compiles down to a `Pregel` object: named nodes that subscribe to channels and write to channels. You can build one directly from `langgraph.pregel` when you want to control the channels yourself. Each node is a `NodeBuilder`; the chain below is the whole API you need for most cases:

| Method | Purpose |
|---|---|
| `subscribe_only(channel)` | Trigger on one channel and pass its value to the node as the input |
| `subscribe_to(*channels, read=True)` | Trigger on several channels; the input is a dict keyed by channel name (`read=False` triggers without reading) |
| `read_from(*channels)` | Read extra channels without being triggered by them |
| `do(fn)` | Add a step; chain several to compose them |
| `write_to(*channels)` | Write the result to channels (a bare name writes the node's return value) |
| `add_retry_policies(...)`, `add_cache_policy(...)`, `set_timeout(...)` | Per-node policies, as for `add_node` |

```python
from langgraph.channels import LastValue, Topic
from langgraph.pregel import NodeBuilder, Pregel

a = NodeBuilder().subscribe_only("q").do(lambda q: f"A:{q}").write_to("answers")
b = NodeBuilder().subscribe_only("q").do(lambda q: f"B:{q}").write_to("answers")
merge = NodeBuilder().subscribe_only("answers").do(sorted).write_to("final")

app = Pregel(
    nodes={"a": a, "b": b, "merge": merge},
    channels={"q": LastValue(str), "answers": Topic(str), "final": LastValue(list)},
    input_channels="q",
    output_channels="final",
)
print(app.invoke("hi"))   # ['A:hi', 'B:hi']
```

`a` and `b` run in the same superstep and both write to the `Topic`; `merge` runs in the next one and sees the collected list. The result is an ordinary compiled graph, so `checkpointer=`, `stream_mode`, `get_state` and `get_graph()` work as usual. Reach for this only when `StateGraph` cannot express what you need; the reducers and `Send` fan-out cover most such cases.

## Patterns

### 1. `operator.add` accumulator

Accumulate a list of results from parallel workers:

```python
import operator
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send


class State(TypedDict):
    items: list[str]
    scores: Annotated[list[float], operator.add]  # BinaryOperatorAggregate


def dispatch(state: State) -> list[Send]:
    return [Send("score", {"item": item}) for item in state["items"]]


def score(state: dict) -> dict:
    # Each parallel invocation appends its score list via operator.add
    return {"scores": [len(state["item"]) / 10.0]}


builder = StateGraph(State)
builder.add_node("dispatch", lambda s: {})   # no-op; conditional edge does the fan-out
builder.add_node("score", score)
builder.add_conditional_edges("dispatch", dispatch)
builder.add_edge(START, "dispatch")
builder.add_edge("score", END)

graph = builder.compile()
result = graph.invoke({"items": ["hello", "world", "!"], "scores": []})
print(result["scores"])   # [0.5, 0.5, 0.1]
```

### 2. `Topic` as a fan-in event buffer

Collect structured events from parallel workers into one list for downstream processing:

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.channels import Topic
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send


class State(TypedDict):
    urls: list[str]
    events: Annotated[list[dict], Topic(dict)]


def crawl(state: dict) -> dict:
    url = state["url"]
    # Emit a structured event; Topic collects all of them
    return {"events": {"url": url, "status": "ok", "length": len(url)}}


def summarize(state: State) -> dict:
    print(f"Crawled {len(state['events'])} pages")
    return {}


builder = StateGraph(State)
builder.add_node("crawl", crawl)
builder.add_node("summarize", summarize)
# All Send-spawned crawl tasks run in the same superstep, so a plain edge
# from "crawl" makes summarize run once, after every crawl task has finished.
# (Older releases had a `then=` argument on add_conditional_edges; it no longer exists.)
builder.add_conditional_edges(
    START,
    lambda s: [Send("crawl", {"url": u, "events": []}) for u in s["urls"]],
    ["crawl"],
)
builder.add_edge("crawl", "summarize")
builder.add_edge("summarize", END)

graph = builder.compile()
graph.invoke({"urls": ["http://a.com", "http://b.com"], "events": []})
```

### 3. `EphemeralValue` as a one-step trigger

Use an ephemeral channel to pass a signal from one node to the next without polluting permanent state:

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.channels import EphemeralValue
from langgraph.graph import StateGraph, START, END


class S(TypedDict):
    doc: str
    # Signal: set by "fetch", consumed by "process", gone by "save"
    doc_ready: Annotated[bool | None, EphemeralValue(bool)]


def fetch(state: S) -> dict:
    return {"doc": "raw content", "doc_ready": True}


def process(state: S) -> dict:
    # doc_ready is True here — set by fetch
    if state.get("doc_ready"):
        return {"doc": state["doc"].upper()}
    return {}


def save(state: S) -> dict:
    # doc_ready has been cleared, so the key is absent from state
    assert state.get("doc_ready") is None
    return {}


builder = StateGraph(S)
builder.add_node("fetch", fetch)
builder.add_node("process", process)
builder.add_node("save", save)
builder.add_edge(START, "fetch")
builder.add_edge("fetch", "process")
builder.add_edge("process", "save")
builder.add_edge("save", END)

graph = builder.compile()
print(graph.invoke({"doc": ""}))   # {'doc': 'RAW CONTENT'}
```

### 4. `NamedBarrierValue` — validating N-of-N fan-in tokens

Three workers run in the same step, so the plain edges into `combiner` already make it run once, after all three. The `barrier` key adds a check: each worker must report a name from `WORKERS`, and any other token fails the run.

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.channels import NamedBarrierValue
from langgraph.graph import StateGraph, START, END

WORKERS = {"alpha", "beta", "gamma"}


class S(TypedDict):
    inputs: list[str]
    # Use a merge reducer so parallel workers can each add their own key without collision
    outputs: Annotated[dict, lambda a, b: {**a, **b}]
    # Barrier: all three workers must report in
    barrier: Annotated[None, NamedBarrierValue(str, names=WORKERS)]


def make_worker(name: str):
    def worker(state: S) -> dict:
        return {
            "outputs": {name: f"result_from_{name}"},  # merged by reducer
            "barrier": name,   # write our name to the barrier channel
        }
    worker.__name__ = name
    return worker


def combiner(state: S) -> dict:
    print("All results:", state["outputs"])
    return {}


builder = StateGraph(S)
for w in WORKERS:
    builder.add_node(w, make_worker(w))
    builder.add_edge(START, w)
    builder.add_edge(w, "combiner")

builder.add_node("combiner", combiner)
builder.add_edge("combiner", END)

graph = builder.compile()
graph.invoke({"inputs": [], "outputs": {}})   # do not seed the barrier key
```

### 5. `AnyValue` — parallel-safe shared configuration flag

When multiple parallel nodes all need to write the same read-only flag, use `AnyValue` to avoid the `InvalidUpdateError`:

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.channels import AnyValue
from langgraph.graph import StateGraph, START, END


class Config(TypedDict):
    # All parallel nodes inherit and re-emit this flag
    dry_run: Annotated[bool, AnyValue(bool)]
    result_a: str
    result_b: str


def node_a(state: Config) -> dict:
    return {"dry_run": state["dry_run"], "result_a": "done" if not state["dry_run"] else "skip"}


def node_b(state: Config) -> dict:
    return {"dry_run": state["dry_run"], "result_b": "done" if not state["dry_run"] else "skip"}


builder = StateGraph(Config)
builder.add_node("a", node_a)
builder.add_node("b", node_b)
builder.add_edge(START, "a")
builder.add_edge(START, "b")
builder.add_edge(["a", "b"], END)

graph = builder.compile()
print(graph.invoke({"dry_run": True, "result_a": "", "result_b": ""}))
```

---

## `UntrackedValue`

```python
from langgraph.channels.untracked_value import UntrackedValue
# also re-exported from:
from langgraph.channels import UntrackedValue
```

Like `LastValue`, but **never written to checkpoints**. Use it for large, derived, or ephemeral values that you want visible to nodes during a run but don't need to persist between invocations.

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.channels import UntrackedValue


class State(TypedDict):
    query: str
    # embedding is computed each run; no need to persist it in checkpoints
    embedding: Annotated[list[float] | None, UntrackedValue(list)]
```

Full constructor signature:

```text
UntrackedValue(typ: Any, guard: bool = True)
```

- `guard=True` (default) — raises `InvalidUpdateError` if two nodes write to the channel in the same super-step. Identical to `LastValue` semantics.
- `guard=False` — silently takes the last write; no error on concurrent writes.

**Behaviour at a glance:**

| Property | `LastValue` | `UntrackedValue` |
|---|---|---|
| Concurrent writes | Error | Error (`guard=True`) or last wins (`guard=False`) |
| Stored in checkpoint | ✅ Yes | ❌ No |
| Survives across `invoke` calls | ✅ Yes | ❌ No — cleared on resume |
| Good for | Persistent scalar state | Large computed / sensitive values |

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.channels import UntrackedValue
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver


class S(TypedDict):
    text: str
    # embedding is computed at runtime but never checkpointed
    embedding: Annotated[list[float] | None, UntrackedValue(list)]
    label: str


def embed(state: S) -> dict:
    """Compute a toy embedding from the text — not persisted."""
    vec = [len(state["text"]) / 100.0, hash(state["text"]) % 1000 / 1000.0]
    return {"embedding": vec}


def classify(state: S) -> dict:
    """Classify based on the embedding — embedding is still available this run."""
    vec = state["embedding"]
    label = "long" if vec and vec[0] > 0.5 else "short"
    return {"label": label}


builder = StateGraph(S)
builder.add_node("embed", embed)
builder.add_node("classify", classify)
builder.add_edge(START, "embed")
builder.add_edge("embed", "classify")
builder.add_edge("classify", END)

graph = builder.compile(checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "t1"}}

result = graph.invoke({"text": "A fairly long sentence that exceeds fifty characters", "embedding": None, "label": ""}, cfg)
print(result["label"])       # "long"
print(result["embedding"])   # [0.52, 0.xxx]  — present in the final return value

# The embedding is NOT in the checkpointed state:
snap = graph.get_state(cfg)
print(snap.values.get("embedding"))   # None — not persisted
```

**When to use `UntrackedValue`:**

- Embeddings, token counts, or other computed properties derived purely from other state.
- Sensitive values (API keys, credentials) that you want available to nodes during a run without persisting them to disk.
- Large binary blobs that would bloat the checkpoint without adding time-travel value.

---

## Gotchas

- **`LastValue` raises on concurrent writes.** Two parallel nodes writing to the same `LastValue` key in the same super-step will crash the graph. Add a reducer or use `AnyValue` / `Topic` instead.
- **`Topic(accumulate=True)` grows unbounded.** Once enabled, the list never clears automatically. Wrap it in an `Overwrite` reset if you need to cap it.
- **`Topic` clears between steps, not between graph invocations.** With a checkpointer, each new `invoke` call can re-accumulate the list unless you reset it in your first node.
- **`NamedBarrierValue` resets after being consumed.** It acts as a one-shot barrier per super-step. If the same set of nodes runs again in a later step, the barrier will collect their writes again.
- **All writes to `NamedBarrierValue` must be from within `names`.** Any write whose string value is not in the `names` set raises `InvalidUpdateError` immediately.
- **`EphemeralValue(guard=True)` still errors on concurrent writes.** Set `guard=False` if multiple parallel nodes may write the trigger in the same step.
- **Channel types are internal implementation details.** You should not store `BaseChannel` instances in state values — they are graph-level constructs, not user-visible state. Your state dict holds the channel's value, not the channel object.
- **`AnyValue` is non-deterministic when writers differ.** If two nodes concurrently write different values, the result depends on task execution order. Use it only when you can guarantee all writers produce the same value.
- **`BinaryOperatorAggregate` initial value is the zero of the type.** For `int` that's `0`, for `list` that's `[]`, for `str` that's `""`. There is no way to set a non-zero default in the channel itself — set the initial value in your `invoke` call instead.
- **`UntrackedValue` fields will be `None` (or their zero value) after resuming from a checkpoint.** Because the channel is never persisted, any resume or replay will start with the field unset. Always handle `None` defensively.
- **`UntrackedValue` still appears in the `invoke`/`stream` return value** — only checkpointing is skipped. The value is computed and available within the run, just not stored for the next one.

---

## Breaking changes

| Version | Change |
|---|---|
| 1.2.24 | `_messages_delta_reducer` handles `REMOVE_ALL_MESSAGES`; `DeltaChannel` tolerates a `None` checkpoint value. |
| 1.2.0 | `DeltaChannel` added (beta): stores deltas and rebuilds the value by replaying ancestor writes. See [`DeltaChannel`](#deltachannel-beta) above. |
| 0.5 | `dynamic_barrier_value` and the `context` channel module removed (both present in 0.4.10, gone in 0.5.4). |

`UntrackedValue`, `Topic`, `EphemeralValue`, `NamedBarrierValue` and `AnyValue` all predate 0.4 and live in their own submodules, re-exported from `langgraph.channels`.

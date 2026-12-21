"""
NiceGUI front end for the combined memory agent.

Layout:
  - Left drawer : user id, New thread button, list of past threads (ChatGPT-style)
  - Centre      : chat conversation and input box
  - Right drawer: STM panel (summary + thread window), LTM panel (stored user facts),
                  node trace (which graph nodes ran for each turn)

Run:
  python nicegui_chat.py   then open http://localhost:8080

The agent itself lives in combined_memory_agents.py; this file only drives it.
"""

import asyncio
import threading
import uuid
from collections import deque
from contextlib import ExitStack
from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage
from nicegui import ui

from combined_memory_agents import (
    DB_URI,
    PostgresSaver,
    PostgresStore,
    build_graph,
)

# Shared backend objects, created once in init_backend().
stack = ExitStack()
store: PostgresStore = None
checkpointer: PostgresSaver = None
graph = None
graph_lock = threading.Lock()  # Postgres connections are not thread-safe to share concurrently

# In-memory trace of recent turns per thread (the graph does not persist this).
traces: dict[str, deque] = {}


def init_backend() -> None:
    global store, checkpointer, graph
    store = stack.enter_context(PostgresStore.from_conn_string(DB_URI))
    checkpointer = stack.enter_context(PostgresSaver.from_conn_string(DB_URI))
    store.setup()          # safe to repeat
    checkpointer.setup()   # safe to repeat
    graph = build_graph(store, checkpointer)


# ----------------------------------------------------------------------------
# Data access helpers (sync; always called from a worker thread for graph/DB work)
# ----------------------------------------------------------------------------
def ltm_facts(user_id: str) -> dict[str, str]:
    """Return {memory_key: text} for the user's long-term facts."""
    items = store.search(("user", user_id, "details"))
    return {it.key: it.value.get("data", "") for it in items}


def list_threads(user_id: str) -> list[dict]:
    """Thread registry kept in the store, newest first."""
    items = store.search(("user", user_id, "threads"))
    rows = [{"thread_id": it.key, **it.value} for it in items]
    return sorted(rows, key=lambda r: r.get("updated", ""), reverse=True)


def register_thread(user_id: str, thread_id: str, first_text: str) -> None:
    ns = ("user", user_id, "threads")
    existing = store.get(ns, thread_id)
    title = existing.value.get("title") if existing else first_text[:60]
    store.put(
        ns,
        thread_id,
        {"title": title, "updated": datetime.now().isoformat(timespec="seconds")},
    )


def thread_state(user_id: str, thread_id: str) -> dict:
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
    return graph.get_state(config).values or {}


def run_turn(user_id: str, thread_id: str, text: str) -> dict:
    """Run one chat turn through the graph, recording which nodes ran and what changed."""
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
    facts_before = ltm_facts(user_id)

    trace: list[str] = []
    answer = ""
    with graph_lock:
        for event in graph.stream(
            {"messages": [{"role": "user", "content": text}]},
            config,
            stream_mode="updates",
        ):
            for node_name, output in event.items():
                trace.append(node_name)
                if node_name == "chat" and output:
                    answer = output.get("answer_eng", answer)

    facts_after = ltm_facts(user_id)
    new_keys = set(facts_after) - set(facts_before)
    state = thread_state(user_id, thread_id)

    return {
        "answer": answer,
        "trace": trace,
        "new_facts": {k: facts_after[k] for k in new_keys},
        "facts": facts_after,
        "summary": state.get("summary", ""),
        "messages": state.get("messages", []),
        "summarized": "summarize" in trace,
    }


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
def new_thread_id() -> str:
    return str(uuid.uuid4())


@ui.page("/")
async def index():
    ui.dark_mode(False)
    session = {"user_id": "u1", "thread_id": new_thread_id()}

    # ---------------- Left drawer: users and threads ----------------
    with ui.left_drawer(value=True).classes("bg-gray-50 p-3"):
        ui.label("Memory Chat").classes("text-lg font-bold")
        user_input = ui.input("User ID", value=session["user_id"]).classes("w-full")
        ui.button("New thread", icon="add", on_click=lambda: new_thread()).classes("w-full")
        ui.label("Threads").classes("text-sm text-gray-500 mt-3")
        threads_box = ui.column().classes("w-full gap-1")

    # ---------------- Right drawer: STM / LTM / trace ----------------
    with ui.right_drawer(value=True, top_corner=False).classes("bg-gray-50 p-3 w-96"):
        ui.label("Short-term memory (STM)").classes("font-bold")
        stm_count = ui.label("").classes("text-xs text-gray-500")
        stm_summary = ui.markdown("").classes("text-sm")
        stm_window = ui.column().classes("w-full gap-0 text-xs")

        ui.separator().classes("my-2")
        ui.label("Long-term memory (LTM)").classes("font-bold")
        ltm_box = ui.column().classes("w-full gap-1 text-sm")

        ui.separator().classes("my-2")
        ui.label("Node trace (latest turn first)").classes("font-bold")
        trace_box = ui.column().classes("w-full gap-1 text-xs font-mono")

    # ---------------- Centre: chat ----------------
    with ui.column().classes("w-full max-w-3xl mx-auto h-screen flex flex-col flex-nowrap overflow-hidden"):
        ui.label("Conversation").classes("text-sm text-gray-500 shrink-0")
        # min-h-0 lets this box shrink and scroll; without it the long history pushes the input off-screen.
        chat_box = ui.column().classes("w-full flex-grow min-h-0 overflow-auto gap-2")
        with ui.row().classes("w-full items-center shrink-0"):
            inp = ui.input(placeholder="Type a message...").classes("flex-grow").props("outlined")
            send_btn = ui.button("Send", icon="send")

    # ---------------- Renderers ----------------
    def render_threads() -> None:
        threads_box.clear()
        rows = list_threads(session["user_id"])
        with threads_box:
            if not rows:
                ui.label("No threads yet").classes("text-xs text-gray-400")
            for row in rows:
                active = row["thread_id"] == session["thread_id"]
                ui.button(
                    row.get("title", "(untitled)"),
                    on_click=lambda _=None, tid=row["thread_id"]: load_thread(tid),
                ).props(f"flat align=left no-caps {'color=primary' if active else ''}").classes(
                    "w-full text-left"
                )

    def render_ltm(facts: dict[str, str], new_keys: set[str] | None = None) -> None:
        ltm_box.clear()
        new_keys = new_keys or set()
        with ltm_box:
            if not facts:
                ui.label("No facts stored for this user yet").classes("text-xs text-gray-400")
            for key, text in facts.items():
                if key in new_keys:
                    ui.label(f"+ {text}  (added this turn)").classes("text-green-700 font-semibold")
                else:
                    ui.label(f"• {text}")

    def render_stm(state: dict) -> None:
        msgs = state.get("messages", [])
        stm_count.set_text(f"{len(msgs)} messages in the thread window")
        stm_summary.set_content(state.get("summary") or "_No summary yet (created after 6 messages)._")
        stm_window.clear()
        with stm_window:
            for m in msgs:
                role = "AI" if isinstance(m, AIMessage) else "You" if isinstance(m, HumanMessage) else type(m).__name__
                content = str(m.content).replace("\n", " ")[:80]
                ui.label(f"{role}: {content}")

    def render_trace(turns: deque) -> None:
        trace_box.clear()
        with trace_box:
            if not turns:
                ui.label("Send a message to see the nodes that run").classes("text-gray-400")
            for i, (when, nodes, summarized) in enumerate(reversed(turns)):
                ui.label(f"{when}  {' → '.join(nodes)}").classes("font-semibold" if i == 0 else "")
                if summarized:
                    ui.label("   summarize ran: STM condensed into summary").classes("text-orange-700")

    def render_chat_messages(messages) -> None:
        chat_box.clear()
        with chat_box:
            for m in messages:
                if isinstance(m, HumanMessage):
                    ui.chat_message(str(m.content), name="You", sent=True)
                elif isinstance(m, AIMessage):
                    ui.chat_message(str(m.content), name="AI", sent=False)

    def refresh_all(state: dict | None = None, new_keys: set[str] | None = None) -> None:
        user_id = session["user_id"]
        state = state if state is not None else thread_state(user_id, session["thread_id"])
        render_stm(state)
        render_ltm(ltm_facts(user_id), new_keys)
        render_threads()

    # ---------------- Actions ----------------
    async def load_thread(tid: str) -> None:
        session["thread_id"] = tid
        state = await asyncio.to_thread(thread_state, session["user_id"], tid)
        render_chat_messages(state.get("messages", []))
        render_trace(traces.get(tid, deque()))
        refresh_all(state)

    async def new_thread() -> None:
        session["thread_id"] = new_thread_id()
        chat_box.clear()
        render_trace(deque())
        refresh_all({})

    async def on_user_change(e) -> None:
        session["user_id"] = (e.value or "u1").strip() or "u1"
        await new_thread()

    async def send() -> None:
        text = (inp.value or "").strip()
        if not text:
            return
        inp.value = ""
        user_id, thread_id = session["user_id"], session["thread_id"]

        with chat_box:
            ui.chat_message(text, name="You", sent=True)
        send_btn.disable()
        try:
            await asyncio.to_thread(register_thread, user_id, thread_id, text)
            result = await asyncio.to_thread(run_turn, user_id, thread_id, text)
        except Exception as exc:  # show the error in the chat instead of crashing the page
            with chat_box:
                ui.chat_message(f"Error: {exc}", name="System", sent=False)
            return
        finally:
            send_btn.enable()

        with chat_box:
            ui.chat_message(result["answer"], name="AI", sent=False)

        turns = traces.setdefault(thread_id, deque(maxlen=10))
        turns.append((datetime.now().strftime("%H:%M:%S"), result["trace"], result["summarized"]))
        render_trace(turns)

        state = {"messages": result["messages"], "summary": result["summary"]}
        render_stm(state)
        render_ltm(result["facts"], set(result["new_facts"]))
        render_threads()

    send_btn.on_click(send)
    inp.on("keydown.enter", send)
    user_input.on_value_change(on_user_change)

    # Initial render
    refresh_all({})


if __name__ in {"__main__", "__mp_main__"}:
    try:
        init_backend()
        ui.run(title="Memory Chat", port=8080, reload=False)
    finally:
        stack.close()

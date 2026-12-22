"""
NiceGUI front end for the combined memory agent, with live token streaming.

Layout:
  - Left drawer : user id, New thread button, past threads (ChatGPT-style)
  - Centre      : live pipeline of graph nodes, chat with streamed AI replies
  - Right drawer: STM (summary + progress to the summarization trigger),
                  LTM (stored facts, new ones glow), node trace history

Streaming:
  graph.stream(..., stream_mode=["updates", "messages"]) is run in a worker thread.
  - "updates" events tell us which node started, so the pipeline chips light up.
  - "messages" events carry LLM tokens; only tokens from the `chat` node are shown.
  Events are passed to the UI through a queue.

Run:
  python nicegui_chat.py   then open http://localhost:8080
"""

import asyncio
import os
import queue
import threading
import time
import uuid
from collections import deque
from contextlib import ExitStack
from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage
from langchain_groq import ChatGroq
from nicegui import ui

from combined_memory_agents import (
    DB_URI,
    MODEL_NAME,
    SUMMARY_TRIGGER,
    PostgresSaver,
    PostgresStore,
    build_graph,
)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
PIPELINE = ["remember", "chat", "check_summary", "summarize"]
PIPELINE_LABELS = {
    "remember": "🧠 remember",
    "chat": "💬 chat",
    "check_summary": "📏 check",
    "summarize": "🗜️ summarize",
}

CSS = """
body {
  background:
    radial-gradient(1100px 600px at 0% -10%, rgba(99,102,241,.35), transparent 60%),
    radial-gradient(900px 500px at 105% 0%, rgba(6,182,212,.30), transparent 55%),
    #0b1120;
  color: #e2e8f0;
}
.glass {
  background: rgba(15,23,42,.55);
  backdrop-filter: blur(12px);
  border: 1px solid rgba(148,163,184,.22);
  border-radius: 16px;
}
.node-chip {
  transition: all .35s ease;
  border-radius: 9999px;
  padding: 5px 12px;
  font-size: 12px;
  background: #1e293b;
  color: #94a3b8;
  border: 1px solid #334155;
}
.node-chip.active {
  background: linear-gradient(90deg,#7c3aed,#06b6d4);
  color: #fff;
  box-shadow: 0 0 18px rgba(124,58,237,.65);
  transform: scale(1.07);
}
.node-chip.done {
  background: #14532d;
  color: #bbf7d0;
  border-color: #166534;
}
.typing span {
  display: inline-block; width: 7px; height: 7px; margin: 0 3px;
  border-radius: 50%; background: #a5b4fc;
  animation: bounce 1.2s infinite;
}
.typing span:nth-child(2) { animation-delay: .2s; }
.typing span:nth-child(3) { animation-delay: .4s; }
@keyframes bounce {
  0%, 80%, 100% { opacity: .25; transform: translateY(0); }
  40% { opacity: 1; transform: translateY(-4px); }
}
.caret::after {
  content: '▋'; margin-left: 2px; color: #a5b4fc;
  animation: blink 1s steps(2) infinite;
}
@keyframes blink { 50% { opacity: 0; } }
.fact-new {
  border-left: 4px solid #22c55e !important;
  animation: glow 1.6s ease;
}
@keyframes glow {
  0% { box-shadow: 0 0 0 rgba(34,197,94,0); }
  30% { box-shadow: 0 0 24px rgba(34,197,94,.55); }
  100% { box-shadow: 0 0 0 rgba(34,197,94,0); }
}
.q-message-sent .q-message-text {
  background: linear-gradient(135deg,#7c3aed,#2563eb) !important;
  color: #fff !important;
  border-radius: 18px 18px 4px 18px;
}
/* AI replies: light card with dark text, so long answers are easy to read on the dark page */
.q-message-received .q-message-text {
  background: #f8fafc !important;
  color: #0f172a !important;
  border: 1px solid #cbd5e1;
  border-radius: 18px 18px 18px 4px;
  box-shadow: 0 4px 14px rgba(0,0,0,.25);
  padding: 12px 16px;
  line-height: 1.6;
  font-size: 15px;
}
.q-message-received .nicegui-markdown,
.q-message-received .nicegui-markdown * { color: #0f172a !important; }
.q-message-received .nicegui-markdown code {
  background: #e2e8f0; padding: 1px 5px; border-radius: 4px;
}
.q-message-received .nicegui-markdown pre {
  background: #e2e8f0; padding: 10px; border-radius: 8px; overflow-x: auto;
}
.q-message-received .nicegui-markdown th,
.q-message-received .nicegui-markdown td { border: 1px solid #cbd5e1; padding: 4px 8px; }
.q-message-name { color: #c4b5fd !important; font-weight: 600; }
/* Thread rows: the delete (×) button is hidden until the row is hovered */
.thread-row .del-btn { opacity: 0; transition: opacity .2s ease; }
.thread-row:hover .del-btn { opacity: 1; }
.thread-row .del-btn:hover { color: #f87171 !important; }
.gradient-title {
  background: linear-gradient(90deg,#a78bfa,#22d3ee);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
"""
ui.add_css(CSS, shared=True)  # module-level call: must be shared so every page gets the styles

# ----------------------------------------------------------------------------
# Backend (opened once at startup)
# ----------------------------------------------------------------------------
stack = ExitStack()
store: PostgresStore = None
checkpointer: PostgresSaver = None
graph = None
graph_lock = threading.Lock()  # Postgres connections must not be used by two threads at once

traces: dict[str, deque] = {}  # recent turns per thread (kept in memory only)


def init_backend() -> None:
    global store, checkpointer, graph
    store = stack.enter_context(PostgresStore.from_conn_string(DB_URI))
    checkpointer = stack.enter_context(PostgresSaver.from_conn_string(DB_URI))
    store.setup()
    checkpointer.setup()
    graph = build_graph(store, checkpointer)


def delete_thread_data(user_id: str, thread_id: str) -> None:
    """Remove a thread: registry entry, full transcript and STM checkpoints. LTM facts are kept."""
    store.delete(("user", user_id, "threads"), thread_id)
    store.delete(("user", user_id, "transcript"), thread_id)
    checkpointer.delete_thread(thread_id)


def ltm_facts(user_id: str) -> dict[str, str]:
    items = store.search(("user", user_id, "details"))
    return {it.key: it.value.get("data", "") for it in items}


def list_threads(user_id: str) -> list[dict]:
    items = store.search(("user", user_id, "threads"))
    rows = [{"thread_id": it.key, **it.value} for it in items]
    return sorted(rows, key=lambda r: r.get("updated", ""), reverse=True)


def register_thread(user_id: str, thread_id: str, first_text: str) -> None:
    ns = ("user", user_id, "threads")
    existing = store.get(ns, thread_id)
    title = existing.value.get("title") if existing else first_text[:60]
    store.put(ns, thread_id, {"title": title, "updated": datetime.now().isoformat(timespec="seconds")})


def load_transcript(user_id: str, thread_id: str) -> list[dict] | None:
    """Full chat history for display: [{"role": "user"|"ai", "text": ...}], or None if never saved."""
    item = store.get(("user", user_id, "transcript"), thread_id)
    return item.value.get("items", []) if item else None


def append_transcript(user_id: str, thread_id: str, role: str, text: str) -> None:
    """Keep the whole conversation for the UI. The agent's STM window is trimmed by summarization,
    so the chat view must not be rebuilt from it."""
    ns = ("user", user_id, "transcript")
    item = store.get(ns, thread_id)
    items = item.value.get("items", []) if item else []
    items.append({"role": role, "text": text})
    store.put(ns, thread_id, {"items": items})


def thread_state(user_id: str, thread_id: str) -> dict:
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
    return graph.get_state(config).values or {}


translate_llm = ChatGroq(model=MODEL_NAME, temperature=0)


def translate_to_hindi(text: str) -> str:
    """Translate one reply into Hindi. Runs outside the agent graph, on demand."""
    prompt = (
        "Translate the following text to Hindi.\n"
        "Keep it natural and clear. Do not add extra content.\n\n"
        f"Text:\n{text}"
    )
    return translate_llm.invoke(prompt).content


def stream_turn(user_id: str, thread_id: str, text: str, events: queue.Queue) -> None:
    """
    Runs in a worker thread. Pushes events to `events`:
      ("node", name)      a graph node started
      ("token", text)     one streamed token from the chat node
      ("done", result)    the turn finished
      ("error", message)  something failed
    """
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
    try:
        facts_before = ltm_facts(user_id)
        trace: list[str] = []

        with graph_lock:
            for mode, chunk in graph.stream(
                {"messages": [{"role": "user", "content": text}]},
                config,
                stream_mode=["updates", "messages"],
            ):
                if mode == "updates":
                    for node_name in chunk:
                        trace.append(node_name)
                        events.put(("node", node_name))
                else:  # "messages": (message_chunk, metadata)
                    token, meta = chunk
                    if meta.get("langgraph_node") == "chat" and isinstance(token.content, str) and token.content:
                        events.put(("token", token.content))

        facts_after = ltm_facts(user_id)
        state = thread_state(user_id, thread_id)
        events.put((
            "done",
            {
                "trace": trace,
                "summarized": "summarize" in trace,
                "facts": facts_after,
                "new_facts": set(facts_after) - set(facts_before),
                "summary": state.get("summary", ""),
                "messages": state.get("messages", []),
            },
        ))
    except Exception as exc:
        events.put(("error", str(exc)))


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
def new_thread_id() -> str:
    return str(uuid.uuid4())


@ui.page("/")
async def index():
    session = {"user_id": "u1", "thread_id": new_thread_id(), "busy": False, "last_answer": ""}

    # ---------------- Left drawer: users and threads ----------------
    with ui.left_drawer(value=True).classes("glass m-3 p-4 w-72"):
        ui.label("Memory Chat").classes("text-2xl font-black gradient-title")
        ui.label("short-term + long-term memory, live").classes("text-xs text-slate-400 mb-3")
        user_input = ui.input("User ID", value=session["user_id"]).classes("w-full").props("outlined dark dense")
        ui.button("New thread", icon="auto_awesome", on_click=lambda: new_thread()).classes(
            "w-full mt-2"
        ).props("unelevated color=deep-purple-6 no-caps")
        ui.label("Threads").classes("text-xs uppercase tracking-widest text-slate-400 mt-4")
        threads_box = ui.column().classes("w-full gap-1")

    # ---------------- Right drawer: STM / LTM / trace ----------------
    with ui.right_drawer(value=True).classes("glass m-3 p-4 w-96"):
        ui.label("Short-term memory").classes("font-bold text-violet-300")
        stm_count = ui.label("").classes("text-xs text-slate-400")
        stm_progress = ui.linear_progress(value=0, show_value=False).props("color=deep-purple-4 rounded size=6px")
        stm_summary = ui.markdown("").classes("text-sm mt-2")
        stm_window = ui.column().classes("w-full gap-1 text-xs mt-2")

        ui.separator().classes("my-3")
        ui.label("Long-term memory").classes("font-bold text-cyan-300")
        ltm_box = ui.column().classes("w-full gap-2 text-sm")

        ui.separator().classes("my-3")
        ui.label("Recent turns").classes("font-bold text-slate-300")
        trace_box = ui.column().classes("w-full gap-1 text-xs")

    # ---------------- Centre: pipeline + chat ----------------
    with ui.column().classes("w-full max-w-3xl mx-auto h-screen flex flex-col flex-nowrap overflow-hidden p-4"):
        pipeline_row = ui.row().classes("w-full items-center justify-center gap-2 shrink-0")
        pipeline_chips: dict[str, ui.label] = {}
        with pipeline_row:
            for name in PIPELINE:
                pipeline_chips[name] = ui.label(PIPELINE_LABELS[name]).classes("node-chip")
        status_label = ui.label("").classes("text-xs text-slate-400 text-center w-full shrink-0")

        # min-h-0 lets this box shrink and scroll instead of pushing the input off-screen.
        chat_box = ui.column().classes("w-full flex-grow min-h-0 overflow-auto gap-3 py-3")
        with ui.row().classes("w-full items-center shrink-0 glass p-2 no-wrap"):
            inp = ui.input(placeholder="Ask anything… your memory is listening").classes("flex-grow").props(
                "borderless dark"
            )
            translate_btn = ui.button("हिन्दी", icon="translate").props(
                "flat no-caps color=deep-purple-2"
            ).tooltip("Translate the last reply to Hindi")
            send_btn = ui.button(icon="send").props("round unelevated color=deep-purple-6")

    # Confirmation before a thread is deleted (it cannot be undone).
    pending_delete: dict = {"tid": None}
    with ui.dialog() as delete_dialog, ui.card().classes("glass p-5"):
        ui.label("Delete this thread?").classes("text-lg font-bold text-violet-200")
        ui.label("Its chat and summary are removed. Facts remembered about you are kept.").classes(
            "text-sm text-slate-300"
        )
        with ui.row().classes("w-full justify-end gap-2 mt-3"):
            ui.button("Cancel", on_click=delete_dialog.close).props("flat no-caps")
            ui.button("Delete", on_click=lambda: confirm_delete()).props("unelevated no-caps color=red-7")

    # ---------------- Renderers ----------------
    def reset_pipeline() -> None:
        for chip in pipeline_chips.values():
            chip.classes(replace="node-chip")

    def mark_node(node: str) -> None:
        """Node `node` started: earlier nodes are done, this one is active."""
        idx = PIPELINE.index(node) if node in PIPELINE else -1
        for i, name in enumerate(PIPELINE):
            if idx < 0:
                break
            if i < idx:
                pipeline_chips[name].classes(replace="node-chip done")
            elif i == idx:
                pipeline_chips[name].classes(replace="node-chip active")

    def finish_pipeline(ran: list[str]) -> None:
        for name in PIPELINE:
            if name in ran:
                pipeline_chips[name].classes(replace="node-chip done")
            else:
                pipeline_chips[name].classes(replace="node-chip")

    def render_threads() -> None:
        threads_box.clear()
        rows = list_threads(session["user_id"])
        with threads_box:
            if not rows:
                ui.label("No threads yet").classes("text-xs text-slate-500")
            for row in rows:
                tid = row["thread_id"]
                active = tid == session["thread_id"]
                with ui.row().classes("thread-row w-full items-center no-wrap gap-0"):
                    btn = ui.button(
                        row.get("title", "(untitled)"),
                        on_click=lambda _=None, tid=tid: load_thread(tid),
                    ).props("flat align=left no-caps").classes("flex-grow min-w-0")
                    if active:
                        btn.classes(add="bg-violet-900/40 text-violet-200")
                    ui.button(
                        icon="close",
                        on_click=lambda _=None, tid=tid: ask_delete(tid),
                    ).props("flat round dense size=sm color=grey-5").classes("del-btn shrink-0")

    def render_ltm(facts: dict[str, str], new_keys: set[str] | None = None) -> None:
        ltm_box.clear()
        new_keys = new_keys or set()
        with ltm_box:
            if not facts:
                ui.label("Nothing remembered about this user yet").classes("text-xs text-slate-500")
            for key, text in facts.items():
                is_new = key in new_keys
                with ui.card().classes(
                    "glass w-full p-3 " + ("fact-new" if is_new else "")
                ).props("flat"):
                    with ui.row().classes("items-center no-wrap"):
                        ui.label(text).classes("flex-grow")
                        if is_new:
                            ui.badge("NEW", color="green")

    def render_stm(state: dict) -> None:
        msgs = state.get("messages", [])
        n = len(msgs)
        stm_progress.set_value(min(n / SUMMARY_TRIGGER, 1.0))
        stm_count.set_text(f"{n} messages in the window · summary at {SUMMARY_TRIGGER}")
        stm_summary.set_content(state.get("summary") or "_No summary yet._")
        stm_window.clear()
        with stm_window:
            for m in msgs:
                is_ai = isinstance(m, AIMessage)
                is_user = isinstance(m, HumanMessage)
                if not (is_ai or is_user):
                    continue
                color = "text-cyan-300" if is_ai else "text-violet-300"
                who = "AI" if is_ai else "You"
                content = str(m.content).replace("\n", " ")[:70]
                ui.label(f"{who} · {content}").classes(f"{color} truncate w-full")

    def render_trace(turns: deque) -> None:
        trace_box.clear()
        with trace_box:
            if not turns:
                ui.label("Send a message to see the path through the graph").classes("text-slate-500")
            for i, (when, nodes, summarized) in enumerate(reversed(turns)):
                with ui.row().classes("items-center gap-1 no-wrap"):
                    ui.label(when).classes("text-slate-400 font-mono mr-1")
                    for node in nodes:
                        ui.label(PIPELINE_LABELS.get(node, node)).classes("node-chip done text-[10px]")
                if summarized and i == 0:
                    ui.label("STM condensed into a summary this turn").classes("text-orange-300 italic")

    def render_chat_messages(items: list[dict]) -> None:
        chat_box.clear()
        with chat_box:
            for it in items:
                if it["role"] == "user":
                    ui.chat_message(it["text"], name="You", sent=True)
                else:
                    with ui.chat_message(name="AI", sent=False):
                        ui.markdown(it["text"])  # render AI replies as Markdown, like the live stream

    def refresh_all(state: dict | None = None, new_keys: set[str] | None = None) -> None:
        user_id = session["user_id"]
        state = state if state is not None else thread_state(user_id, session["thread_id"])
        render_stm(state)
        render_ltm(ltm_facts(user_id), new_keys)
        render_threads()

    # ---------------- Actions ----------------
    async def load_thread(tid: str) -> None:
        if session["busy"]:
            return
        session["thread_id"] = tid
        state = await asyncio.to_thread(thread_state, session["user_id"], tid)
        items = await asyncio.to_thread(load_transcript, session["user_id"], tid)
        if items is None:  # thread created before transcripts were saved: fall back to the agent's window
            items = [
                {"role": "user" if isinstance(m, HumanMessage) else "ai", "text": str(m.content)}
                for m in state.get("messages", [])
                if isinstance(m, (HumanMessage, AIMessage))
            ]
        render_chat_messages(items)
        ai_items = [it for it in items if it["role"] == "ai"]
        session["last_answer"] = ai_items[-1]["text"] if ai_items else ""
        reset_pipeline()
        status_label.set_text("")
        render_trace(traces.get(tid, deque()))
        refresh_all(state)

    async def new_thread() -> None:
        if session["busy"]:
            return
        session["thread_id"] = new_thread_id()
        session["last_answer"] = ""
        chat_box.clear()
        reset_pipeline()
        status_label.set_text("")
        render_trace(deque())
        refresh_all({})

    async def on_user_change(e) -> None:
        session["user_id"] = (e.value or "u1").strip() or "u1"
        await new_thread()

    def ask_delete(tid: str) -> None:
        if session["busy"]:
            return
        pending_delete["tid"] = tid
        delete_dialog.open()

    async def confirm_delete() -> None:
        tid = pending_delete["tid"]
        delete_dialog.close()
        if not tid or session["busy"]:
            return
        user_id = session["user_id"]
        try:
            await asyncio.to_thread(delete_thread_data, user_id, tid)
        except Exception as exc:
            ui.notify(f"Could not delete thread: {exc}", type="negative")
            return
        traces.pop(tid, None)
        pending_delete["tid"] = None
        ui.notify("Thread deleted", type="positive")
        if tid == session["thread_id"]:
            await new_thread()  # deleted the open thread: start a fresh one
        else:
            render_threads()

    async def translate_last() -> None:
        answer = session["last_answer"]
        if not answer:
            ui.notify("Nothing to translate yet", type="warning")
            return
        if session["busy"]:
            return
        translate_btn.disable()
        try:
            hindi = await asyncio.to_thread(translate_to_hindi, answer)
        except Exception as exc:
            ui.notify(f"Translation failed: {exc}", type="negative")
            return
        finally:
            translate_btn.enable()
        with chat_box:
            with ui.chat_message(name="हिन्दी अनुवाद", sent=False):
                ui.markdown(hindi)

    translate_btn.on_click(translate_last)

    async def send() -> None:
        text = (inp.value or "").strip()
        if not text or session["busy"]:
            return
        inp.value = ""
        session["busy"] = True
        send_btn.disable()
        user_id, thread_id = session["user_id"], session["thread_id"]

        with chat_box:
            ui.chat_message(text, name="You", sent=True)
            bubble = ui.chat_message(name="AI", sent=False)
            with bubble:
                typing = ui.html('<div class="typing"><span></span><span></span><span></span></div>')
                reply = ui.markdown("").classes("caret hidden")
        reset_pipeline()
        status_label.set_text("thinking…")

        ran: list[str] = []
        buffer = ""
        last_paint = 0.0
        result = None
        error = None

        try:
            await asyncio.to_thread(register_thread, user_id, thread_id, text)
            await asyncio.to_thread(append_transcript, user_id, thread_id, "user", text)
        except Exception as exc:
            error = str(exc)

        if error is None:
            events: queue.Queue = queue.Queue()
            worker = asyncio.create_task(
                asyncio.to_thread(stream_turn, user_id, thread_id, text, events)
            )
            while True:
                kind, payload = await asyncio.to_thread(events.get)
                if kind == "node":
                    if payload not in ran:
                        ran.append(payload)
                    mark_node(payload)
                    status_label.set_text(f"running {PIPELINE_LABELS.get(payload, payload)}…")
                elif kind == "token":
                    buffer += payload
                    typing.set_visibility(False)
                    reply.classes(remove="hidden", add="caret")
                    now = time.monotonic()
                    if now - last_paint > 0.05:  # throttle re-rendering
                        reply.set_content(buffer)
                        last_paint = now
                elif kind == "done":
                    result = payload
                    break
                elif kind == "error":
                    error = payload
                    break
            await worker

        # ---- finish the turn ----
        typing.set_visibility(False)
        reply.classes(remove="caret")
        session["busy"] = False
        send_btn.enable()
        status_label.set_text("")

        if error is not None:
            reply.classes(remove="hidden")
            reply.set_content(f"⚠️ {error}")
            finish_pipeline(ran)
            return

        reply.classes(remove="hidden")
        reply.set_content(buffer)  # final, un-throttled text
        session["last_answer"] = buffer
        await asyncio.to_thread(append_transcript, user_id, thread_id, "ai", buffer)
        finish_pipeline(ran)

        turns = traces.setdefault(thread_id, deque(maxlen=10))
        turns.append((datetime.now().strftime("%H:%M:%S"), result["trace"], result["summarized"]))
        render_trace(turns)
        render_stm({"messages": result["messages"], "summary": result["summary"]})
        render_ltm(result["facts"], result["new_facts"])
        render_threads()

    send_btn.on_click(send)
    inp.on("keydown.enter", send)
    user_input.on_value_change(on_user_change)

    refresh_all({})


if __name__ in {"__main__", "__mp_main__"}:
    try:
        init_backend()
        # Render sets PORT and needs the server on all interfaces; locally this stays 8080.
        ui.run(
            title="Memory Chat",
            host="0.0.0.0",
            port=int(os.environ.get("PORT", 8080)),
            reload=False,
            dark=True,
            show=False,
        )
    finally:
        stack.close()

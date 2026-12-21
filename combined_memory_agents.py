"""
One LangGraph agent that combines two memory patterns:

  1. Short-term memory (STM)  - the thread is summarized once it grows long
  2. Long-term memory (LTM)   - user facts are stored in Postgres and used to personalize replies

Graph:

  START -> remember -> chat -> check_summary -> [summarize, only if long] -> END

Requirements:
  pip install langchain-groq langchain-core langgraph langgraph-store-postgres
              langgraph-checkpoint-postgres psycopg[binary] python-dotenv pydantic

Setup:
  - .env file containing GROQ_API_KEY=... and DB_URI=...
  - store.setup() and checkpointer.setup() are run automatically in main() (safe to repeat)
"""

import os
import uuid
from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.postgres import PostgresStore

load_dotenv()

DB_URI = os.getenv("DB_URI")
if not DB_URI:
    raise RuntimeError("DB_URI is not set. Add it to your .env file.")

MODEL_NAME = "openai/gpt-oss-20b"
SUMMARY_TRIGGER = 6  # summarize when the thread holds more than this many messages


def make_llm(temperature: float, streaming: bool = False) -> ChatGroq:
    return ChatGroq(model=MODEL_NAME, temperature=temperature, streaming=streaming)


# streaming=True makes the LLM emit tokens while graph.stream(stream_mode="messages") runs,
# even though the nodes call .invoke().
chat_llm = make_llm(0.5, streaming=True)   # answers and summaries
memory_llm = make_llm(0)       # LTM extraction (structured output)


# ============================================================================
# State
# ============================================================================
class AgentState(MessagesState):
    summary: str        # STM: running summary of older messages
    answer_eng: str     # latest answer, returned to the caller


# ============================================================================
# Prompts and LTM schemas
# ============================================================================
SYSTEM_PROMPT_TEMPLATE = """You are a helpful assistant with memory capabilities.
If user-specific memory is available, use it to personalize
your responses based on what you know about the user.

Your goal is to provide relevant, friendly, and tailored
assistance that reflects the user's preferences, context, and past interactions.

If the user's name or relevant personal context is available, always personalize your responses by:
    - Address the user by name (e.g., "Sure, Nitish...") when appropriate
    - Referencing known projects, tools, or preferences (e.g., "your MCP server python based project")
    - Adjusting the tone to feel friendly, natural, and directly aimed at the user

Avoid generic phrasing when personalization is possible.

Always ensure that personalization is based only on known user details and not assumed.

In the end suggest 3 relevant further questions based on the current response and user profile.

The user's memory (which may be empty) is provided as: {user_details_content}
"""

MEMORY_PROMPT = """You are responsible for updating and maintaining accurate user memory.

CURRENT USER DETAILS (existing memories):
{user_details_content}

TASK:
- Review the user's latest message.
- Extract user-specific info worth storing long-term (identity, stable preferences, ongoing projects/goals).
- For each extracted item, set is_new=true ONLY if it adds NEW information compared to CURRENT USER DETAILS.
- If it is basically the same meaning as something already present, set is_new=false.
- Keep each memory as a short atomic sentence.
- No speculation; only facts stated by the user.
- If there is nothing memory-worthy, return should_write=false and an empty list.
"""


class MemoryItem(BaseModel):
    text: str = Field(description="Atomic user memory")
    is_new: bool = Field(description="True if new, false if duplicate")


class MemoryDecision(BaseModel):
    should_write: bool
    memories: List[MemoryItem] = Field(default_factory=list)


memory_extractor = memory_llm.with_structured_output(MemoryDecision)


def _user_namespace(config: RunnableConfig) -> tuple:
    return ("user", config["configurable"]["user_id"], "details")


def _load_memories(store: BaseStore, config: RunnableConfig) -> str:
    items = store.search(_user_namespace(config))
    return "\n".join(it.value.get("data", "") for it in items) if items else ""


# ============================================================================
# Nodes
# ============================================================================
def remember_node(state: AgentState, config: RunnableConfig, *, store: BaseStore):
    """LTM write: extract new user facts from the latest user message."""
    ns = _user_namespace(config)
    existing = _load_memories(store, config) or "(empty)"
    last_text = state["messages"][-1].content

    decision: MemoryDecision = memory_extractor.invoke(
        [
            SystemMessage(content=MEMORY_PROMPT.format(user_details_content=existing)),
            {"role": "user", "content": last_text},
        ]
    )

    if decision.should_write:
        for mem in decision.memories:
            if mem.is_new and mem.text.strip():
                store.put(ns, str(uuid.uuid4()), {"data": mem.text.strip()})
    return {}


def chat_node(state: AgentState, config: RunnableConfig, *, store: BaseStore):
    """Answer the user, using LTM facts and the STM summary as context."""
    details = _load_memories(store, config)
    messages = [
        SystemMessage(
            content=SYSTEM_PROMPT_TEMPLATE.format(user_details_content=details or "(empty)")
        )
    ]
    if state.get("summary"):
        messages.append(SystemMessage(content=f"Conversation summary so far:\n{state['summary']}"))
    messages.extend(state["messages"])

    response = chat_llm.invoke(messages)
    return {"messages": [response], "answer_eng": response.content}


# ---- STM: summarization -----------------------------------------------------------
def check_summary_node(_state: AgentState):
    return {}


def route_after_check(state: AgentState) -> str:
    return "summarize" if len(state["messages"]) > SUMMARY_TRIGGER else END


def summarize_node(state: AgentState):
    existing = state.get("summary", "")
    if existing:
        prompt = f"Existing summary:\n{existing}\n\nExtend the summary using the conversation above."
    else:
        prompt = "Summarize the conversation above."

    response = chat_llm.invoke(state["messages"] + [HumanMessage(content=prompt)])

    # Keep the last two messages; the summary carries the older context.
    old_messages = state["messages"][:-2]
    return {
        "summary": response.content,
        "messages": [RemoveMessage(id=m.id) for m in old_messages],
    }


# ============================================================================
# Graph
# ============================================================================
def build_graph(store: BaseStore, checkpointer: BaseCheckpointSaver):
    builder = StateGraph(AgentState)

    builder.add_node("remember", remember_node)
    builder.add_node("chat", chat_node)
    builder.add_node("check_summary", check_summary_node)
    builder.add_node("summarize", summarize_node)

    builder.add_edge(START, "remember")
    builder.add_edge("remember", "chat")
    builder.add_edge("chat", "check_summary")
    builder.add_conditional_edges("check_summary", route_after_check, ["summarize", END])
    builder.add_edge("summarize", END)

    # PostgresSaver keeps the STM thread (messages + summary) in Postgres;
    # PostgresStore keeps LTM facts in Postgres across threads.
    return builder.compile(checkpointer=checkpointer, store=store)


# ============================================================================
# Demo
# ============================================================================
def main() -> None:
    with PostgresStore.from_conn_string(DB_URI) as store, \
         PostgresSaver.from_conn_string(DB_URI) as checkpointer:
        store.setup()          # run once per database; safe to repeat
        checkpointer.setup()   # run once per database; safe to repeat
        graph = build_graph(store, checkpointer)

        config = {"configurable": {"thread_id": "session-1", "user_id": "u1"}}

        questions = [
            "Hi, my name is Kaushik",
            "I am learning AI from YouTube",
            "Explain GenAI simply",
            "What is quantum physics?",
            "How is Albert Einstein related to quantum physics?",
            "Notable Einstein contributions?",
        ]
        for q in questions:
            out = graph.invoke({"messages": [{"role": "user", "content": q}]}, config)
            print(f"\nYou: {q}\nAI: {out['answer_eng'][:200]}...")

        print("\n--- STM state ---")
        print("Summary:", out.get("summary", "")[:300])
        print("Messages kept in thread:", len(out["messages"]))

        print("\n--- LTM (Postgres) ---")
        for it in store.search(("user", "u1", "details")):
            print("-", it.value["data"])


if __name__ == "__main__":
    main()

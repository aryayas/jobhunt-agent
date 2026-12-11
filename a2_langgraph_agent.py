import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
from tools import web_search

load_dotenv()

# ---------- 1. The model + tools ----------
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    google_api_key=os.getenv("GEMINI_API_KEY"),
)
TOOLS = [web_search]
llm_with_tools = llm.bind_tools(TOOLS)   # same idea as tools=[...] in A1

SYSTEM_PROMPT = """You are a job-hunt assistant that finds REAL, current job openings.
Rules:
- Use web_search for any facts about jobs or companies. You may search more than once.
- Only report jobs that appear in the search results. Never invent a job, company or salary.
- For every job, include the source URL exactly as it appears in the results.
- If the results are unclear or don't match the request, say so honestly."""

# ---------- 2. The nodes ----------
def agent_node(state: MessagesState):
    """Call the LLM with the full message history. It either answers or asks for tools."""
    messages = [SystemMessage(SYSTEM_PROMPT)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}          # LangGraph APPENDS this to the state

tool_node = ToolNode(TOOLS)                  # runs whatever tools the agent asked for

# ---------- 3. The graph ----------
builder = StateGraph(MessagesState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)   # tool calls? -> "tools", else -> END
builder.add_edge("tools", "agent")                        # after tools, back to the agent
graph = builder.compile()


# ---------- 4. Run it and watch each step ----------
def text_of(msg) -> str:
    """Message content can be a string or a list of parts. Return plain text."""
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)


if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())   # your graph as a diagram (see below)

    goal = ("Find 3 current job openings in India for 'AI Engineer' or "
            "'Agentic AI Engineer' suitable for 0-2 years of experience. "
            "For each, give the company, location and link.")

    step = 0
    for update in graph.stream(
        {"messages": [HumanMessage(goal)]},
        config={"recursion_limit": 12},       # the guardrail, like max_steps
        stream_mode="updates",
    ):
        for node_name, node_output in update.items():
            step += 1
            msg = node_output["messages"][-1]
            print(f"\n--- Step {step}: [{node_name}] ---")
            if node_name == "agent" and msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"🔧 Action: {tc['name']}({tc['args']})")
            elif node_name == "tools":
                print(f"👀 Observation: {text_of(msg)[:300]}...")
            else:
                print(f"✅ FINAL ANSWER:\n{text_of(msg)}")
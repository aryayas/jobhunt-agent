import asyncio
import os
import sys
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
from a2_langgraph_agent import text_of

load_dotenv()
SERVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tracker_mcp_server.py")

# Tools that CHANGE data. These always need the human's permission.
WRITE_TOOLS = {"update_application_status"}

SYSTEM_PROMPT = """You are Yash's job-application assistant.
Use the tracker tools to answer questions about his applications and to update statuses.
Rules:
- Only report what the tools return; never invent jobs or numbers.
- Before changing a status, look up the correct job id with list_applications.
- Only change a status when the user explicitly asks for that exact change.
- If a requested status is not valid, tell the user the valid options and ASK which one
  they want. Never choose a different status yourself.
- If the user declines an action, do not retry it. Ask what they would like instead."""


async def main():
    client = MultiServerMCPClient({
        "tracker": {"command": sys.executable, "args": [SERVER], "transport": "stdio"},
    })
    tools = await client.get_tools()          # DISCOVER the tools over MCP
    print("🔌 Tools discovered over MCP:", [t.name for t in tools])

    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        google_api_key=os.getenv("GEMINI_API_KEY"),
    ).bind_tools(tools)

    async def agent_node(state: MessagesState):
        response = await llm.ainvoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])
        return {"messages": [response]}

    tool_node = ToolNode(tools)

    async def guarded_tools(state: MessagesState):
        """Read tools run freely. Write tools need a 'y' from the human first."""
        last = state["messages"][-1]
        for tc in last.tool_calls:
            if tc["name"] in WRITE_TOOLS:
                answer = input(f"   ⚠️ Agent wants to run {tc['name']}({tc['args']}). "
                               "Allow? (y/n): ").strip().lower()
                if answer != "y":
                    print("   🛑 Action blocked by human.")
                    # Every tool call needs a reply, so tell the agent each one was declined
                    return {"messages": [
                        ToolMessage(content="The user declined this action. Do not retry it.",
                                    tool_call_id=t["id"])
                        for t in last.tool_calls
                    ]}
        return await tool_node.ainvoke(state)

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", guarded_tools)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    graph = builder.compile()

    print("\nAsk about your job applications (type 'quit' to exit).")
    while True:
        question = input("\n🧑 You: ").strip()
        if question.lower() in {"quit", "exit", ""}:
            break
        result = await graph.ainvoke({"messages": [HumanMessage(question)]},
                                     config={"recursion_limit": 12})
        for msg in result["messages"]:
            for tc in getattr(msg, "tool_calls", []) or []:
                print(f"   🔧 {tc['name']}({tc['args']})")
        print(f"🤖 Agent: {text_of(result['messages'][-1])}")


if __name__ == "__main__":
    asyncio.run(main())
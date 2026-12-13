# JobHunt Agent 🤖

A multi-agent AI system that finds real job openings, matches them to my profile and drafts an application email. Built step by step, from a hand-written agent loop to a LangGraph multi-agent system with a supervisor.

## What it does

1. **Job Finder** searches the live web (Tavily) for a current opening that matches the goal
2. **Resume Tailor** picks the 3 points from my profile that best fit that job
3. **Email Drafter** writes a short application email using only facts from my profile
4. **Supervisor** decides which agent works next, and when the work is done

Nothing is sent automatically. The email is only a draft, and a human approves or rejects it.

🎙️ **Voice interface:** you can also run the whole system by talking to it, in Hindi,
English or Hinglish, through **Disha** in my
[voice-receptionist](https://github.com/aryayas/voice-receptionist) project. She connects
over MCP (see [Voice interface](#voice-interface-over-mcp) below).

## Architecture

```mermaid
flowchart TD
    START([Start]) --> S{Supervisor}
    S -->|no job yet| JF[🔍 Job Finder<br/>web-search agent]
    S -->|job found| RT[📝 Resume Tailor]
    S -->|tips ready| ED[✉️ Email Drafter]
    S -->|all done| END([End])
    JF --> S
    RT --> S
    ED --> S
```

- **State:** named slots (`job`, `resume_tips`, `email`) that each agent fills
- **Routing:** the Supervisor returns structured output (Pydantic), so the graph routes reliably
- **Agent inside an agent:** the Job Finder is a complete LangGraph agent (LLM + web-search tool) reused as a single node

## How it evolved

| Step | File | What I built | What I learned |
|---|---|---|---|
| A0 | `a0_agent_loop.py` | ReAct loop in plain Python (Thought → Action → Observation) | How agents work without a framework |
| A1 | `a1_native_tools.py`, `a1_web_agent.py`, `tools.py` | Native function calling + live web search | Docstrings are tool descriptions; grounding answers in source URLs |
| A2 | `a2_langgraph_agent.py` | The same agent as a LangGraph `StateGraph` | State, nodes, conditional edges |
| A3 | `a3_multi_agent.py` | Supervisor + 3 specialist agents | Orchestration, structured output, testing with stub agents |
| A4 | `a4_human_in_loop.py` | Pause for human approval before anything is saved | LangGraph `interrupt()` and resuming with `Command` |
| A5 | `a5_memory.py`, `tracker.py`, `evals.py` | Job tracker in SQLite, checkpoints, self-checking email drafts | Long-term memory, code checks as guardrails |
| A6 | `a6_mcp_agent.py`, `tracker_mcp_server.py` | Tools served over MCP; write tools need a human "y" | Discovering tools at runtime, separating tools from agents |
| UI | `app.py` | Streamlit app with approve / edit / reject buttons, deployed | Human-in-the-loop as a product |

## Problems I hit and fixed

- **The agent guessed a salary.** It said one job "likely" paid the most because of the company's reputation, instead of calling the salary tool. Fixed by describing every tool to the model and adding a rule against guessing. Later, native tool calling removed the root cause.
- **The search crashed on a bad query.** Tavily rejected a query made only of `site:`
  operators, and the exception ended the whole run. `web_search` now returns the error to
  the agent, which rewrites its query.
- **Prints broke MCP.** Over stdio, stdout is the protocol channel, so the agents' progress
  prints are redirected; on Windows even stderr could be unusable, so the server also logs to a file.
- **The email agent called me a "recent graduate".** The Email Drafter had only seen the job and the resume tips, not my profile, so it filled the gap with an assumption. Fixed by grounding it in the full profile and adding a code-level check on email length, because prompts are requests while code checks are guarantees.

## Tech stack

Python · LangGraph · LangChain · Gemini API · Tavily · Pydantic

## Run it

```bash
git clone https://github.com/aryayas/jobhunt-agent.git
cd jobhunt-agent
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash
pip install -r requirements.txt
```

Create a `.env` file:

```
GEMINI_API_KEY=your_key
TAVILY_API_KEY=your_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Then run the multi-agent system:

```bash
python a3_multi_agent.py
```

## Roadmap

- [x] Agent loop from scratch (ReAct)
- [x] Native tool calling + live web search
- [x] LangGraph
- [x] Multi-agent orchestration with a supervisor
- [x] Human-in-the-loop approval before any action
- [x] Memory + application tracker (SQLite)
- [x] Tools through MCP
- [x] Streamlit UI, evals and deployment
- [x] Voice interface over MCP ([voice-receptionist](https://github.com/aryayas/voice-receptionist))

## Voice interface (over MCP)

`tracker_mcp_server.py` exposes JobHunt as MCP tools. Any MCP client can start it and use them:

| Tool | What it does |
|---|---|
| `list_applications`, `application_stats` | Read the tracker |
| `update_application_status` | Change one job's status |
| `find_job_and_draft_email` | Run the full multi-agent team (about a minute); the draft waits for review |
| `read_draft_email` | Get the waiting draft |
| `review_draft` | Approve (saved to `outbox/`, tracker updated) or reject |

The voice assistant in [voice-receptionist](https://github.com/aryayas/voice-receptionist)
starts this server with **this project's own Python**, so the two projects never share
dependencies. Write tools only run after a spoken "yes", checked in code.

## How I built it

I built this as a learning project, using Claude as a pair programmer and tutor. I ran, debugged and reviewed every step myself.

# JobHunt Agent 🤖

A multi-agent AI system that finds real job openings, matches them to my profile and drafts an application email. Built step by step, from a hand-written agent loop to a LangGraph multi-agent system with a supervisor.

## What it does

1. **Job Finder** searches the live web (Tavily) for a current opening that matches the goal
2. **Resume Tailor** picks the 3 points from my profile that best fit that job
3. **Email Drafter** writes a short application email using only facts from my profile
4. **Supervisor** decides which agent works next, and when the work is done

Nothing is sent automatically. The email is only a draft.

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

## Problems I hit and fixed

- **The agent guessed a salary.** It said one job "likely" paid the most because of the company's reputation, instead of calling the salary tool. Fixed by describing every tool to the model and adding a rule against guessing. Later, native tool calling removed the root cause.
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
- [ ] Human-in-the-loop approval before any action
- [ ] Memory + application tracker (SQLite)
- [ ] Tools through MCP
- [ ] Streamlit UI, evals and deployment

## How I built it

I built this as a learning project, using Claude as a pair programmer and tutor. I ran, debugged and reviewed every step myself.

# JobHunt Agent 🤖

A multi-agent AI system that finds real job openings, matches them to my profile, drafts an application email that checks and corrects itself, and waits for my approval before anything is saved. Built step by step, from a hand-written agent loop to a deployed LangGraph multi-agent app.

**🔗 Live demo:** [yash-jobhunt-agent.streamlit.app](https://yash-jobhunt-agent.streamlit.app/)
*The demo uses paid AI APIs, so running it needs a password. Ask me for it, or see the screenshot below.*

![JobHunt Agent review screen](screenshot.png)

🎙️ **Voice interface:** you can also run the whole system by talking to it, in Hindi,
English or Hinglish, through **Disha** in my
[voice-receptionist](https://github.com/aryayas/voice-receptionist) project. She connects
over MCP (see [Voice interface](#voice-interface-over-mcp) below).

## What it does

1. **Job Finder** searches the live web (Tavily) for a current opening that matches the goal, skipping jobs it has seen before
2. **Resume Tailor** picks the 3 points from my profile that best fit that job
3. **Email Drafter** writes a short application email using only facts from my profile, then runs automated quality checks on its own draft and rewrites it (up to 3 times) if any check fails
4. **Supervisor** decides which agent works next, and when the work is done
5. **Human review:** the graph pauses and shows me the draft. I approve, edit or reject it, and only an approved email is saved
6. **Memory:** a SQLite tracker records every job and my decision, and a paused review survives closing the app
7. **MCP tools:** the tracker and the whole agent team run as an MCP server, so any MCP client (my chat agent, or the Disha voice assistant) can list applications, start a job search and review the draft, with my permission for every change

Nothing is sent automatically.

## Architecture

```mermaid
flowchart TD
    START([Start]) --> S{Supervisor}
    S -->|no job yet| JF[🔍 Job Finder<br/>web-search agent + tracker]
    S -->|job found| RT[📝 Resume Tailor]
    S -->|tips ready| ED[✉️ Email Drafter<br/>draft → self-check → rewrite]
    S -->|email ready| HR[✋ Human Review<br/>approve / edit / reject]
    JF --> S
    RT --> S
    ED --> S
    HR -->|approved or edited| SV[💾 Save draft + update tracker]
    HR -->|rejected| END([End])
    SV --> END
```

- **State:** named slots (`job`, `resume_tips`, `email`, `approval`) that each agent fills
- **Routing:** the Supervisor returns structured output (Pydantic), so the graph routes reliably. The route to human review is a fixed edge, so a person always approves before any action
- **Agent inside an agent:** the Job Finder is a complete LangGraph agent (LLM + web-search tool) reused as a single node
- **Reflection:** the Email Drafter reuses the eval suite's code checks on its own draft and rewrites with targeted feedback
- **Human-in-the-loop:** `interrupt()` pauses the graph, a checkpointer saves its state, and `Command(resume=...)` continues it with my decision
- **Two kinds of memory:** a SQLite database (`tracker.py`) for long-term data, and LangGraph's `SqliteSaver` checkpointer for run state
- **Structured extraction:** a Pydantic model pulls role, company, location and URL out of free text so they can be stored

## Evals: testing non-deterministic output

AI output changes on every run, so `evals.py` tests **behaviour, not exact text**, across a dataset of real approved emails:

| Kind of check | Examples |
|---|---|
| **Code checks** (fast, free, reliable) | 60–180 words, names Bank of America, no "recent graduate", has a subject line, signed, job has a source URL, no skill-list sentence |
| **LLM-as-judge** (only where code can't help) | Does the email make any claim the profile doesn't support? |

What the evals taught me:
- **The first report said 95%.** It averaged checks. The honest metric is emails that pass **every** check, which was **43%**, including emails I had already approved by eye. Evals and human review catch different mistakes
- **The judge missed skill-list sentences,** so I moved that check into code. The first code version then flagged a good email (a false positive), so I based it on skill density instead of a simple count
- **Failures show evidence** (the exact sentence that failed), so every verdict can be checked in seconds
- **Two failing emails used almost the same sentence,** which revealed a habit of the drafter. I fixed it at the source (prompt rules + self-correction), not only in the test

## How it evolved

| Step | File | What I built | What I learned |
|---|---|---|---|
| A0 | `a0_agent_loop.py` | ReAct loop in plain Python (Thought → Action → Observation) | How agents work without a framework |
| A1 | `a1_native_tools.py`, `a1_web_agent.py`, `tools.py` | Native function calling + live web search | Docstrings are tool descriptions; grounding answers in source URLs |
| A2 | `a2_langgraph_agent.py` | The same agent as a LangGraph `StateGraph` | State, nodes, conditional edges |
| A3 | `a3_multi_agent.py` | Supervisor + 3 specialist agents | Orchestration, structured output, testing with stub agents |
| A4 | `a4_human_in_loop.py` | Pause for human approval before saving | `interrupt()`, checkpointing, testing every branch |
| A5 | `a5_memory.py`, `tracker.py` | SQLite job tracker, duplicate checks, resume after restart | Long-term vs short-term memory, parameterised SQL, failing safely |
| A6 | `tracker_mcp_server.py`, `a6_mcp_agent.py` | Job tracker exposed as an MCP server; chat agent discovers its tools | MCP, async, validation at the server boundary, permission gates on write tools |
| A7 | `app.py`, `evals.py` | Streamlit web app, eval suite, self-correcting drafts, deployment | Testing AI output, choosing honest metrics, shipping safely |
| Voice | `tracker_mcp_server.py` | The full agent team as MCP tools, driven by a voice assistant | Long-running tools over MCP, keeping two projects' dependencies apart |

## Problems I hit and fixed

- **The agent guessed a salary.** It said one job "likely" paid the most because of the company's reputation, instead of calling the salary tool. Fixed by describing every tool to the model and adding a rule against guessing. Later, native tool calling removed the root cause.
- **The email agent called me a "recent graduate".** The Email Drafter had only seen the job and the resume tips, not my profile, so it filled the gap with an assumption. Fixed by grounding it in the full profile and adding code-level checks, because prompts are requests while code checks are guarantees.
- **An empty edit was saved as "approved".** While testing every branch of the approval step, I chose "edit" and entered nothing, and the system saved a blank email. Fixed with two checks (defence in depth): the input asks again on empty text, and the review step refuses to approve an empty email.
- **A runaway search crashed the whole program.** The inner search agent hit its step limit. The guardrail worked, but the exception took everything down. Fixed by catching the error and retrying up to 3 times, then stopping with a clear message. The crash also revealed that a failed run could be mistaken for a paused review, so the program now resumes only runs paused at the human-review step.
- **The MCP agent changed my data without being asked.** I asked it to mark a job as "ghosted", which isn't a valid status. The server refused correctly, but the agent then picked "rejected" by itself and updated the job. Fixed with a prompt rule (ask, never substitute) and a code-level gate: read tools run freely, while write tools need my "y" before they run.
- **The search crashed on a bad query.** Tavily rejected a query made only of `site:` operators, and the exception ended the whole run. `web_search` now returns the error to the agent, which rewrites its query.
- **Prints broke MCP.** Over stdio, stdout is the protocol channel, so the agents' progress prints are redirected; on Windows even stderr could be unusable, so the server also logs to a file.

## Known limitations

- **The LLM judge can be inconsistent.** The model used here ignores the temperature setting, so the same email can get different verdicts on different runs. Hard rules are code checks for this reason; majority voting or a different judge model would make the fact-check more reliable
- **Search results can be stale.** Listings returned by web search may have closed, so every link should be opened before applying
- **The online demo starts with an empty tracker,** because the cloud machine is separate from my laptop, and the free hosting tier resets storage when the app restarts
- **Single user.** The tracker and checkpoints are local SQLite files, not a shared database

## Tech stack

Python · LangGraph · LangChain · Gemini API · Tavily · MCP · SQLite · Pydantic · Streamlit

## Run it locally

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

| Command | What it does |
|---|---|
| `streamlit run app.py` | Web app: find a job, review the draft, approve or reject |
| `python a5_memory.py` | The same system in the terminal |
| `python a6_mcp_agent.py` | Chat with your tracker over MCP (e.g. "How many jobs have I approved?") |
| `python evals.py` | Grade every approved email in `outbox/` |
| `python tracker.py` | List every tracked job and its status |

## Roadmap

- [x] Agent loop from scratch (ReAct)
- [x] Native tool calling + live web search
- [x] LangGraph
- [x] Multi-agent orchestration with a supervisor
- [x] Human-in-the-loop approval before any action
- [x] Memory + application tracker (SQLite)
- [x] Tools through MCP
- [x] Streamlit web app, evals, self-correcting drafts and deployment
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

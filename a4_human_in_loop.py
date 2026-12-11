import os
from datetime import datetime
from typing import Literal, TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

# Reuse your A2 agent as the Job Finder
from a2_langgraph_agent import graph as job_search_agent, text_of

load_dotenv()
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

with open("my_profile.txt", encoding="utf-8") as f:
    PROFILE = f.read()


# ---------- 1. STATE (new slot: approval) ----------
class JobHuntState(TypedDict, total=False):
    goal: str
    job: str
    resume_tips: str
    email: str
    approval: str      # "approved" or "rejected", set by the HUMAN
    next: str


# ---------- 2. SUPERVISOR ----------
class Route(BaseModel):
    next: Literal["job_finder", "resume_tailor", "email_drafter", "FINISH"] = Field(
        description="The ONE worker to run next, or FINISH when everything is done")
    reason: str = Field(description="One short sentence explaining the choice")


SUPERVISOR_PROMPT = """You are the supervisor of a job-application team.
Workers:
- job_finder: finds one real job opening that matches the goal
- resume_tailor: picks which resume points to highlight for that job (needs a job first)
- email_drafter: writes a short application email (needs a job AND resume tips first)
Look at what is already done and choose the ONE next worker.
Choose FINISH only when the job, resume tips and email are all done."""

router = llm.with_structured_output(Route)


def supervisor(state: JobHuntState):
    status = (f"Goal: {state['goal']}\n"
              f"Job found: {'YES' if state.get('job') else 'NO'}\n"
              f"Resume tips written: {'YES' if state.get('resume_tips') else 'NO'}\n"
              f"Email drafted: {'YES' if state.get('email') else 'NO'}")
    decision = router.invoke([("system", SUPERVISOR_PROMPT), ("human", status)])
    print(f"\n🧭 Supervisor → {decision.next}   ({decision.reason})")
    return {"next": decision.next}


# ---------- 3. WORKERS ----------
def job_finder(state: JobHuntState):
    print("   🔍 Job Finder searching the live web...")
    request = (f"{state['goal']}. Find exactly ONE current opening. Reply with: "
               "Role, Company, Location, URL, and 3 key requirements from the posting.")
    result = job_search_agent.invoke(
        {"messages": [HumanMessage(request)]}, config={"recursion_limit": 10})
    job = text_of(result["messages"][-1])
    print(f"   → {job[:200]}...")
    return {"job": job}


def resume_tailor(state: JobHuntState):
    print("   📝 Resume Tailor matching your profile to the job...")
    prompt = f"""You are a career coach.

JOB:
{state['job']}

CANDIDATE PROFILE:
{PROFILE}

Pick the 3 points from the profile that best match this job.
For each: quote the point, then one line on why it fits.
Use ONLY facts from the profile. Never invent experience or skills."""
    return {"resume_tips": text_of(llm.invoke(prompt))}


def email_drafter(state: JobHuntState):
    print("   ✉️ Email Drafter writing the application email...")
    prompt = f"""Write a short job application email with a subject line.

JOB:
{state['job']}

CANDIDATE PROFILE (the ONLY source of facts about the candidate):
{PROFILE}

POINTS TO HIGHLIGHT:
{state['resume_tips']}

Rules:
- Under 150 words for the body.
- Use ONLY facts from the profile. Never invent or assume anything
  (e.g. do NOT call the candidate a fresher or recent graduate).
- Name Bank of America explicitly when mentioning work experience.
- Write naturally. Do NOT paste a list of skills.
- End with a polite request for a short conversation. Sign off as Yash Arya."""
    email = text_of(llm.invoke(prompt))
    words = len(email.split())
    if words > 180:
        print(f"   ⚠️ Email is {words} words. Too long, consider re-running.")
    return {"email": email}


# ---------- 4. HUMAN REVIEW + SAVE ----------
def human_review(state: JobHuntState):
    """PAUSES the graph. Whatever the human resumes with comes back from interrupt()."""
    # Keep interrupt() FIRST: when the graph resumes, this node re-runs from the top.
    decision = interrupt({"email": state["email"]})

    if decision["action"] == "approve":
        print("   ✅ Human approved the email.")
        return {"approval": "approved"}

    if decision["action"] == "edit":
        edited = decision.get("text", "").strip()
        if not edited:                                   # layer 2: never approve an empty email
            print("   ⛔ Edited email was empty. Not approved.")
            return {"approval": "rejected"}
        print("   ✏️ Human edited the email.")
        return {"email": edited, "approval": "approved"}

    print("   ❌ Human rejected the email.")
    return {"approval": "rejected"}


def save_draft(state: JobHuntState):
    """The 'action' step. It only runs after human approval."""
    os.makedirs("outbox", exist_ok=True)
    path = f"outbox/email_{datetime.now():%Y%m%d_%H%M%S}.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"JOB:\n{state['job']}\n\n{'=' * 40}\n\nEMAIL:\n{state['email']}\n")
    print(f"   💾 Approved email saved to {path}")
    return {}


# ---------- 5. GRAPH ----------
builder = StateGraph(JobHuntState)
for name, fn in [("supervisor", supervisor), ("job_finder", job_finder),
                 ("resume_tailor", resume_tailor), ("email_drafter", email_drafter),
                 ("human_review", human_review), ("save_draft", save_draft)]:
    builder.add_node(name, fn)

builder.add_edge(START, "supervisor")
builder.add_conditional_edges(
    "supervisor",
    lambda state: state["next"],
    {"job_finder": "job_finder",
     "resume_tailor": "resume_tailor",
     "email_drafter": "email_drafter",
     "FINISH": "human_review"},          # FIXED edge: a human ALWAYS reviews before any action
)
for worker in ["job_finder", "resume_tailor", "email_drafter"]:
    builder.add_edge(worker, "supervisor")

builder.add_conditional_edges(
    "human_review",
    lambda state: "save_draft" if state.get("approval") == "approved" else END,
    {"save_draft": "save_draft", END: END},
)
builder.add_edge("save_draft", END)

# The checkpointer saves state, which is what makes pausing and resuming possible
graph = builder.compile(checkpointer=MemorySaver())


# ---------- 6. RUN: with a human in the loop ----------
def ask_human() -> dict | None:
    choice = input("\n👉 Type approve / edit / reject: ").strip().lower()
    if choice == "approve":
        return {"action": "approve"}
    if choice == "reject":
        return {"action": "reject"}
    if choice == "edit":
        print("Paste or type your edited email. Type END on its own line to finish:")
        lines = []
        while (line := input()) != "END":
            lines.append(line)
        text = "\n".join(lines).strip()
        if not text:                                     # layer 1: catch empty input early
            print("⚠️ The edited email is empty. Please try again.")
            return None
        return {"action": "edit", "text": text}
    print("Please type exactly: approve, edit or reject.")
    return None


if __name__ == "__main__":
    # thread_id identifies THIS run, so the checkpointer knows which saved state to resume
    config = {"configurable": {"thread_id": "jobhunt-run-1"}, "recursion_limit": 20}

    graph.invoke(
        {"goal": "Find one entry-level AI Engineer or QA Automation job in India "
                 "for 0-2 years of experience"},
        config,
    )

    # While the graph is paused (it has a 'next' node waiting), ask the human
    while graph.get_state(config).next:
        state = graph.get_state(config).values
        print("\n\n================ ✋ HUMAN REVIEW NEEDED ================")
        print("JOB:\n" + state.get("job", "")[:500])
        print("\n---------------- DRAFT EMAIL ----------------")
        print(state.get("email", ""))

        decision = ask_human()
        if decision is None:
            continue                                  # invalid or empty input: ask again
        graph.invoke(Command(resume=decision), config)  # RESUME the paused graph

    final = graph.get_state(config).values
    print(f"\n🏁 Done. Approval status: {final.get('approval', 'n/a')}")
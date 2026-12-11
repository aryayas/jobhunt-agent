import os
import sqlite3
from datetime import datetime
from typing import Literal, TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command
from langgraph.errors import GraphRecursionError

import tracker                                            # long-term memory (jobhunt.db)
from a2_langgraph_agent import graph as job_search_agent, text_of

load_dotenv()
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

with open("my_profile.txt", encoding="utf-8") as f:
    PROFILE = f.read()

GOAL = ("Find one entry-level AI Engineer or QA Automation job in India "
        "for 0-2 years of experience")


# ---------- 1. STATE ----------
class JobHuntState(TypedDict, total=False):
    goal: str
    job: str
    job_url: str       # used to track the job in the database
    resume_tips: str
    email: str
    approval: str
    next: str


# ---------- 2. STRUCTURED OUTPUT: routing + extraction ----------
class Route(BaseModel):
    next: Literal["job_finder", "resume_tailor", "email_drafter", "FINISH"] = Field(
        description="The ONE worker to run next, or FINISH when everything is done")
    reason: str = Field(description="One short sentence explaining the choice")


class JobInfo(BaseModel):
    """Clean fields pulled out of the Job Finder's free-text answer."""
    role: str = Field(description="Job title")
    company: str = Field(description="Company name")
    location: str = Field(description="City or Remote")
    url: str = Field(description="The job posting URL, exactly as written; empty if none")


router = llm.with_structured_output(Route)
extractor = llm.with_structured_output(JobInfo)

SUPERVISOR_PROMPT = """You are the supervisor of a job-application team.
Workers:
- job_finder: finds one real job opening that matches the goal
- resume_tailor: picks which resume points to highlight for that job (needs a job first)
- email_drafter: writes a short application email (needs a job AND resume tips first)
Look at what is already done and choose the ONE next worker.
Choose FINISH only when the job, resume tips and email are all done."""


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
    """Finds a job the tracker has NOT seen before. Tries up to 3 times, never crashes."""
    job, info = "", None
    for attempt in range(1, 4):
        seen = tracker.seen_urls()
        print(f"   🔍 Job Finder: attempt {attempt} ({len(seen)} jobs already in tracker)")

        request = (f"{state['goal']}. Find exactly ONE current opening. Reply with: "
                   "Role, Company, Location, URL, and 3 key requirements from the posting. "
                   "Pick the best match from your first good search; don't keep searching.")
        if seen:
            request += ("\nDo NOT suggest any of these already-seen job URLs:\n"
                        + "\n".join(list(seen)[:20]))

        try:
            result = job_search_agent.invoke(
                {"messages": [HumanMessage(request)]}, config={"recursion_limit": 16})
        except GraphRecursionError:
            print("   ⏱️ Search took too many steps. Trying again...")
            continue                                 # graceful: retry, don't crash

        job = text_of(result["messages"][-1])
        info = extractor.invoke(f"Extract the job details from this text:\n\n{job}")

        if info.url and info.url in seen:            # check in CODE, not just the prompt
            print(f"   ♻️ Duplicate found ({info.company}). Searching again...")
            continue

        tracker.add_job(info.role, info.company, info.location, info.url)
        print(f"   → NEW: {info.role} @ {info.company} ({info.location})")
        return {"job": job, "job_url": info.url}

    if job and info:
        print("   ⚠️ Only duplicates found after 3 attempts. Using the last result.")
        return {"job": job, "job_url": info.url}

    # Nothing usable after 3 attempts: stop clearly instead of looping forever
    raise RuntimeError("Job Finder couldn't find a job after 3 attempts. Please try again later.")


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


# ---------- 4. HUMAN REVIEW + SAVE (updates the tracker) ----------
def human_review(state: JobHuntState):
    # Keep interrupt() FIRST: when the graph resumes, this node re-runs from the top.
    decision = interrupt({"email": state["email"]})
    url = state.get("job_url", "")

    if decision["action"] == "approve":
        print("   ✅ Human approved the email.")
        tracker.update_status(url, "approved")
        return {"approval": "approved"}

    if decision["action"] == "edit":
        edited = decision.get("text", "").strip()
        if not edited:
            print("   ⛔ Edited email was empty. Not approved.")
            tracker.update_status(url, "rejected")
            return {"approval": "rejected"}
        print("   ✏️ Human edited the email.")
        tracker.update_status(url, "approved")
        return {"email": edited, "approval": "approved"}

    print("   ❌ Human rejected the email.")
    tracker.update_status(url, "rejected")
    return {"approval": "rejected"}


def save_draft(state: JobHuntState):
    os.makedirs("outbox", exist_ok=True)
    path = f"outbox/email_{datetime.now():%Y%m%d_%H%M%S}.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"JOB:\n{state['job']}\n\n{'=' * 40}\n\nEMAIL:\n{state['email']}\n")
    print(f"   💾 Approved email saved to {path}")
    return {}


# ---------- 5. GRAPH (checkpointer saves to DISK) ----------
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
     "FINISH": "human_review"},
)
for worker in ["job_finder", "resume_tailor", "email_drafter"]:
    builder.add_edge(worker, "supervisor")

builder.add_conditional_edges(
    "human_review",
    lambda state: "save_draft" if state.get("approval") == "approved" else END,
    {"save_draft": "save_draft", END: END},
)
builder.add_edge("save_draft", END)

checkpoint_conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
graph = builder.compile(checkpointer=SqliteSaver(checkpoint_conn))


# ---------- 6. RUN: resume a paused review, or start a new run ----------
THREAD_FILE = ".last_thread"


def get_thread_id():
    """Resume ONLY if the last run is paused at human_review. Otherwise start fresh."""
    if os.path.exists(THREAD_FILE):
        with open(THREAD_FILE) as f:
            last = f.read().strip()
        if last and "human_review" in graph.get_state({"configurable": {"thread_id": last}}).next:
            print(f"⏸️ Found a paused review from an earlier run ({last}). Resuming it.")
            return last, True
    new = f"run-{datetime.now():%Y%m%d_%H%M%S}"
    with open(THREAD_FILE, "w") as f:
        f.write(new)
    return new, False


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
        if not text:
            print("⚠️ The edited email is empty. Please try again.")
            return None
        return {"action": "edit", "text": text}
    print("Please type exactly: approve, edit or reject.")
    return None


if __name__ == "__main__":
    thread_id, resuming = get_thread_id()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}

    try:
        if not resuming:
            graph.invoke({"goal": GOAL}, config)

        while graph.get_state(config).next:
            state = graph.get_state(config).values
            print("\n\n================ ✋ HUMAN REVIEW NEEDED ================")
            print("JOB:\n" + state.get("job", "")[:500])
            print("\n---------------- DRAFT EMAIL ----------------")
            print(state.get("email", ""))

            decision = ask_human()
            if decision is None:
                continue
            graph.invoke(Command(resume=decision), config)

        final = graph.get_state(config).values
        print(f"\n🏁 Done. Approval status: {final.get('approval', 'n/a')}")
        print("📋 See all tracked jobs with:  python tracker.py")

    except RuntimeError as e:
        print(f"\n⚠️ {e}")              # a clear message instead of a long traceback
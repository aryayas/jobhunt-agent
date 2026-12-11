import os
from typing import Literal, TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END

# Reuse your A2 agent as the Job Finder!
from a2_langgraph_agent import graph as job_search_agent, text_of

load_dotenv()
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

with open("my_profile.txt", encoding="utf-8") as f:
    PROFILE = f.read()


# ---------- 1. STATE ----------
class JobHuntState(TypedDict, total=False):
    goal: str
    job: str
    resume_tips: str
    email: str
    next: str


# ---------- 2. SUPERVISOR (structured output) ----------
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


# ---------- 3. REAL WORKERS ----------
def job_finder(state: JobHuntState):
    """Agent inside an agent: runs the whole A2 graph as one step."""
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
    tips = text_of(llm.invoke(prompt))
    return {"resume_tips": tips}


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

    # Guardrail: check the rule in CODE, don't just trust the prompt
    words = len(email.split())
    if words > 180:
        print(f"   ⚠️ Email is {words} words. Too long, consider re-running.")
    return {"email": email}


# ---------- 4. GRAPH ----------
builder = StateGraph(JobHuntState)
builder.add_node("supervisor", supervisor)
builder.add_node("job_finder", job_finder)
builder.add_node("resume_tailor", resume_tailor)
builder.add_node("email_drafter", email_drafter)

builder.add_edge(START, "supervisor")
builder.add_conditional_edges(
    "supervisor",
    lambda state: state["next"],
    {"job_finder": "job_finder",
     "resume_tailor": "resume_tailor",
     "email_drafter": "email_drafter",
     "FINISH": END},
)
for worker in ["job_finder", "resume_tailor", "email_drafter"]:
    builder.add_edge(worker, "supervisor")

graph = builder.compile()


if __name__ == "__main__":
    final = graph.invoke(
        {"goal": "Find one entry-level AI Engineer or QA Automation job in India "
                 "for 0-2 years of experience"},
        config={"recursion_limit": 15},
    )
    print("\n\n================ 🔍 JOB ================\n" + final.get("job", ""))
    print("\n================ 📝 RESUME TIPS ================\n" + final.get("resume_tips", ""))
    print("\n================ ✉️ EMAIL ================\n" + final.get("email", ""))
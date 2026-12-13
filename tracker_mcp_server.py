# tracker_mcp_server.py: exposes JobHunt as MCP tools any MCP client can use.
# Used by a6_mcp_agent.py, and by the voice interface in the voice-receptionist project.
# ⚠️ Never use print() in this file: over stdio, stdout IS the protocol channel.
#    The agents' own prints are redirected to SafeLog (stderr + mcp_server.log).
import contextlib
import os
import sys
from datetime import datetime

from mcp.server.fastmcp import FastMCP

# a5_memory opens my_profile.txt and checkpoints.db by RELATIVE path, and an MCP
# client may start us from any folder. So always work from this file's folder.
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
LOG_PATH = os.path.join(HERE, "mcp_server.log")


class SafeLog:
    """Where the agents' progress prints go.

    Always appended to mcp_server.log, and copied to the real stderr only if that
    works. On Windows the stderr handle a client gives us can be unusable, and a
    plain print() then crashes the whole tool with "[Errno 9] Bad file descriptor".
    """

    def __init__(self, stderr):
        self.stderr = stderr
        self.file = open(LOG_PATH, "a", encoding="utf-8", buffering=1)  # line-buffered

    def write(self, text):
        self.file.write(text)
        try:
            if self.stderr is not None:
                self.stderr.write(text)
        except (OSError, ValueError, UnicodeError):
            self.stderr = None                     # broken: stop trying, keep the file
        return len(text)

    def flush(self):
        self.file.flush()
        try:
            if self.stderr is not None:
                self.stderr.flush()
        except (OSError, ValueError):
            self.stderr = None

    def isatty(self):
        return False


# Replace stderr BEFORE anything else uses it (FastMCP's logging, warnings, the agents)
sys.stderr = SafeLog(sys.__stderr__)

import tracker  # noqa: E402

mcp = FastMCP("jobhunt-tracker")
VOICE_THREAD_FILE = os.path.join(HERE, ".voice_thread")


# ---------------------------------------------------------------- tracker tools
@mcp.tool()
def list_applications(status: str = "") -> list[dict]:
    """List tracked job applications, newest first.

    Args:
        status: Optional filter: found, approved, rejected, applied, interview or offer.
                Leave empty to list all.
    """
    rows = tracker.list_applications()
    if status:
        rows = [r for r in rows if r["status"] == status.lower().strip()]
    return [{k: r[k] for k in ("id", "role", "company", "location", "status", "url")}
            for r in rows]


@mcp.tool()
def application_stats() -> dict:
    """Count tracked applications by status, e.g. {"approved": 3, "rejected": 1}."""
    return tracker.stats()


@mcp.tool()
def update_application_status(job_id: int, status: str) -> str:
    """Change the status of one application.

    Args:
        job_id: The id of the job (get it from list_applications first).
        status: One of: found, approved, rejected, applied, interview, offer.
    """
    status = status.lower().strip()
    if status not in tracker.STATUSES:                     # validate at the server boundary
        return f"Error: '{status}' is not a valid status. Use one of: {', '.join(tracker.STATUSES)}."
    if tracker.update_status_by_id(job_id, status):
        return f"Job #{job_id} is now '{status}'."
    return f"Error: no job with id {job_id}."


# ---------------------------------------------------------------- the multi-agent team
def _load_graph():
    """Import the full system lazily: it's heavy, and the tracker tools don't need it."""
    with contextlib.redirect_stdout(sys.stderr):           # keep stdout clean for MCP
        from a5_memory import GOAL, graph
    return graph, GOAL


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}


def _last_voice_thread() -> str:
    if not os.path.exists(VOICE_THREAD_FILE):
        return ""
    with open(VOICE_THREAD_FILE, encoding="utf-8") as f:
        return f.read().strip()


def _summary(graph, thread_id: str) -> dict:
    """A short, speakable description of where a run stands."""
    snapshot = graph.get_state(_config(thread_id))
    values = snapshot.values
    email = values.get("email", "")
    subject = next((line.split(":", 1)[1].strip() for line in email.splitlines()
                    if line.lower().startswith("subject")), "")
    job = next((r for r in tracker.list_applications() if r["url"] == values.get("job_url")), {})
    return {
        "thread_id": thread_id,
        "waiting_for_review": "human_review" in snapshot.next,
        "approval": values.get("approval", ""),
        "role": job.get("role", ""), "company": job.get("company", ""),
        "location": job.get("location", ""), "job_id": job.get("id"),
        "email_subject": subject,
        "email_words": len(email.split()),
        "email_warning": values.get("email_warning", ""),
    }


@mcp.tool()
def find_job_and_draft_email(goal: str = "") -> dict:
    """Run the full JobHunt team: find a NEW matching job, pick resume points, and draft an
    application email. Takes about a minute. Nothing is approved or sent: the draft waits
    for the user's review (see read_draft_email and review_draft).

    Args:
        goal: What kind of job to look for. Leave empty to use the default goal.
    """
    graph, default_goal = _load_graph()
    thread_id = f"voice-{datetime.now():%Y%m%d_%H%M%S}"
    try:
        with contextlib.redirect_stdout(sys.stderr):       # the agents print progress
            graph.invoke({"goal": goal.strip() or default_goal}, _config(thread_id))
    except RuntimeError as e:                              # e.g. no job after 3 attempts
        return {"error": str(e)}
    with open(VOICE_THREAD_FILE, "w", encoding="utf-8") as f:
        f.write(thread_id)
    return _summary(graph, thread_id)


@mcp.tool()
def read_draft_email() -> dict:
    """Get the full draft email from the latest search, so it can be read to the user."""
    thread_id = _last_voice_thread()
    if not thread_id:
        return {"error": "No draft yet. Run find_job_and_draft_email first."}
    graph, _ = _load_graph()
    values = graph.get_state(_config(thread_id)).values
    return {**_summary(graph, thread_id), "email": values.get("email", "")}


@mcp.tool()
def review_draft(action: str) -> dict:
    """Approve or reject the draft email that is waiting for review. "approve" saves it to
    the outbox and marks the job approved in the tracker; "reject" discards it.
    Only call this when the user has clearly decided.

    Args:
        action: "approve" or "reject".
    """
    action = action.lower().strip()
    if action not in ("approve", "reject"):
        return {"error": "action must be 'approve' or 'reject'. Edits need the web app."}
    thread_id = _last_voice_thread()
    if not thread_id:
        return {"error": "No draft yet. Run find_job_and_draft_email first."}
    graph, _ = _load_graph()
    from langgraph.types import Command
    if "human_review" not in graph.get_state(_config(thread_id)).next:
        return {"error": "No draft is waiting for review (it was already approved or rejected)."}
    with contextlib.redirect_stdout(sys.stderr):
        graph.invoke(Command(resume={"action": action}), _config(thread_id))
    return _summary(graph, thread_id)


if __name__ == "__main__":
    mcp.run()          # stdio transport: the client starts this script and talks over stdin/stdout

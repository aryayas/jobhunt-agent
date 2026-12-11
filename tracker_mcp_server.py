# tracker_mcp_server.py: exposes the job tracker as MCP tools any MCP client can use.
# ⚠️ Never use print() in this file: over stdio, stdout IS the protocol channel.
from mcp.server.fastmcp import FastMCP
import tracker

mcp = FastMCP("jobhunt-tracker")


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


if __name__ == "__main__":
    mcp.run()          # stdio transport: the client starts this script and talks over stdin/stdout
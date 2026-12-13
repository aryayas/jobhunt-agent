# tools.py: the "hands" of the agent. The LLM reads each docstring to decide when to use a tool.
import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()
_tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

FAKE_JOBS = [
    {"title": "AI Engineer", "company": "FinStack", "city": "Bengaluru", "min_exp": 1},
    {"title": "Agentic AI Engineer", "company": "VoiceLoop", "city": "Remote", "min_exp": 0},
    {"title": "AI Solutions Engineer", "company": "BankGCC", "city": "Mumbai", "min_exp": 2},
    {"title": "Data Analyst", "company": "RetailCo", "city": "Jaipur", "min_exp": 1},
]

COMPANY_INFO = {
    "FinStack": "Fintech startup, ~200 people, builds AI for lending decisions.",
    "VoiceLoop": "Voice AI startup building Hindi/English call agents.",
    "BankGCC": "Global bank's tech centre, automating operations with AI agents.",
}

SALARIES = {
    "AI Engineer": "₹10–18 LPA",
    "Agentic AI Engineer": "₹8–15 LPA",
    "AI Solutions Engineer": "₹15–25 LPA",
    "Data Analyst": "₹5–9 LPA",
}


def search_jobs(keyword: str, max_exp: int) -> list:
    """Search job listings by title keyword.

    Args:
        keyword: A word to look for in the job title, e.g. "AI" or "Analyst".
        max_exp: The maximum years of experience the candidate has.

    Returns:
        A list of matching jobs, each with title, company, city and min_exp.
    """
    return [j for j in FAKE_JOBS
            if keyword.lower() in j["title"].lower() and j["min_exp"] <= max_exp]


def get_company_info(company: str) -> str:
    """Get a short description of a company.

    Args:
        company: The exact company name, e.g. "FinStack".

    Returns:
        A one-line description, or a message saying no info was found.
    """
    return COMPANY_INFO.get(company, "No info found for this company.")


def get_salary_range(title: str) -> str:
    """Get the salary range for a job title.

    Args:
        title: The exact job title, e.g. "AI Engineer".

    Returns:
        The salary range in LPA, or a message saying no data is available.
    """
    return SALARIES.get(title, "Salary data not available.")

def web_search(query: str) -> list:
    """Search the live web for current information, such as real job openings.

    Args:
        query: A specific search query, e.g. "Agentic AI Engineer jobs India 0-2 years experience".

    Returns:
        Up to 5 results, each with title, url and a short snippet of the page text,
        or a single {"error": ...} item if the search failed.
    """
    try:
        response = _tavily.search(query=query, max_results=5)
    except Exception as e:
        # Return the error to the agent instead of crashing the whole run, so it can
        # fix its query (e.g. Tavily rejects a query that is ONLY "site:..." operators).
        return [{"error": f"Search failed: {str(e).rstrip('.')}. Rewrite the query with real search words "
                          "(job title, skills, location) and try again."}]
    return [
        {"title": r["title"], "url": r["url"], "snippet": r["content"][:300]}
        for r in response["results"]
    ]
import os, json, re
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# ---------- 1. TOOLS: plain Python functions ----------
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

def search_jobs(keyword: str, max_exp: int) -> list:
    """Jobs whose title contains keyword and need <= max_exp years of experience."""
    return [j for j in FAKE_JOBS
            if keyword.lower() in j["title"].lower() and j["min_exp"] <= max_exp]

def get_company_info(company: str) -> str:
    return COMPANY_INFO.get(company, "No info found for this company.")

def get_salary_range(title: str) -> str:
    salaries = {
        "AI Engineer": "₹10–18 LPA",
        "Agentic AI Engineer": "₹8–15 LPA",
        "AI Solutions Engineer": "₹15–25 LPA",
        "Data Analyst": "₹5–9 LPA",
    }
    return salaries.get(title, "Salary data not available.")

TOOLS = {
    "search_jobs": search_jobs,
    "get_company_info": get_company_info,
    "get_salary_range": get_salary_range,
}

# ---------- 2. INSTRUCTIONS: teach the LLM the rules ----------
SYSTEM_PROMPT = """You are a job-hunt assistant. You can use these tools:

1. search_jobs(keyword: str, max_exp: int) -> list of matching jobs
2. get_company_info(company: str) -> short company description
3. get_salary_range(title: str) -> salary range for a job title

On EVERY turn, reply with ONLY one JSON object and nothing else:
- To use a tool:  {"thought": "...", "tool": "<tool name>", "args": {...}}
- When finished:  {"thought": "...", "final_answer": "..."}

Use one tool per turn. Never invent tool results.
NEVER guess facts like salaries or company details. If a tool exists
for it, you MUST call the tool. If no tool has the answer, say you don't know."""

def parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)   # handles ```json fences
    if not match:
        raise ValueError(f"No JSON found in reply: {text}")
    return json.loads(match.group(0))

# ---------- 3. THE LOOP: this is the "agent" ----------
def run_agent(user_goal: str, max_steps: int = 10):
    history = f"{SYSTEM_PROMPT}\n\nUSER GOAL: {user_goal}\n"

    for step in range(1, max_steps + 1):
        reply = client.models.generate_content(model=MODEL, contents=history).text
        action = parse_json(reply)
        print(f"\n--- Step {step} ---")
        print(f"🤔 Thought: {action.get('thought')}")

        if "final_answer" in action:                      # stop condition
            print(f"\n✅ FINAL ANSWER:\n{action['final_answer']}")
            return action["final_answer"]

        tool_name, args = action.get("tool"), action.get("args", {})
        print(f"🔧 Action: {tool_name}({args})")

        if tool_name in TOOLS:
            try:
                result = TOOLS[tool_name](**args)
            except Exception as e:
                result = f"Error: {e}"                    # errors become observations
        else:
            result = f"Error: unknown tool '{tool_name}'"

        print(f"👀 Observation: {result}")
        history += f"\nASSISTANT: {reply}\nOBSERVATION: {json.dumps(result, ensure_ascii=False)}\n"

    print("\n⚠️ Stopped: reached max steps without a final answer.")

if __name__ == "__main__":
    run_agent("Find all AI jobs needing up to 2 years of experience. "
              "Which one pays the most, and what does that company do?")
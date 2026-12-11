import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from tools import web_search

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

TOOL_FUNCTIONS = [web_search]
TOOLS = {f.__name__: f for f in TOOL_FUNCTIONS}

SYSTEM_PROMPT = """You are a job-hunt assistant that finds REAL, current job openings.
Rules:
- Use web_search for any facts about jobs or companies. You may search more than once.
- Only report jobs that appear in the search results. Never invent a job, company or salary.
- For every job, include the source URL exactly as it appears in the results.
- If the results are unclear or don't match the request, say so honestly."""

config = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT,
    tools=TOOL_FUNCTIONS,
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)


def run_agent(user_goal: str, max_steps: int = 6):
    contents = [types.Content(role="user", parts=[types.Part(text=user_goal)])]

    for step in range(1, max_steps + 1):
        response = client.models.generate_content(
            model=MODEL, contents=contents, config=config
        )
        calls = response.function_calls

        if not calls:
            print(f"\n✅ FINAL ANSWER:\n{response.text}")
            return response.text

        contents.append(response.candidates[0].content)

        for call in calls:
            args = dict(call.args)
            print(f"\n--- Step {step} ---")
            print(f"🔧 Action: {call.name}({args})")
            try:
                result = TOOLS[call.name](**args)
            except Exception as e:
                result = f"Error: {e}"
            print(f"👀 Observation: {len(result) if isinstance(result, list) else 0} results")
            if isinstance(result, list):
                for r in result:
                    print(f"   • {r['title'][:70]}  ->  {r['url']}")

            contents.append(types.Content(
                role="user",
                parts=[types.Part.from_function_response(
                    name=call.name, response={"result": result}
                )],
            ))

    print("\n⚠️ Stopped: reached max steps without a final answer.")


if __name__ == "__main__":
    run_agent("Find 3 current job openings in India for 'AI Engineer' or "
              "'Agentic AI Engineer' suitable for 0-2 years of experience. "
              "For each, give the company, location and link.")
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from tools import search_jobs, get_company_info, get_salary_range

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# The tools the agent can use. The SDK reads their names, type hints and docstrings.
TOOL_FUNCTIONS = [search_jobs, get_company_info, get_salary_range]
TOOLS = {f.__name__: f for f in TOOL_FUNCTIONS}   # name -> function lookup

SYSTEM_PROMPT = """You are a job-hunt assistant. Always use the tools to get facts.
NEVER guess salaries or company details. If no tool has the answer, say you don't know."""

config = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT,
    tools=TOOL_FUNCTIONS,
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)


def run_agent(user_goal: str, max_steps: int = 10):
    # The conversation so far. The model has no memory, so we send all of it every time.
    contents = [types.Content(role="user", parts=[types.Part(text=user_goal)])]

    for step in range(1, max_steps + 1):
        response = client.models.generate_content(
            model=MODEL, contents=contents, config=config
        )
        calls = response.function_calls

        # No tool calls means the model is finished and has written its answer
        if not calls:
            print(f"\n✅ FINAL ANSWER:\n{response.text}")
            return response.text

        # Remember what the model asked for, so the next turn has the full story
        contents.append(response.candidates[0].content)

        # Run every tool the model asked for (there can be several at once)
        for call in calls:
            args = dict(call.args)
            print(f"\n--- Step {step} ---")
            print(f"🔧 Action: {call.name}({args})")
            try:
                result = TOOLS[call.name](**args)
            except Exception as e:
                result = f"Error: {e}"          # errors go back to the model as observations
            print(f"👀 Observation: {result}")

            # Send the tool's result back to the model
            contents.append(types.Content(
                role="user",
                parts=[types.Part.from_function_response(
                    name=call.name, response={"result": result}
                )],
            ))

    print("\n⚠️ Stopped: reached max steps without a final answer.")


if __name__ == "__main__":
    run_agent("Find all AI jobs needing up to 2 years of experience. "
              "Which one pays the most, and what does that company do?")
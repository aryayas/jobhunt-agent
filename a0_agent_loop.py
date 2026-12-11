import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL = "gemini-2.5-flash"  # if this errors, check AI Studio for the current model name

response = client.models.generate_content(
    model=MODEL,
    contents="In 3 bullet points, what does an AI agent do that a chatbot doesn't?"
)
print(response.text)
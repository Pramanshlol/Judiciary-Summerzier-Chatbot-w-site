"""
Phase 2: Indian Judiciary Chatbot

This module:
1. Accepts user questions
2. Uses Gemini API
3. Returns structured legal answers
"""

# ==============================
# ENVIRONMENT SETUP
# ==============================

import os
from google import genai
from dotenv import load_dotenv

from pathlib import Path

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY not set")

client = genai.Client(api_key=api_key)


# ==============================
# CHAT FUNCTION
# ==============================

def ask_question(question, context):
    prompt = f"""
You are a legal AI assistant specialized in Indian judiciary.

Answer ONLY using the given context.

Context:
{context}

Question:
{question}

Guidelines:
- Use simple language
- Provide legal explanation
- Mention IPC sections if applicable
- Do NOT hallucinate
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",  # safe model
        contents=prompt,
    )

    return response.text


# ==============================
# MAIN LOOP
# ==============================

# if __name__ == "__main__":
#     print("=== Indian Judiciary Chatbot ===")
#     print("Type 'exit' to quit\n")

#     while True:
#         user_input = input("You: ")

#         if user_input.lower() == "exit":
#             break

#         answer = ask_question(user_input)

#         print("\nBot:", answer)
#         print("-" * 50)
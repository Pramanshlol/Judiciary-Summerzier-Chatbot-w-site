# ==============================
# MAIN INTEGRATION FILE
# ==============================

from summerization_levels import get_pdf_context
from chatbot.chatbot import ask_question

# ==============================
# LOAD PDF CONTEXT (ONE TIME)
# ==============================

pdf_path = "t1.pdf"   # change if needed

print("Processing PDF... please wait")
context = get_pdf_context(pdf_path)
print("Context ready!\n")


# ==============================
# OPTIONAL: RELEVANT CONTEXT FILTER
# ==============================

def get_relevant_context(question, context):
    lines = context.split("\n")

    relevant = [
        line for line in lines
        if any(word in line.lower() for word in question.lower().split())
    ]

    return "\n".join(relevant[:5])  # top 5 lines


# ==============================
# CHAT LOOP
# ==============================

print("=== Judiciary Chatbot with PDF Context ===")
print("Type 'exit' to quit\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    filtered_context = get_relevant_context(user_input, context)

    answer = ask_question(user_input, filtered_context)

    print("\nBot:", answer)
    print("-" * 50)
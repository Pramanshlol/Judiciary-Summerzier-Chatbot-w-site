import streamlit as st
from summerization_levels import get_pdf_context
from chatbot.chatbot import ask_question

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(page_title="Judiciary AI Chatbot", layout="wide")

st.title("⚖️ Indian Judiciary AI Assistant")

# ==============================
# SESSION STATE
# ==============================
if "context" not in st.session_state:
    st.session_state.context = None

if "summary" not in st.session_state:
    st.session_state.summary = None

# ==============================
# FILE UPLOAD
# ==============================
uploaded_file = st.file_uploader("Upload a legal PDF", type=["pdf"])

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("PDF uploaded successfully!")

    if st.button("Process Document"):
        with st.spinner("Processing PDF..."):
            context = get_pdf_context("temp.pdf")

            st.session_state.context = context
            st.session_state.summary = context[:1500]  # short preview

        st.success("Document processed!")

# ==============================
# SHOW SUMMARY
# ==============================
if st.session_state.summary:
    st.subheader("📄 Summary of Document")
    st.write(st.session_state.summary)

# ==============================
# CHAT SECTION
# ==============================
if st.session_state.context:
    st.subheader("💬 Chat with Document")

    user_input = st.text_input("Ask a question")

    if user_input:
        # simple filtering
        context = st.session_state.context
        lines = context.split("\n")

        relevant = [
            line for line in lines
            if any(word in line.lower() for word in user_input.lower().split())
        ]

        filtered_context = "\n".join(relevant[:5])

        answer = ask_question(user_input, filtered_context)

        st.write("### 🤖 Answer")
        st.write(answer)
import streamlit as st
import fitz
import torch
import re
import sys
import tempfile
import os
import google.generativeai as genai
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="LexAI — Legal Intelligence",
    page_icon="⚖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= CUSTOM CSS =================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700&family=DM+Sans:wght@300;400;500&display=swap');

/* ---- Root theme ---- */
:root {
    --ink:      #0f0e0c;
    --paper:    #faf8f4;
    --gold:     #b8860b;
    --gold-lt:  #e8d48a;
    --muted:    #6b6458;
    --border:   #e0d9ce;
    --surface:  #f3efe8;
    --accent:   #1a3a2a;
}

/* ---- Global ---- */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--paper);
    color: var(--ink);
}

.stApp { background-color: var(--paper); }

/* ---- Hide default streamlit chrome ---- */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

/* ---- Sidebar ---- */
[data-testid="stSidebar"] {
    background: var(--ink) !important;
    border-right: 1px solid #2a2820;
}
[data-testid="stSidebar"] * { color: #d4cfc5 !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    font-family: 'Playfair Display', serif;
    color: var(--gold-lt) !important;
}
[data-testid="stSidebar"] .stRadio label { color: #c0bab0 !important; }
[data-testid="stSidebar"] hr { border-color: #2a2820 !important; }

/* ---- Logo / header ---- */
.lex-logo {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    font-weight: 700;
    color: var(--gold-lt);
    letter-spacing: 0.02em;
    line-height: 1;
    margin-bottom: 0.15rem;
}
.lex-tagline {
    font-size: 0.7rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--muted);
    color: #6b6458aa;
}
.sidebar-divider {
    border: none;
    border-top: 1px solid #2a2820;
    margin: 1rem 0;
}

/* ---- Page title ---- */
.page-title {
    font-family: 'Playfair Display', serif;
    font-size: 2.2rem;
    font-weight: 700;
    color: var(--ink);
    border-bottom: 2px solid var(--gold);
    padding-bottom: 0.4rem;
    margin-bottom: 1.5rem;
    display: inline-block;
}
.page-sub {
    font-size: 0.9rem;
    color: var(--muted);
    margin-top: -1rem;
    margin-bottom: 1.5rem;
}

/* ---- Level selector pills ---- */
.level-row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 1.5rem; }
.level-pill {
    padding: 6px 18px;
    border-radius: 2px;
    font-size: 0.78rem;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--muted);
    cursor: pointer;
    transition: all 0.15s;
}
.level-pill.active {
    background: var(--accent);
    color: var(--gold-lt);
    border-color: var(--accent);
}

/* ---- Upload zone ---- */
[data-testid="stFileUploader"] {
    border: 1.5px dashed var(--border) !important;
    border-radius: 4px !important;
    background: var(--surface) !important;
    padding: 1rem !important;
}

/* ---- Result cards ---- */
.result-card {
    background: white;
    border: 1px solid var(--border);
    border-left: 3px solid var(--gold);
    border-radius: 2px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
}
.result-field {
    font-size: 0.68rem;
    font-weight: 500;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--gold);
    margin-bottom: 0.3rem;
}
.result-value {
    font-size: 0.95rem;
    color: var(--ink);
    line-height: 1.65;
}

/* ---- Level badge ---- */
.level-badge {
    display: inline-block;
    font-size: 0.68rem;
    font-weight: 500;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 3px 12px;
    border-radius: 2px;
    margin-bottom: 1rem;
}
.badge-1 { background: #e8f4f0; color: #1a5c42; border: 1px solid #b0d8c8; }
.badge-2 { background: #e8eef8; color: #1a3068; border: 1px solid #b0c0e8; }
.badge-3 { background: #f8f0e0; color: #7a4a00; border: 1px solid #e0c080; }
.badge-4 { background: #f0e8f8; color: #4a1a68; border: 1px solid #c0a0d8; }

/* ---- Chat bubbles ---- */
.chat-wrap { display: flex; flex-direction: column; gap: 12px; margin-bottom: 1rem; }
.bubble-user {
    align-self: flex-end;
    background: var(--accent);
    color: #e8f0e8;
    padding: 10px 16px;
    border-radius: 12px 12px 2px 12px;
    max-width: 78%;
    font-size: 0.92rem;
    line-height: 1.55;
}
.bubble-ai {
    align-self: flex-start;
    background: white;
    border: 1px solid var(--border);
    color: var(--ink);
    padding: 10px 16px;
    border-radius: 2px 12px 12px 12px;
    max-width: 84%;
    font-size: 0.92rem;
    line-height: 1.65;
}
.bubble-label {
    font-size: 0.65rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 4px;
    font-weight: 500;
}

/* ---- Streamlit button override ---- */
.stButton > button {
    background: var(--accent) !important;
    color: var(--gold-lt) !important;
    border: none !important;
    border-radius: 2px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    padding: 0.5rem 1.5rem !important;
    transition: opacity 0.15s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* ---- Selectbox / input ---- */
.stSelectbox > div > div,
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    border-radius: 2px !important;
    border-color: var(--border) !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* ---- Progress / spinner ---- */
.stProgress > div > div { background: var(--gold) !important; }

/* ---- Info / warning boxes ---- */
.stAlert { border-radius: 2px !important; }

/* ---- Metric ---- */
.stMetric { background: var(--surface); border: 1px solid var(--border); padding: 1rem; border-radius: 2px; }

/* ---- Chat input ---- */
.stChatInput > div { border-radius: 2px !important; border-color: var(--border) !important; }
</style>
""", unsafe_allow_html=True)

# ================= CONFIG =================
MODEL_PATH = "./legal_summarizer/checkpoint-28000"
GEMINI_API_KEY = "AIzaSyB8eGqY-m7-fF3TUKA-gfrwPJxIeH3J_jA"

# ================= LEVEL DEFINITIONS =================
LEVELS = {
    1: {
        "name": "Simple",
        "desc": "Plain language · 3 fields",
        "fields": ["Summary", "Verdict", "Case Date"],
        "badge": "badge-1",
        "gemini_instruction": (
            "Rewrite this legal case summary in plain English for someone with no legal background.\n"
            "Short sentences only. Zero jargon.\n"
            "Output ONLY:\n"
            "Summary: <1-2 simple sentences>\n"
            "Verdict: <guilty / not guilty / dismissed / stayed / Not mentioned>\n"
            "Case Date: <date or Not mentioned>"
        ),
        "gemini_fallback": (
            "Read the original legal text and extract ONLY:\n"
            "Verdict: <guilty / not guilty / dismissed / stayed / Not mentioned>\n"
            "Case Date: <date of judgment or Not mentioned>"
        )
    },
    2: {
        "name": "Brief",
        "desc": "General public · 5 fields",
        "fields": ["Summary", "Parties", "Verdict", "Punishment", "Case Date"],
        "badge": "badge-2",
        "gemini_instruction": (
            "From this legal case summary, extract structured information.\n"
            "Output ONLY:\n"
            "Summary: <2-3 sentence factual summary>\n"
            "Parties: <petitioner vs respondent>\n"
            "Verdict: <verdict or Not mentioned>\n"
            "Punishment: <sentence or fine or Not mentioned>\n"
            "Case Date: <date or Not mentioned>"
        ),
        "gemini_fallback": (
            "Read the original legal text and extract ONLY:\n"
            "Parties: <petitioner vs respondent or Not mentioned>\n"
            "Verdict: <verdict or Not mentioned>\n"
            "Punishment: <sentence or fine or Not mentioned>\n"
            "Case Date: <date or Not mentioned>"
        )
    },
    3: {
        "name": "Detailed",
        "desc": "Law students & journalists · 8 fields",
        "fields": ["Summary", "Parties", "Charges", "Court", "Verdict", "Punishment", "Case Date", "Legal Reasoning"],
        "badge": "badge-3",
        "gemini_instruction": (
            "From this legal case summary, extract a detailed structured report.\n"
            "Output ONLY:\n"
            "Summary: <3-4 sentence factual summary>\n"
            "Parties: <petitioner and respondent with roles>\n"
            "Charges: <specific charges and IPC sections invoked>\n"
            "Court: <court name or Not mentioned>\n"
            "Verdict: <verdict with brief basis>\n"
            "Punishment: <detailed punishment or Not mentioned>\n"
            "Case Date: <judgment date or Not mentioned>\n"
            "Legal Reasoning: <key legal arguments and statutory interpretation>"
        ),
        "gemini_fallback": (
            "Read the original legal text and extract ONLY:\n"
            "Parties: <petitioner and respondent or Not mentioned>\n"
            "Charges: <IPC sections and charges or Not mentioned>\n"
            "Court: <court name or Not mentioned>\n"
            "Verdict: <verdict or Not mentioned>\n"
            "Punishment: <punishment or Not mentioned>\n"
            "Case Date: <date or Not mentioned>\n"
            "Legal Reasoning: <key legal reasoning or Not mentioned>"
        )
    },
    4: {
        "name": "Expert",
        "desc": "Legal professionals · 10 fields",
        "fields": ["Summary", "Parties", "Charges", "Court", "Verdict", "Punishment",
                   "Case Date", "Legal Reasoning", "Precedents Cited", "Implications"],
        "badge": "badge-4",
        "gemini_instruction": (
            "From this legal case summary, write a professional expert-level legal analysis.\n"
            "Output ONLY:\n"
            "Summary: <comprehensive factual summary>\n"
            "Parties: <full party names, roles, legal standing>\n"
            "Charges: <all charges with full IPC/statute sections>\n"
            "Court: <court name and hierarchy>\n"
            "Verdict: <complete verdict with statutory basis>\n"
            "Punishment: <complete sentencing details or Not mentioned>\n"
            "Case Date: <judgment date>\n"
            "Legal Reasoning: <detailed statutory interpretation, arguments from both sides>\n"
            "Precedents Cited: <cases cited by court or counsel, or Not mentioned>\n"
            "Implications: <legal significance and impact on future cases>"
        ),
        "gemini_fallback": (
            "Read the original legal text and extract ONLY:\n"
            "Parties: <full party names or Not mentioned>\n"
            "Charges: <all IPC/statute sections or Not mentioned>\n"
            "Court: <court name or Not mentioned>\n"
            "Verdict: <verdict or Not mentioned>\n"
            "Punishment: <punishment or Not mentioned>\n"
            "Case Date: <date or Not mentioned>\n"
            "Legal Reasoning: <legal reasoning or Not mentioned>\n"
            "Precedents Cited: <precedents or Not mentioned>\n"
            "Implications: <implications or Not mentioned>"
        )
    }
}

# ================= CACHED RESOURCES =================
@st.cache_resource
def load_models():
    genai.configure(api_key=GEMINI_API_KEY)
    gemini = None
    for name in ["gemini-2.5-flash", "gemini-1.5-flash"]:
        try:
            gemini = genai.GenerativeModel(name)
            break
        except:
            continue

    tokenizer, bart_model = None, None
    if os.path.exists(MODEL_PATH):
        try:
            tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
            bart_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            bart_model.to(device)
        except Exception as e:
            st.sidebar.warning(f"DistilBART load failed: {e}")

    return gemini, tokenizer, bart_model

gemini_model, tokenizer, bart_model = load_models()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= HELPERS =================
def extract_text(pdf_bytes):
    text = ""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text.strip()

def chunk_text(text, chunk_size=512, overlap=80):
    words = text.split()
    step = chunk_size - overlap
    chunks = []
    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i:i + chunk_size]))
        if i + chunk_size >= len(words):
            break
    return chunks

def distilbart_summarize(chunk):
    if bart_model is None:
        return ""
    inputs = tokenizer(chunk, return_tensors="pt", truncation=True, max_length=1024).to(device)
    with torch.no_grad():
        ids = bart_model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=180,
            num_beams=4,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            length_penalty=1.3
        )
    return tokenizer.decode(ids[0], skip_special_tokens=True).strip()

def gemini_call(prompt):
    response = gemini_model.generate_content(
        prompt,
        generation_config={"temperature": 0.1, "top_p": 0.9, "max_output_tokens": 1024}
    )
    return response.text.strip()

def extract_field(text, field):
    pattern = rf"(?i){re.escape(field)}:\s*(.+?)(?=\n[A-Za-z ]+:|$)"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        val = match.group(1).strip()
        if len(val) < 4 or val.startswith("<") or val.lower() == "not mentioned":
            return None
        return val
    return None

def deduplicate(texts):
    seen, out = set(), []
    for t in texts:
        key = t.strip().lower()[:80]
        if key not in seen:
            seen.add(key)
            out.append(t.strip())
    return out

def run_summarizer(pdf_bytes, level, progress_cb):
    cfg = LEVELS[level]
    fields = cfg["fields"]

    progress_cb(0.05, "Extracting PDF text...")
    full_text = extract_text(pdf_bytes)

    progress_cb(0.1, "Chunking document...")
    chunks = chunk_text(full_text)

    # DistilBART pass
    chunk_summaries = []
    if bart_model is not None:
        for i, chunk in enumerate(chunks):
            pct = 0.1 + (i / len(chunks)) * 0.5
            progress_cb(pct, f"DistilBART: chunk {i+1}/{len(chunks)}...")
            chunk_summaries.append(distilbart_summarize(chunk))
    else:
        # No local model — send chunks directly
        chunk_summaries = chunks

    combined = " ".join(deduplicate(chunk_summaries))
    combined = " ".join(combined.split()[:2000])

    # Gemini Pass 1
    progress_cb(0.65, "Gemini: extracting structured fields...")
    pass1_prompt = (
        f"You are a legal AI.\n"
        f"STRICT RULES: Return ONLY the fields listed. No explanations. No extra text.\n\n"
        f"{cfg['gemini_instruction']}\n\n"
        f"Case summary:\n{combined}"
    )
    pass1_out = gemini_call(pass1_prompt)

    result = {}
    for f in fields:
        result[f] = extract_field(pass1_out, f)

    missing = [f for f in fields if not result.get(f)]
    if missing:
        progress_cb(0.82, f"Gemini fallback: recovering {len(missing)} field(s) from original text...")
        original_trimmed = " ".join(full_text.split()[:3000])
        pass2_prompt = (
            f"You are a legal AI. Read this original legal case text carefully.\n"
            f"STRICT RULES: Return ONLY the fields listed. No extra text.\n"
            f"If genuinely absent, write: Not mentioned\n\n"
            f"{cfg['gemini_fallback']}\n\n"
            f"Original legal text:\n{original_trimmed}"
        )
        pass2_out = gemini_call(pass2_prompt)
        for f in missing:
            val = extract_field(pass2_out, f)
            if val:
                result[f] = val

    for f in fields:
        if not result.get(f):
            result[f] = "Not mentioned"

    progress_cb(1.0, "Done.")
    return result, full_text

def chatbot_answer(question, context):
    prompt = f"""You are a legal AI assistant specialized in Indian judiciary.

You have access to the following case document:
---
{context[:4000]}
---

Answer the user's question based on the case above. Be precise and cite specific details from the case.
If the answer is not in the document, say so clearly.

Question: {question}"""
    return gemini_call(prompt)

# ================= SIDEBAR =================
with st.sidebar:
    st.markdown('<div class="lex-logo">⚖ LexAI</div>', unsafe_allow_html=True)
    st.markdown('<div class="lex-tagline">Legal Intelligence System</div>', unsafe_allow_html=True)
    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["Summarizer", "Case Chatbot"],
        label_visibility="collapsed"
    )

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
    st.markdown("**Model status**")

    if bart_model is not None:
        st.success("DistilBART loaded")
    else:
        st.warning("DistilBART not found\n\nPath: `./legal_summarizer/checkpoint-28000`")

    if gemini_model is not None:
        st.success("Gemini connected")
    else:
        st.error("Gemini unavailable")

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
    st.markdown(
        '<span style="font-size:0.7rem;color:#4a4540;">Pipeline: DistilBART → Gemini fallback</span>',
        unsafe_allow_html=True
    )

# ================= PAGE: SUMMARIZER =================
if page == "Summarizer":
    st.markdown('<div class="page-title">Case Summarizer</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Upload a legal PDF and select your summary depth</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1.1, 1.9])

    with col_left:
        uploaded = st.file_uploader("Upload PDF", type=["pdf"], label_visibility="collapsed")

        st.markdown("**Summary depth**")
        level = st.selectbox(
            "Level",
            options=list(LEVELS.keys()),
            format_func=lambda x: f"Level {x} — {LEVELS[x]['name']}  ({LEVELS[x]['desc']})",
            label_visibility="collapsed"
        )

        cfg = LEVELS[level]
        badge_html = f'<span class="level-badge {cfg["badge"]}">Level {level} · {cfg["name"]}</span>'
        st.markdown(badge_html, unsafe_allow_html=True)
        st.caption(f"Fields: {', '.join(cfg['fields'])}")

        run = st.button("Generate Summary", use_container_width=True)

        if uploaded:
            st.markdown("---")
            st.caption(f"File: **{uploaded.name}**  \n{round(uploaded.size/1024, 1)} KB")

    with col_right:
        if run and uploaded:
            pdf_bytes = uploaded.read()

            progress_bar = st.progress(0)
            status_text = st.empty()

            def update_progress(pct, msg):
                progress_bar.progress(pct)
                status_text.caption(msg)

            try:
                result, full_text = run_summarizer(pdf_bytes, level, update_progress)
                st.session_state["last_result"] = result
                st.session_state["case_text"] = full_text
                st.session_state["last_level"] = level
                progress_bar.empty()
                status_text.empty()
            except Exception as e:
                st.error(f"Error: {e}")
                progress_bar.empty()
                status_text.empty()

        if "last_result" in st.session_state and st.session_state.get("last_level") == level:
            result = st.session_state["last_result"]
            lv = st.session_state["last_level"]
            cfg = LEVELS[lv]

            st.markdown(
                f'<span class="level-badge {cfg["badge"]}">Level {lv} · {cfg["name"]}</span>',
                unsafe_allow_html=True
            )

            for field in cfg["fields"]:
                val = result.get(field, "Not mentioned")
                st.markdown(
                    f'<div class="result-card">'
                    f'<div class="result-field">{field}</div>'
                    f'<div class="result-value">{val}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

            # Copy button
            export_text = "\n\n".join(
                f"{f}:\n{result.get(f,'Not mentioned')}"
                for f in cfg["fields"]
            )
            st.download_button(
                "Download as .txt",
                data=export_text,
                file_name=f"summary_level{lv}.txt",
                mime="text/plain"
            )
        elif not uploaded:
            st.info("Upload a PDF on the left to begin.")

# ================= PAGE: CHATBOT =================
elif page == "Case Chatbot":
    st.markdown('<div class="page-title">Case Chatbot</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Ask questions about any uploaded legal document</div>', unsafe_allow_html=True)

    # Context source
    context_mode = st.radio(
        "Context source",
        ["Use last summarized PDF", "Upload new PDF"],
        horizontal=True
    )

    case_context = None

    if context_mode == "Use last summarized PDF":
        if "case_text" in st.session_state:
            st.success("Using case from Summarizer tab.")
            case_context = st.session_state["case_text"]
            if "last_result" in st.session_state:
                with st.expander("Case snapshot"):
                    r = st.session_state["last_result"]
                    lv = st.session_state.get("last_level", 1)
                    for f in LEVELS[lv]["fields"]:
                        val = r.get(f, "Not mentioned")
                        if val != "Not mentioned":
                            st.markdown(f"**{f}:** {val}")
        else:
            st.warning("No PDF summarized yet. Go to the Summarizer tab first, or upload a new PDF here.")

    else:
        chat_pdf = st.file_uploader("Upload PDF for chat", type=["pdf"], key="chat_pdf")
        if chat_pdf:
            case_context = extract_text(chat_pdf.read())
            st.success(f"Loaded: {chat_pdf.name} ({len(case_context.split())} words)")

    st.markdown("---")

    # Init chat history
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    # Display history
    if st.session_state["chat_history"]:
        chat_html = '<div class="chat-wrap">'
        for msg in st.session_state["chat_history"]:
            if msg["role"] == "user":
                chat_html += (
                    f'<div style="display:flex;flex-direction:column;align-items:flex-end">'
                    f'<div class="bubble-label">You</div>'
                    f'<div class="bubble-user">{msg["content"]}</div>'
                    f'</div>'
                )
            else:
                chat_html += (
                    f'<div style="display:flex;flex-direction:column;align-items:flex-start">'
                    f'<div class="bubble-label">LexAI</div>'
                    f'<div class="bubble-ai">{msg["content"]}</div>'
                    f'</div>'
                )
        chat_html += '</div>'
        st.markdown(chat_html, unsafe_allow_html=True)

    # Suggested questions
    if not st.session_state["chat_history"] and case_context:
        st.caption("Suggested questions:")
        cols = st.columns(3)
        suggestions = [
            "What is the verdict?",
            "Who are the parties involved?",
            "What IPC sections apply?",
            "What was the legal reasoning?",
            "Were any precedents cited?",
            "What are the implications?"
        ]
        for i, s in enumerate(suggestions):
            with cols[i % 3]:
                if st.button(s, key=f"sug_{i}"):
                    st.session_state["pending_question"] = s
                    st.rerun()

    # Handle pending (from suggestion buttons)
    if "pending_question" in st.session_state and case_context:
        q = st.session_state.pop("pending_question")
        st.session_state["chat_history"].append({"role": "user", "content": q})
        with st.spinner("Thinking..."):
            answer = chatbot_answer(q, case_context)
        st.session_state["chat_history"].append({"role": "assistant", "content": answer})
        st.rerun()

    # Chat input
    if case_context:
        user_q = st.chat_input("Ask about this case...")
        if user_q:
            st.session_state["chat_history"].append({"role": "user", "content": user_q})
            with st.spinner("Thinking..."):
                answer = chatbot_answer(user_q, case_context)
            st.session_state["chat_history"].append({"role": "assistant", "content": answer})
            st.rerun()

        if st.session_state["chat_history"]:
            if st.button("Clear chat"):
                st.session_state["chat_history"] = []
                st.rerun()
    else:
        st.info("Load a case document above to start chatting.")
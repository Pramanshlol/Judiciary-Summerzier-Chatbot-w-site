import fitz
import torch
import re
import sys
import google.generativeai as genai
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ================= CONFIG =================
MODEL_PATH = "./legal_summarizer/checkpoint-28000"
GEMINI_API_KEY = "AIzaSyB8eGqY-m7-fF3TUKA-gfrwPJxIeH3J_jA"
genai.configure(api_key=GEMINI_API_KEY)

# ================= GEMINI SETUP =================
def get_gemini_model():
    for model_name in ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"]:
        try:
            m = genai.GenerativeModel(model_name)
            print(f"Using {model_name}")
            return m
        except:
            continue
    raise RuntimeError("No Gemini model available.")

GEMINI_MODEL = get_gemini_model()

# ================= DISTILBART SETUP =================
print("Loading DistilBART...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"Loaded on {device}")

# ================= LEVEL DEFINITIONS =================
LEVELS = {
    1: {
        "name": "Simple (plain language)",
        "fields": ["Summary", "Verdict", "Case Date"],
        "gemini_instruction": (
            "Rewrite this legal case summary in plain English for someone with no legal background.\n"
            "Use very short sentences. Avoid all jargon.\n"
            "Output ONLY:\n"
            "Summary: <1-2 simple sentences what the case is about>\n"
            "Verdict: <guilty / not guilty / dismissed / stayed / Not mentioned>\n"
            "Case Date: <date or Not mentioned>"
        ),
        "gemini_fallback_instruction": (
            "Read the original legal text and extract ONLY:\n"
            "Verdict: <guilty / not guilty / dismissed / stayed / Not mentioned>\n"
            "Case Date: <date of judgment or Not mentioned>"
        )
    },
    2: {
        "name": "Brief (general public)",
        "fields": ["Summary", "Parties", "Verdict", "Punishment", "Case Date"],
        "gemini_instruction": (
            "From this legal case summary, extract structured information.\n"
            "Output ONLY:\n"
            "Summary: <2-3 sentence factual summary>\n"
            "Parties: <petitioner vs respondent>\n"
            "Verdict: <verdict or Not mentioned>\n"
            "Punishment: <sentence or fine or Not mentioned>\n"
            "Case Date: <date or Not mentioned>"
        ),
        "gemini_fallback_instruction": (
            "Read the original legal text and extract ONLY the missing fields:\n"
            "Parties: <petitioner vs respondent or Not mentioned>\n"
            "Verdict: <verdict or Not mentioned>\n"
            "Punishment: <sentence or fine or Not mentioned>\n"
            "Case Date: <date or Not mentioned>"
        )
    },
    3: {
        "name": "Detailed (law students / journalists)",
        "fields": ["Summary", "Parties", "Charges", "Court", "Verdict", "Punishment", "Case Date", "Legal Reasoning"],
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
        "gemini_fallback_instruction": (
            "Read the original legal text and extract ONLY the missing fields:\n"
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
        "name": "Expert (legal professionals)",
        "fields": ["Summary", "Parties", "Charges", "Court", "Verdict", "Punishment",
                   "Case Date", "Legal Reasoning", "Precedents Cited", "Implications"],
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
        "gemini_fallback_instruction": (
            "Read the original legal text and extract ONLY the missing fields:\n"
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

# ================= PDF EXTRACTION =================
def extract_text(pdf_path):
    text = ""
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text += page.get_text()
    return text.strip()

# ================= CHUNKING =================
def chunk_text(text, chunk_size=512, overlap=80):
    words = text.split()
    step = chunk_size - overlap
    chunks = []
    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i:i + chunk_size]))
        if i + chunk_size >= len(words):
            break
    return chunks

# ================= DISTILBART SUMMARIZE =================
def distilbart_summarize(chunk):
    inputs = tokenizer(
        chunk,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    ).to(device)
    with torch.no_grad():
        ids = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=180,
            num_beams=4,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            length_penalty=1.3
        )
    return tokenizer.decode(ids[0], skip_special_tokens=True).strip()

# ================= GEMINI CALL =================
def gemini_call(prompt):
    response = GEMINI_MODEL.generate_content(
        prompt,
        generation_config={
            "temperature": 0.1,   # low temp = more deterministic, less hallucination
            "top_p": 0.9,
            "max_output_tokens": 1024
        }
    )
    return response.text.strip()

# ================= FIELD EXTRACTOR =================
def extract_field(text, field):
    pattern = rf"(?i){re.escape(field)}:\s*(.+?)(?=\n[A-Za-z ]+:|$)"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        val = match.group(1).strip()
        # Reject if value looks like it's just echoing the instruction
        if len(val) < 5 or val.startswith("<") or val.lower() == "not mentioned":
            return None
        return val
    return None

# ================= DEDUP =================
def deduplicate(texts):
    seen, out = set(), []
    for t in texts:
        key = t.strip().lower()[:80]
        if key not in seen:
            seen.add(key)
            out.append(t.strip())
    return out

# ================= MISSING FIELD CHECK =================
def get_missing_fields(result, fields):
    return [f for f in fields if not result.get(f) or result[f] is None]

# ================= MAIN PIPELINE =================
def summarize_pdf(pdf_path, level):
    cfg = LEVELS[level]
    fields = cfg["fields"]

    # --- Step 1: Extract PDF text ---
    print(f"\nExtracting PDF: {pdf_path}")
    full_text = extract_text(pdf_path)
    print(f"Extracted {len(full_text.split())} words.")

    # --- Step 2: Chunk ---
    chunks = chunk_text(full_text)
    print(f"Split into {len(chunks)} chunks.")

    # --- Step 3: DistilBART summarizes each chunk ---
    print("\nRunning DistilBART summarization...")
    chunk_summaries = []
    for i, chunk in enumerate(chunks):
        print(f"  Chunk {i+1}/{len(chunks)}...", end="\r")
        chunk_summaries.append(distilbart_summarize(chunk))

    combined_summary = " ".join(deduplicate(chunk_summaries))
    combined_words = combined_summary.split()
    if len(combined_words) > 2000:
        combined_summary = " ".join(combined_words[:2000])
    print(f"\nDistilBART produced {len(combined_summary.split())} word summary.")

    # --- Step 4: Gemini extracts structured fields from DistilBART summary ---
    print(f"\n[Pass 1] Gemini extracting from DistilBART summary...")
    pass1_prompt = (
        f"You are a legal AI.\n"
        f"STRICT RULES: Return ONLY the fields listed. No explanations. No extra text.\n\n"
        f"{cfg['gemini_instruction']}\n\n"
        f"Case summary:\n{combined_summary}"
    )
    pass1_output = gemini_call(pass1_prompt)
    print(f"  Gemini Pass 1 output:\n  {pass1_output[:300]}...\n")

    # Parse Pass 1 results
    result = {}
    for field in fields:
        result[field] = extract_field(pass1_output, field)

    # --- Step 5: Check for missing fields ---
    missing = get_missing_fields(result, fields)

    if missing:
        print(f"[Pass 2] Missing fields after Pass 1: {missing}")
        print(f"  Sending Gemini the ORIGINAL PDF text to find them...")

        # Use original full text (trimmed) so Gemini can find what DistilBART missed
        original_trimmed = " ".join(full_text.split()[:3000])

        pass2_prompt = (
            f"You are a legal AI. Read this original legal case text carefully.\n"
            f"STRICT RULES: Return ONLY the fields listed. No explanations. No extra text.\n"
            f"If a field is genuinely not in the text, write: Not mentioned\n\n"
            f"{cfg['gemini_fallback_instruction']}\n\n"
            f"Original legal text:\n{original_trimmed}"
        )
        pass2_output = gemini_call(pass2_prompt)
        print(f"  Gemini Pass 2 output:\n  {pass2_output[:300]}...\n")

        # Fill in only the still-missing fields from Pass 2
        for field in missing:
            val = extract_field(pass2_output, field)
            if val:
                result[field] = val
                print(f"  Recovered from original text: {field}")

    # --- Step 6: Final check — mark truly missing as Not mentioned ---
    for field in fields:
        if not result.get(field):
            result[field] = "Not mentioned"

    return result

# ================= PRINT =================
def print_result(level, result):
    cfg = LEVELS[level]
    width = 70
    print("\n" + "=" * width)
    print(f"  LEVEL {level}: {cfg['name'].upper()}")
    print("=" * width)
    for field in cfg["fields"]:
        val = result.get(field, "Not mentioned")
        print(f"\n  {field}:")
        words, line = val.split(), ""
        for word in words:
            if len(line) + len(word) + 1 > 65:
                print(f"    {line}")
                line = word
            else:
                line = (line + " " + word).strip()
        if line:
            print(f"    {line}")

# ================= LEVEL SELECTOR =================
def select_level():
    print("\n" + "=" * 50)
    print("  Legal Case Summarizer — Select Level")
    print("=" * 50)
    print("  1 — Simple       (plain language, 3 fields)")
    print("  2 — Brief        (general public, 5 fields)")
    print("  3 — Detailed     (law students, 8 fields)")
    print("  4 — Expert       (legal professionals, 10 fields)")
    print("=" * 50)
    while True:
        try:
            level = int(input("  Enter level (1-4): ").strip())
            if level in LEVELS:
                return level
            print("  Please enter 1, 2, 3, or 4.")
        except ValueError:
            print("  Invalid input. Enter a number.")

# ================= ENTRY POINT =================
if __name__ == "__main__":
    pdf_path = "t2.pdf"

    # Accept level from command line or interactive prompt
    if len(sys.argv) > 1 and sys.argv[1].isdigit() and int(sys.argv[1]) in LEVELS:
        level = int(sys.argv[1])
    else:
        level = select_level()

    result = summarize_pdf(pdf_path, level)
    print_result(level, result)
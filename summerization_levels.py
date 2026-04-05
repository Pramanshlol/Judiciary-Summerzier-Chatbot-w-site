import fitz
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ===== LOAD MODEL =====
model_path = "./legal_summarizer/checkpoint-9000"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)


# ===== EXTRACT TEXT FROM PDF =====
def extract_text(pdf_path):
    text = ""
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text += page.get_text()
    return text


# ===== CHUNK TEXT =====
def chunk_text(text, chunk_size=800):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i + chunk_size]))

    return chunks


# ===== BUILD PROMPT (MULTI LEVEL) =====
def build_prompt(text, level):

    if level == "simple":
        return f"""
Explain this legal case in simple language for a normal person.

Return EXACTLY in this format:

Summary: <write summary>
Verdict: <write verdict>
Punishment: <write punishment>
Case Date: <write case date>

If information is missing write: Not mentioned.
Case:
{text}
"""

    if level == "medium":
        return f"""
Summarize this legal case clearly with key legal reasoning.

Return EXACTLY in this format:

Summary: <write summary>
Verdict: <write verdict>
Punishment: <write punishment>
Case Date: <write case date>

If information is missing write: Not mentioned.
Case:
{text}
"""

    if level == "detailed":
        return f"""
Provide structured legal output.

Return EXACTLY in this format:

Summary: <write summary>
Verdict: <write verdict>
Punishment: <write punishment>
Case Date: <write case date>

If information is missing write: Not mentioned.

Case:
{text}
"""
    if level == "simplest":
        return f"""
Explain this legal case using very simple words.

Use short sentences.
Avoid legal jargon.
Explain difficult terms.
Write like you are teaching a beginner.

Return EXACTLY in this format:

Summary: <write summary>
Verdict: <write verdict>
Punishment: <write punishment>
Case Date: <write case date>

If information is missing write: Not mentioned.
Case:
{text}
"""



# ===== GENERATE TEXT =====
def generate(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    ).to(device)

    ids = model.generate(
        inputs["input_ids"],
        max_length=500,
        num_beams=4,
        early_stopping=True,
        eos_token_id=tokenizer.eos_token_id, 
        length_penalty=1.2
    )

    return tokenizer.decode(ids[0], skip_special_tokens=True)


# ===== SUMMARIZE PDF (HIERARCHICAL) =====
def summarize_pdf(pdf_path, level="detailed"):

    full_text = extract_text(pdf_path)
    chunks = chunk_text(full_text)

    partial = []

    for i, chunk in enumerate(chunks):
        print(f"Summarizing chunk {i+1}/{len(chunks)}")

        prompt = build_prompt(chunk, level)
        partial.append(generate(prompt))

    combined = "\n".join(partial)

    final_prompt = build_prompt(combined, level)

    return generate(final_prompt)

# ===== EXPORT =====
def get_pdf_context(pdf_path):
    text = extract_text(pdf_path)
    chunks = chunk_text(text)

    summaries = []

    for chunk in chunks:
        inputs = tokenizer(chunk, return_tensors="pt", truncation=True).to(device)

        outputs = model.generate(
            inputs["input_ids"],
            max_length=150,
            num_beams=4,
            early_stopping=True
        )

        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        summaries.append(summary)

    return "\n".join(summaries)


# ===== RUN =====
if __name__ == "__main__":

    pdf_path = "t1.pdf"

    level = "detailed"  
    # options: simple / medium / detailed / simplest

    result = summarize_pdf(pdf_path, level)

    print("\n===== RESULT =====\n")
    print(result)

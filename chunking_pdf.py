import fitz
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ===== LOAD MODEL =====
model_path = "./legal_summarizer/checkpoint-9000"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)


# ===== EXTRACT TEXT =====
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
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)

    return chunks


# ===== SUMMARIZE ONE CHUNK =====
def summarize_chunk(chunk):
    inputs = tokenizer(
        chunk,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    ).to(device)

    ids = model.generate(
        inputs["input_ids"],
        max_length=180,
        num_beams=4
    )

    return tokenizer.decode(ids[0], skip_special_tokens=True)


# ===== FINAL STRUCTURED SUMMARY =====
def final_summary(partial_summaries):
    combined = "\n".join(partial_summaries)

    prompt = f"""
Provide structured legal output.

Summary (7-8 lines):
Verdict:
Punishments:
Case Dates:

Case summaries:
{combined}
"""

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)

    ids = model.generate(inputs["input_ids"], max_length=250, num_beams=4)

    return tokenizer.decode(ids[0], skip_special_tokens=True)


# ===== MAIN PIPELINE =====
def summarize_pdf(pdf_path):
    text = extract_text(pdf_path)

    chunks = chunk_text(text)

    partial = []
    for i, chunk in enumerate(chunks):
        print(f"Summarizing chunk {i+1}/{len(chunks)}")
        partial.append(summarize_chunk(chunk))

    return final_summary(partial)


# ===== RUN =====
if __name__ == "__main__":
    pdf_path = "t1.pdf"

    result = summarize_pdf(pdf_path)

    print("\n===== FINAL RESULT =====\n")
    print(result)

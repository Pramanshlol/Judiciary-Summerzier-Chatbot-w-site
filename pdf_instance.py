import fitz
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ===== LOAD MODEL =====
model_path = "./legal_summarizer/checkpoint-9000"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)


# ===== PDF TEXT EXTRACTION =====
def extract_text(pdf_path):
    text = ""
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text += page.get_text()
    return text


# ===== GENERATION =====
def summarize_pdf(pdf_path):
    case_text = extract_text(pdf_path)

    prompt = f"""
Provide structured legal output.

Summary (7-8 lines):
Verdict:
Punishments:
Case Dates:

Case:
{case_text}
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    ).to(device)

    output_ids = model.generate(
        inputs["input_ids"],
        max_length=250,
        num_beams=4
    )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


# ===== RUN =====
if __name__ == "__main__":
    pdf_path = "t1.pdf"
    result = summarize_pdf(pdf_path)

    print("\n===== RESULT =====\n")
    print(result)

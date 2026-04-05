from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

model_path = "./legal_summarizer/checkpoint-28000"  

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

text = """
The court held that the petitioner was denied procedural fairness and
the administrative authority failed to provide adequate reasoning.
""" * 5

inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(device)

summary_ids = model.generate(
    inputs["input_ids"],
    max_length=120,
    min_length=40,
    num_beams=4
)

print("SUMMARY:\n")
print(tokenizer.decode(summary_ids[0], skip_special_tokens=True))

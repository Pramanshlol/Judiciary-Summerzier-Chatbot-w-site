from transformers import pipeline

summarizer = pipeline(
    "summarization",
    model="sshleifer/distilbart-cnn-12-6",
    device=0
)

text = """
The Supreme Court held that the petitioner’s rights were violated due to improper procedure.
The case involved constitutional interpretation and procedural fairness.
""" * 5

summary = summarizer(text, max_length=120, min_length=40)

print(summary[0]["summary_text"])

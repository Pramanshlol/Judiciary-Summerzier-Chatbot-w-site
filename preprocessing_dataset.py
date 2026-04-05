from datasets import load_dataset
from transformers import AutoTokenizer

# load dataset
dataset = load_dataset("billsum")

# load tokenizer (same family as model)
tokenizer = AutoTokenizer.from_pretrained("sshleifer/distilbart-cnn-12-6")

MAX_INPUT = 1024
MAX_TARGET = 256


def preprocess(example):
    model_inputs = tokenizer(
        example["text"],
        max_length=MAX_INPUT,
        truncation=True,
    )

    labels = tokenizer(
        text_target=example["summary"],
        max_length=MAX_TARGET,
        truncation=True,
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


tokenized = dataset.map(preprocess, batched=True)

print(tokenized["train"][0])

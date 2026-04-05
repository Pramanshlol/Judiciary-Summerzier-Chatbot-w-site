from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer
)
import torch

model_name = "sshleifer/distilbart-cnn-12-6"

dataset = load_dataset("billsum")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)


def preprocess(example):
    inputs = tokenizer(example["text"], max_length=1024, truncation=True)
    labels = tokenizer(text_target=example["summary"], max_length=256, truncation=True)
    inputs["labels"] = labels["input_ids"]
    return inputs


tokenized = dataset.map(
    preprocess,
    batched=True,
    remove_columns=dataset["train"].column_names
)

data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

# Check GPU
fp16_flag = torch.cuda.is_available()

training_args = TrainingArguments(
    output_dir="./legal_summarizer",
    learning_rate=2e-5,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=3,
    logging_steps=100,
    save_steps=500,
    save_total_limit=2,  # saves storage
    evaluation_strategy="steps",
    eval_steps=500,
    load_best_model_at_end=True,
    fp16=fp16_flag
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
    tokenizer=tokenizer,
    data_collator=data_collator
)

trainer.train()
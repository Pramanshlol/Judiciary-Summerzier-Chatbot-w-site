from datasets import load_dataset

dataset = load_dataset("billsum")

print(dataset)

print(dataset["train"][0])

"""
DistilBERT sentiment model for mental-health themed text.

Dataset (online): dair-ai/emotion
Approach: Convert emotion labels to binary sentiment:
    positive -> joy, love, surprise
    negative -> sadness, anger, fear
"""

from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
import numpy as np


MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "./models/distilbert-mental-health"
MAX_LENGTH = 128

# dair-ai/emotion labels:
# 0 sadness, 1 joy, 2 love, 3 anger, 4 fear, 5 surprise
POSITIVE_LABELS = {1, 2, 5}
NEGATIVE_LABELS = {0, 3, 4}


def map_to_binary_sentiment(example):
    label = example["label"]
    if label in POSITIVE_LABELS:
        example["label"] = 1
    elif label in NEGATIVE_LABELS:
        example["label"] = 0
    return example


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="binary"),
    }


def tokenize_function(examples, tokenizer):
    return tokenizer(examples["text"], truncation=True, max_length=MAX_LENGTH)


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataset = load_dataset("dair-ai/emotion")

    dataset = dataset.map(map_to_binary_sentiment)

    tokenized = dataset.map(lambda x: tokenize_function(x, tokenizer), batched=True)
    tokenized = tokenized.remove_columns(["text"])

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        weight_decay=0.01,
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate(eval_dataset=tokenized["test"])
    print("Test evaluation:", metrics)

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

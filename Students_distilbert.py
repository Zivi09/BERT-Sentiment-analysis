"""
DistilBERT sentiment model for student-related text.

Dataset (online): tweet_eval (sentiment)
Approach: Filter for student/education related tweets before training.
If too few rows remain, fallback to the full sentiment dataset.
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
OUTPUT_DIR = "./models/distilbert-students"
MAX_LENGTH = 128

# tweet_eval sentiment labels:
# 0 negative, 1 neutral, 2 positive
KEYWORDS = [
    "student",
    "students",
    "school",
    "college",
    "university",
    "class",
    "exam",
    "teacher",
]


def keep_student_text(example):
    text = example["text"].lower()
    return any(keyword in text for keyword in KEYWORDS)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }


def tokenize_function(examples, tokenizer):
    return tokenizer(examples["text"], truncation=True, max_length=MAX_LENGTH)


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataset = load_dataset("tweet_eval", "sentiment")

    filtered = {
        split: dataset[split].filter(keep_student_text)
        for split in ["train", "validation", "test"]
    }

    # If filtering becomes too strict, fallback to all data.
    if len(filtered["train"]) < 2000:
        print("Filtered set too small, using full tweet_eval sentiment dataset.")
        active = dataset
    else:
        active = filtered

    tokenized = {
        split: active[split].map(lambda x: tokenize_function(x, tokenizer), batched=True)
        for split in ["train", "validation", "test"]
    }

    tokenized = {
        split: tokenized[split].remove_columns(["text"])
        for split in ["train", "validation", "test"]
    }

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)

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
        metric_for_best_model="f1_macro",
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

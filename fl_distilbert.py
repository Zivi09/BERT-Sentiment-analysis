"""
DistilBERT sentiment model for FL (Financial Language).

Dataset (online): financial_phrasebank
Task: 3-class sentiment classification (negative, neutral, positive)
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
OUTPUT_DIR = "./models/distilbert-financial-language"
MAX_LENGTH = 128


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }


def tokenize_function(examples, tokenizer):
    return tokenizer(examples["sentence"], truncation=True, max_length=MAX_LENGTH)


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # sentences_allagree is usually the cleanest subset for first training runs.
    dataset = load_dataset("financial_phrasebank", "sentences_allagree")
    dataset = dataset["train"].train_test_split(test_size=0.2, seed=42)

    tokenized = dataset.map(lambda x: tokenize_function(x, tokenizer), batched=True)
    tokenized = tokenized.remove_columns(["sentence"])

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=4,
        weight_decay=0.01,
        logging_steps=20,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    print("Evaluation:", metrics)

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

# BERT Sentiment Analysis (DistilBERT)

This repository contains four standalone training scripts for sentiment classification using `distilbert-base-uncased` from Hugging Face Transformers.

Each script targets a different domain:
- E-commerce reviews
- Financial language
- Mental health emotion text (mapped to sentiment)
- Student/education-related tweets

## Project Structure

- `train_ecommerce_distilbert.py` - Binary sentiment on `amazon_polarity`
- `train_fl_distilbert.py` - 3-class sentiment on `financial_phrasebank`
- `train_mental_health_distilbert.py` - Binary sentiment on `dair-ai/emotion` (emotion-to-sentiment mapping)
- `train_students_distilbert.py` - 3-class sentiment on `tweet_eval/sentiment` with student/education filtering

## Requirements

- Python 3.9+
- Internet connection for first run (downloads datasets and pretrained model)
- Optional but recommended: GPU with CUDA for faster training

Install dependencies:

```bash
pip install -U transformers datasets scikit-learn numpy torch
```

## Quick Start

From the project root, run one of the scripts:

```bash
python train_ecommerce_distilbert.py
```

or:

```bash
python train_fl_distilbert.py
python train_mental_health_distilbert.py
python train_students_distilbert.py
```

## Training Outputs

Each script saves the trained model and tokenizer under `./models/`:

- `./models/distilbert-ecommerce`
- `./models/distilbert-financial-language`
- `./models/distilbert-mental-health`
- `./models/distilbert-students`

During training, scripts also print evaluation metrics (accuracy and F1 variants).

## Dataset and Task Details

### 1) E-commerce
- Dataset: `amazon_polarity`
- Task: Binary sentiment classification
- Sequence length: 256
- Epochs: 2
- Notes: Uses the provided train split and evaluates on a 10,000-sample subset of test data.

### 2) Financial Language
- Dataset: `financial_phrasebank` (`sentences_allagree` subset)
- Task: 3-class sentiment classification (negative, neutral, positive)
- Sequence length: 128
- Epochs: 4
- Notes: Creates an 80/20 train-test split from the dataset train split.

### 3) Mental Health
- Dataset: `dair-ai/emotion`
- Task: Binary sentiment classification
- Sequence length: 128
- Epochs: 3
- Label mapping:
  - Positive: joy, love, surprise
  - Negative: sadness, anger, fear

### 4) Students / Education
- Dataset: `tweet_eval` (`sentiment`)
- Task: 3-class sentiment classification (negative, neutral, positive)
- Sequence length: 128
- Epochs: 3
- Notes:
  - Filters tweets by education/student-related keywords.
  - Falls back to full dataset if filtered train set is too small.

## Notes

- First run can take time because datasets and model weights are downloaded.
- For CPU-only training, reduce batch sizes in the scripts if memory is limited.
- You can tune `num_train_epochs`, `learning_rate`, and batch size in each script for your hardware and use case.


# SMS Spam Classification with BERT

A binary text classifier that fine-tunes a lightweight head on top of a frozen `bert-base-uncased` model to detect spam SMS messages.

## Overview

This notebook builds a spam/ham classifier using BERT embeddings as a feature extractor, with a small trainable classification head on top. The BERT backbone itself is **frozen** — only the custom classifier layers are trained — which keeps training fast and lightweight while still leveraging BERT's pretrained language understanding.

## Dataset

- **Source:** [UCI Machine Learning Repository — SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- **File:** `spam.csv`
- **Labels:** `ham` (legitimate) and `spam`, mapped to `0` and `1` respectively
- **Class balancing:** The full dataset is imbalanced (far more `ham` than `spam`), so the notebook builds a smaller, more balanced subset by taking all spam messages and a random sample of 1,000 ham messages.

See `dataset_credits_readme.txt` for full dataset attribution.

## Pipeline

1. **Data loading & preprocessing** — Load `spam.csv`, map labels to binary, and build a class-balanced subset.
2. **Train/test split** — 80/20 split via `train_test_split` (`random_state=5`).
3. **Tokenization** — Messages are tokenized with `BertTokenizer` (`bert-base-uncased`), padded/truncated to a max length of 128 tokens, and converted to PyTorch tensors.
4. **Model architecture** — A `SentimentClassifier` module wraps a frozen `BertModel` and feeds the `[CLS]` token embedding (the first token of `last_hidden_state`) through a small feed-forward head:
   - `Linear(768 → 256)` → `ReLU` → `Dropout(0.3)` → `Linear(256 → 1)` → `Sigmoid`
5. **Training** — 2 epochs, `Adam` optimizer (`lr=0.001`), `BCELoss`, batch size 64.
6. **Evaluation** — Validation loss and accuracy computed on the held-out test split.
7. **Inference** — A `predict()` helper classifies new, unseen text as `"spam"` or `"ham"`.

## Model Design Notes

- **Frozen BERT backbone:** All BERT parameters have `requires_grad = False`, so gradients only flow through the classification head. This makes training much cheaper than full fine-tuning, at some cost to potential accuracy.
- **`[CLS]` token pooling:** The classifier uses the embedding of the `[CLS]` token (`last_hidden_state[:, 0, :]`) as a fixed-size sentence representation — the standard approach for BERT-based classification tasks.
- **Binary output:** A single sigmoid unit with `BCELoss`, rather than two-class softmax + cross-entropy.

## Requirements

```
torch
transformers
datasets
pandas
numpy
scikit-learn
```

Install with:
```bash
uv add torch transformers datasets pandas numpy scikit-learn
```
or
```bash
pip install torch transformers datasets pandas numpy scikit-learn
```

## Usage

Run the notebook top to bottom. To classify new text after training:

```python
predict(model, "This is your last chance to WIN cash. Click this link")
# 'spam'

predict(model, "Dear Dhaval, I hope to see you on Monday")
# 'ham'
```

## Possible Improvements

- Unfreeze the top few BERT layers for fine-tuning to potentially improve accuracy
- Use the full imbalanced dataset with class weighting instead of undersampling `ham`
- Add precision/recall/F1 and a confusion matrix instead of accuracy alone
- Experiment with `DistilBERT` for faster training and inference
- Save/load the trained model with `torch.save` / `model.load_state_dict`
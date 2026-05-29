"""
NLP Assignment 5 - Refactored Version (POS Tagging & Chunking)
Same output, different approach:
  Original : manual for-loop label alignment with if/elif/else
  Refactored: zip()-based alignment via a helper; training/eval wrapped in functions;
              inference uses a named result dict instead of tuple list
"""

!pip install transformers==4.40.2 datasets==2.19.1 seqeval torch -q   # noqa

import torch
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForTokenClassification
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from seqeval.metrics import classification_report

print("✅ Setup complete!")


# ─── 1. Load Dataset ──────────────────────────────────────────────────────────

dataset   = load_dataset("conll2003", trust_remote_code=True)
print("✅ Dataset loaded")
print(dataset["train"][0])


# ─── 2. Labels ────────────────────────────────────────────────────────────────

label_list = dataset["train"].features["chunk_tags"].feature.names
num_labels = len(label_list)
print("Labels:", label_list)


# ─── 3. Load Model & Tokenizer ───────────────────────────────────────────────

model_name = "distilbert-base-uncased"
tokenizer  = AutoTokenizer.from_pretrained(model_name)
model      = AutoModelForTokenClassification.from_pretrained(
    model_name, num_labels=23   # hardcoded — same as original
)
print("✅ Model working perfectly!")


# ─── 4. Preprocessing (refactored label alignment) ───────────────────────────

def _align_labels(word_ids, raw_labels):
    """
    Aligns token-level labels with subword tokens.
    Refactored: uses zip(word_ids, [None] + word_ids[:-1]) to detect
    first-subword vs continuation — avoids manual `prev` tracking variable.
    """
    # Pair each word_id with the previous word_id using zip offset
    aligned = []
    for curr, prev in zip(word_ids, [None] + list(word_ids[:-1])):
        if curr is None:
            aligned.append(-100)
        elif curr != prev:
            aligned.append(raw_labels[curr])   # first subword → real label
        else:
            aligned.append(-100)               # continuation → ignore
    return aligned


def prepare_data(dataset_split, max_len=32):
    """Returns stacked (input_ids, attention_masks, labels) tensors."""
    ids_list, masks_list, labels_list = [], [], []

    for item in dataset_split:
        encoding = tokenizer(
            item["tokens"],
            is_split_into_words=True,
            truncation=True,
            padding='max_length',
            max_length=max_len,
            return_tensors='pt',
        )

        aligned = _align_labels(encoding.word_ids(), item["chunk_tags"])

        ids_list.append(encoding['input_ids'].squeeze())
        masks_list.append(encoding['attention_mask'].squeeze())
        labels_list.append(torch.tensor(aligned))

    return (
        torch.stack(ids_list),
        torch.stack(masks_list),
        torch.stack(labels_list),
    )

# Use small subset for speed
train_inputs, train_masks, train_labels = prepare_data(dataset["train"].select(range(2000)))
val_inputs,   val_masks,   val_labels   = prepare_data(dataset["validation"].select(range(500)))

train_loader = DataLoader(
    list(zip(train_inputs, train_masks, train_labels)),
    batch_size=8, shuffle=True
)
print("✅ Data prepared")


# ─── 5. Training Function (refactored) ───────────────────────────────────────

def train_model(model, loader, epochs=3, lr=2e-5):
    """Encapsulates fine-tuning loop — same epoch/loss output as original."""
    optimizer = AdamW(model.parameters(), lr=lr)
    model.train()
    print("🏋️ Training Started...")

    for epoch in range(epochs):
        total_loss = sum(
            _train_batch(model, optimizer, batch)
            for batch in loader
        )
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(loader):.4f}")

    print("✅ Training Complete")

def _train_batch(model, optimizer, batch):
    """Processes one batch; returns scalar loss value."""
    input_ids, masks, labels = batch
    optimizer.zero_grad()
    loss = model(input_ids=input_ids, attention_mask=masks, labels=labels).loss
    loss.backward()
    optimizer.step()
    return loss.item()

train_model(model, train_loader, epochs=3)


# ─── 6. Evaluation Function (refactored) ─────────────────────────────────────

def evaluate_model(model, val_inputs, val_masks, val_labels, label_list):
    """
    Runs evaluation; returns (all_preds, all_labels) as label-string lists.
    Refactored: uses zip(preds, labels) with a filter instead of if-block inside loop.
    """
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for inp, mask, lbl in zip(val_inputs, val_masks, val_labels):
            logits = model(
                input_ids=inp.unsqueeze(0),
                attention_mask=mask.unsqueeze(0)
            ).logits
            preds_t = torch.argmax(logits, dim=2)[0]

            # zip + filter to skip -100 labels — avoids nested if inside loop
            pairs = (
                (label_list[p], label_list[l])
                for p, l in zip(preds_t, lbl)
                if l != -100
            )
            sent_preds, sent_labels = zip(*pairs) if any(l != -100 for l in lbl) else ([], [])

            all_preds.append(list(sent_preds))
            all_labels.append(list(sent_labels))

    return all_preds, all_labels

all_preds, all_labels = evaluate_model(model, val_inputs, val_masks, val_labels, label_list)
print("📊 Evaluation Report:")
print(classification_report(all_labels, all_preds))


# ─── 7. Inference (refactored — dict output instead of tuple list) ────────────

def predict(sentence: str) -> list[dict]:
    """
    Returns list of {'word': ..., 'tag': ...} dicts per word.
    Original returned list of (word, tag) tuples.
    """
    words  = sentence.split()
    inputs = tokenizer(words, is_split_into_words=True, return_tensors="pt")

    with torch.no_grad():
        preds = torch.argmax(model(**inputs).logits, dim=2)[0]

    word_ids = inputs.word_ids()

    # Build results using a dict per word for readability
    results, prev = [], None
    for i, wid in enumerate(word_ids):
        if wid is not None and wid != prev:
            results.append({"word": words[wid], "tag": label_list[preds[i].item()]})
        prev = wid

    return results

sentence = "John works at Google in California"
print("Input:", sentence)
print("Output:")
for item in predict(sentence):
    print(item["word"], "→", item["tag"])

"""
NLP Assignment 4 - Refactored Version (BERT Fine-tuning)
Same output, different approach:
  Original : inline imperative training / eval loops
  Refactored: functions train_one_epoch() and evaluate_model() encapsulate steps;
              label mapping uses a dict comprehension; dataset split uses a helper
"""

import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from transformers import BertTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader


# ─── 1. Load & Prepare Data ───────────────────────────────────────────────────

df = pd.read_csv("IMDB Dataset.csv")
df.head()

# Dict-comprehension label map (cleaner than inline .map({'positive':1,...}))
LABEL_MAP = {label: idx for idx, label in enumerate(["negative", "positive"])}
df['sentiment'] = df['sentiment'].map(LABEL_MAP)
df.dropna(inplace=True)


# ─── 2. Train / Val / Test Split (helper function) ───────────────────────────

def three_way_split(texts, labels, val_ratio=0.15, test_ratio=0.15, seed=42):
    """Splits into train / val / test in one call."""
    holdout = val_ratio + test_ratio
    X_train, X_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=holdout, random_state=seed
    )
    relative_test = test_ratio / holdout
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test, random_state=seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

train_texts, val_texts, test_texts, train_labels, val_labels, test_labels = (
    three_way_split(df['review'], df['sentiment'])
)


# ─── 3. Tokenization ─────────────────────────────────────────────────────────

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

def tokenize(texts):
    return tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    )

train_encodings = tokenize(train_texts)
val_encodings   = tokenize(val_texts)
test_encodings  = tokenize(test_texts)


# ─── 4. Dataset Class ─────────────────────────────────────────────────────────

class IMDbDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels    = list(labels)

    def __getitem__(self, idx):
        # Dict comprehension for item instead of loop-based build
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = IMDbDataset(train_encodings, train_labels)
val_dataset   = IMDbDataset(val_encodings,   val_labels)
test_dataset  = IMDbDataset(test_encodings,  test_labels)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=16)


# ─── 5. Load BERT Model ───────────────────────────────────────────────────────

model  = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)


# ─── 6. Training Function (refactored — was inline loop) ─────────────────────

def train_one_epoch(model, loader, optimizer, device):
    """Runs one epoch of fine-tuning; returns average loss."""
    model.train()
    total_loss = 0.0

    for batch in loader:
        optimizer.zero_grad()

        # Unpack batch with dict comprehension to device
        inputs = {k: v.to(device) for k, v in batch.items() if k != 'labels'}
        labels = batch['labels'].to(device)

        outputs = model(**inputs, labels=labels)
        loss    = outputs.loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

optimizer = AdamW(model.parameters(), lr=2e-5)

for epoch in range(2):
    avg_loss = train_one_epoch(model, train_loader, optimizer, device)
    print(f"Epoch {epoch + 1} completed — avg loss: {avg_loss:.4f}")


# ─── 7. Evaluation Function (refactored — was inline loop) ───────────────────

def evaluate_model(model, loader, device):
    """Returns (preds_list, true_list) without modifying global state."""
    model.eval()
    preds, true = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            logits = model(input_ids, attention_mask=attention_mask).logits

            # Use tolist() instead of extend(…cpu().numpy())
            preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
            true.extend(batch['labels'].tolist())

    return preds, true

preds, true = evaluate_model(model, val_loader, device)

acc               = accuracy_score(true, preds)
precision, recall, f1, _ = precision_recall_fscore_support(true, preds, average='binary')

print("Accuracy:",  acc)
print("Precision:", precision)
print("Recall:",    recall)
print("F1 Score:",  f1)
print("Confusion Matrix:\n", confusion_matrix(true, preds))


# ─── 8. Experiments ───────────────────────────────────────────────────────────

# Experiment 1: Freeze ALL BERT weights
def freeze_bert(model):
    for param in model.bert.parameters():
        param.requires_grad = False

# Experiment 2: Unfreeze only last 2 encoder layers
def unfreeze_last_n_layers(model, n=2):
    total_layers = 12  # BERT-base has 12 encoder layers
    unfreeze_from = total_layers - n
    for name, param in model.bert.named_parameters():
        # Check if layer index is in the last-n range
        param.requires_grad = any(
            f"encoder.layer.{i}" in name
            for i in range(unfreeze_from, total_layers)
        )

freeze_bert(model)
unfreeze_last_n_layers(model, n=2)

"""GPU fine-tuning of Chinese RoBERTa-wwm-ext for 3-way news sentiment.
Saves the best checkpoint by validation macro-F1. Runs on CUDA GPU.
"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report

BASE = os.path.dirname(os.path.abspath(__file__))
MAX_LEN = 256
BATCH = 32
EPOCHS = 5
LR = 2e-5
MODEL_NAME = "hfl/chinese-bert-wwm-ext"   # matches the committed checkpoint in bert_sentiment/
OUT_DIR = os.path.join(BASE, "bert_sentiment")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

print("Loading data...")
tr = pd.read_csv(os.path.join(BASE, "Train_DataSet.csv"))
lab = pd.read_csv(os.path.join(BASE, "Train_DataSet_Label.csv"))
tr = tr.merge(lab, on="id", how="inner")
tr["text"] = (tr["title"].fillna("") + "。" + tr["content"].fillna("")).str.strip()
texts = tr["text"].tolist()
labels = tr["label"].astype(int).values
X_tr, X_va, y_tr, y_va = train_test_split(texts, labels, test_size=0.15,
                                           random_state=42, stratify=labels)

print("Loading tokenizer + model:", MODEL_NAME)
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
model.to(device)


class DS(Dataset):
    def __init__(self, texts, labels):
        self.enc = tok(texts, truncation=True, max_length=MAX_LEN, padding="max_length")
        self.labels = labels
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return {"input_ids": torch.tensor(self.enc["input_ids"][i]),
                "attention_mask": torch.tensor(self.enc["attention_mask"][i]),
                "labels": torch.tensor(self.labels[i], dtype=torch.long)}


train_loader = DataLoader(DS(X_tr, y_tr), batch_size=BATCH, shuffle=True)
val_loader = DataLoader(DS(X_va, y_va), batch_size=BATCH, shuffle=False)

optim = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = len(train_loader) * EPOCHS
sched = get_linear_schedule_with_warmup(optim, int(0.1 * total_steps), total_steps)

best_f1 = -1.0
for epoch in range(EPOCHS):
    model.train()
    for step, batch in enumerate(train_loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = model(**batch).loss
        loss.backward(); optim.step(); sched.step(); optim.zero_grad()
        if step % 30 == 0:
            print(f"epoch {epoch+1} step {step}/{len(train_loader)} loss {loss.item():.4f}", flush=True)
    model.eval(); preds, truths = [], []
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            preds += torch.argmax(model(**batch).logits, dim=1).tolist()
            truths += batch["labels"].tolist()
    f1 = f1_score(truths, preds, average="macro")
    acc = np.mean(np.array(preds) == np.array(truths))
    print(f"=== Epoch {epoch+1}: val_acc={acc:.4f} val_macro_F1={f1:.4f} ===", flush=True)
    if f1 > best_f1:
        best_f1 = f1
        model.save_pretrained(OUT_DIR); tok.save_pretrained(OUT_DIR)
        print(f"  >> new best F1={f1:.4f} — saved checkpoint", flush=True)

print("\nBEST VAL MACRO F1:", round(best_f1, 4))
# final report on best model
model.eval(); preds, truths = [], []
with torch.no_grad():
    for batch in val_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        preds += torch.argmax(model(**batch).logits, dim=1).tolist()
        truths += batch["labels"].tolist()
print(classification_report(truths, preds, digits=4,
                            target_names=["正面(0)", "中性(1)", "负面(2)"]))
print("Saved best model to", OUT_DIR)

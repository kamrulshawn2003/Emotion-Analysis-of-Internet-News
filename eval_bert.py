"""Evaluate the saved BERT sentiment model on a held-out split and report macro-F1."""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "bert_sentiment")
MAX_LEN = 256

tr = pd.read_csv(os.path.join(BASE, "Train_DataSet.csv"))
lab = pd.read_csv(os.path.join(BASE, "Train_DataSet_Label.csv"))
tr = tr.merge(lab, on="id", how="inner")
tr["text"] = (tr["title"].fillna("") + "。" + tr["content"].fillna("")).str.strip()
texts = tr["text"].tolist()
labels = tr["label"].astype(int).values
X_tr, X_va, y_tr, y_va = train_test_split(texts, labels, test_size=0.15,
                                           random_state=42, stratify=labels)

print("Loading saved BERT...")
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()


class DS(Dataset):
    def __init__(self, texts, labels):
        self.enc = tok(texts, truncation=True, max_length=MAX_LEN, padding="max_length")
        self.labels = labels
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return {"input_ids": torch.tensor(self.enc["input_ids"][i]),
                "attention_mask": torch.tensor(self.enc["attention_mask"][i]),
                "labels": torch.tensor(self.labels[i], dtype=torch.long)}


loader = DataLoader(DS(X_va, y_va), batch_size=16, shuffle=False)
preds, truths = [], []
with torch.no_grad():
    for batch in loader:
        preds += torch.argmax(model(**batch).logits, dim=1).tolist()
        truths += batch["labels"].tolist()
f1 = f1_score(truths, preds, average="macro")
acc = np.mean(np.array(preds) == np.array(truths))
print(f"\n=== SAVED BERT: val_acc={acc:.4f}  val_macro_F1={f1:.4f} ===")
print(classification_report(truths, preds, digits=4,
                            target_names=["正面(0)", "中性(1)", "负面(2)"]))

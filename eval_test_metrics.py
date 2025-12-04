# eval_test_metrics.py
import pandas as pd
import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from pathlib import Path

# POINT THIS TO THE BEST CHECKPOINT
MODEL_DIR = Path("models/xlm-r-multilingual/checkpoint-14889")

# load tokenizer, model, label encoder
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
le = joblib.load(MODEL_DIR.parent / "label_encoder.joblib")  # label encoder saved at parent dir

# load test set
df = pd.read_csv("hf_datasets/test.csv")
texts = (df.get('title','').fillna('') + ' ' + df['body'].fillna('')).tolist()
labels_true = df['label'].tolist()

# batch inference
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

preds = []
batch_size = 64
for i in range(0, len(texts), batch_size):
    batch_texts = texts[i:i+batch_size]
    enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**enc)
    pred_ids = out.logits.argmax(axis=-1).cpu().numpy().tolist()
    preds.extend(le.inverse_transform(pred_ids))

# print summary metrics
print("Total test examples:", len(labels_true))
print("\nClassification report (macro-average):")
print(classification_report(labels_true, preds, digits=4))
print("\nConfusion matrix (rows=true, cols=pred):")
print(confusion_matrix(labels_true, preds, labels=list(le.classes_)))

# train_and_relabel.py
from pathlib import Path
import pandas as pd
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer
import time

# Paths
SAMPLE = Path("processed_news/manual_sample_small.csv")
AUTO = Path("processed_news/auto_labeled.csv")
OUT_FINAL = Path("processed_news/final_relabels.csv")
MODEL_STORE = Path("processed_news/relabel_model.joblib")

# Load corrected sample
sample = pd.read_csv(SAMPLE)
# Accept either 'label' or corrected 'weak_label'
if 'label' in sample.columns:
    sample = sample.rename(columns={'label': 'label'})
    labels_col = 'label'
elif 'weak_label' in sample.columns:
    labels_col = 'weak_label'
else:
    raise ValueError("Corrected sample must contain column 'label' or 'weak_label'.")

# Prepare texts
sample['text'] = (sample.get('title', '').fillna('') + ' ' + sample.get('body', '').fillna('')).astype(str)
texts = sample['text'].tolist()
y = sample[labels_col].astype(str).tolist()

print(f"Training relabeler on {len(texts)} examples, labels distribution:")
print(pd.Series(y).value_counts())

# Embedding model
print("Loading sentence-transformers model (all-MiniLM-L6-v2)...")
st_model = SentenceTransformer('all-MiniLM-L6-v2')  # small & fast
start = time.time()
X = st_model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
print(f"Embedded sample in {time.time()-start:.1f}s")

# Train a logistic regression on embeddings
clf = LogisticRegression(max_iter=400)
clf.fit(X, y)
joblib.dump((clf, st_model), MODEL_STORE)
print("Saved relabel model to", MODEL_STORE)

# Now predict on entire auto_labeled.csv
print("Loading full auto_labeled dataset...")
full = pd.read_csv(AUTO)
full_texts = (full.get('title','').fillna('') + ' ' + full.get('body','').fillna('')).astype(str).tolist()

print("Embedding full corpus (this may take several minutes)...")
start = time.time()
B = st_model.encode(full_texts, show_progress_bar=True, convert_to_numpy=True)
print(f"Embedded full corpus in {time.time()-start:.1f}s")

print("Predicting final labels...")
pred = clf.predict(B)
full['final_label'] = pred

full.to_csv(OUT_FINAL, index=False)
print("Saved final relabeled dataset to", OUT_FINAL, "rows:", len(full))

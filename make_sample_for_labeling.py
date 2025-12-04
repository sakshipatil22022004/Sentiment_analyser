# make_sample_for_labeling.py
from pathlib import Path
import pandas as pd

AUTO = Path("processed_news/auto_labeled.csv")
OUT = Path("processed_news/manual_sample_small.csv")

df = pd.read_csv(AUTO)

# sample size per class (adjust if you want fewer)
PER_CLASS = 75

samples = []
for label in ['hate', 'positive', 'neutral']:
    if 'weak_label' in df.columns:
        sub = df[df['weak_label'] == label]
    elif 'auto_label' in df.columns:
        sub = df[df['auto_label'] == label]
    else:
        raise ValueError("No label column found (expected 'weak_label' or 'auto_label').")
    n = min(PER_CLASS, len(sub))
    if n > 0:
        samples.append(sub.sample(n=n, random_state=42))

if samples:
    sample_df = pd.concat(samples).sample(frac=1, random_state=42)
    sample_df.to_csv(OUT, index=False)
    print("Saved sample:", OUT, "| rows:", len(sample_df))
else:
    print("Not enough samples. Check auto_labeled.csv.")

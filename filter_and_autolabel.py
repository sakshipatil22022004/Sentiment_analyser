# filter_and_autolabel.py  (updated with progress bar + live counts)
from pathlib import Path
import pandas as pd
from langdetect import detect
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
from tqdm import tqdm
import time

IN = Path("processed_news/clean_news_dataset.csv")
OUT = Path("processed_news/auto_labeled.csv")

print("Loading:", IN)
df = pd.read_csv(IN)
print("Total rows loaded:", len(df))

analyzer = SentimentIntensityAnalyzer()
HATE_KEYWORDS = set("hate racist racism kill attack terrorist muslim jew negro bitch slut fag queer".split())

def is_english(text):
    try:
        # short-circuit for empty
        if not text or str(text).strip() == "":
            return False
        return detect(text) == 'en'
    except:
        return False

def hate_score(text):
    words = re.findall(r"\w+", str(text).lower())
    return sum(1 for w in words if w in HATE_KEYWORDS)

def label_text(text):
    v = analyzer.polarity_scores(text)['compound']
    hk = hate_score(text)
    if hk >= 1 or v < -0.6:
        return 'hate'
    if v > 0.25:
        return 'positive'
    return 'neutral'

# Prepare output rows incrementally to show progress & reduce memory churn
out_rows = []
english_count = 0
skipped_non_english = 0
class_counts = {'hate': 0, 'positive': 0, 'neutral': 0}

start = time.time()
print("Auto-labeling with progress bar... (this may take 1-3 minutes for ~100k rows)")
# iterate with tqdm for ETA; use itertuples for speed
for row in tqdm(df.itertuples(index=False), total=len(df), unit="rows"):
    # try to assemble text (title + body)
    try:
        # Adapt to possible column names: title, body
        title = getattr(row, 'title', '') if 'title' in df.columns else ''
        body = getattr(row, 'body', '') if 'body' in df.columns else ''
    except Exception:
        # fallback generic access
        title = row[ df.columns.get_loc('title') ] if 'title' in df.columns else ''
        body = row[ df.columns.get_loc('body') ] if 'body' in df.columns else ''

    text = (str(title or '') + " " + str(body or '')).strip()
    if not text:
        skipped_non_english += 1
        continue

    if not is_english(text):
        skipped_non_english += 1
        continue

    english_count += 1
    lbl = label_text(text)
    class_counts[lbl] += 1

    # minimal row dict; include original useful fields if present
    row_dict = {
        'title': title,
        'body': body,
        'weak_label': lbl
    }
    # include url if available
    if 'url' in df.columns:
        row_dict['url'] = getattr(row, 'url', '')
    out_rows.append(row_dict)

elapsed = time.time() - start
print("\nDone auto-labeling.")
print(f"Elapsed: {elapsed:.1f}s | Total rows processed: {len(df)}")
print(f"English rows kept: {english_count} | Non-English/skipped: {skipped_non_english}")
print("Auto-label distribution:", class_counts)

# Save to CSV
out_df = pd.DataFrame(out_rows)
out_df.to_csv(OUT, index=False, encoding='utf-8', escapechar='\\', quoting=1)  # quoting=1 => csv.QUOTE_NONNUMERIC
print("Saved auto-labeled dataset to:", OUT, "| rows:", len(out_df))

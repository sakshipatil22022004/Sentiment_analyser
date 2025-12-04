# prepare_news_dataset.py
import os
from pathlib import Path
import zipfile, json, hashlib
from tqdm import tqdm
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import random
import csv   # << added to support robust CSV quoting/escaping

# UPDATE: these are the paths we expect; script will pick the first that exists
CANDIDATE_ROOTS = [
    Path("C:/Windows-SSD/Sentiment Analyzer/english_data"),
    Path("C:/Users/Sakshi/Downloads/english_data"),
    Path("C:/Users/Sakshi/Downloads/free-news-datasets-master/News_Datasets"),
    Path("english_data"),
]

OUT_DIR = Path("processed_news")
OUT_DIR.mkdir(exist_ok=True)

MIN_BODY_CHARS = 200
SAMPLE_PER_CLASS = 300

HATE_KEYWORDS = set("""
hate racist racism kill attack terrorist muslim jew negro bitch slut fag queer
""".split())

analyzer = SentimentIntensityAnalyzer()

def find_root():
    for p in CANDIDATE_ROOTS:
        if p.exists():
            return p
    raise FileNotFoundError("Could not find english_data folder in candidate locations. "
                            "Edit CANDIDATE_ROOTS in script to your actual path.")

def text_hash(s):
    return hashlib.sha1(s.encode('utf8', errors='ignore')).hexdigest()

def iter_files(root):
    # yield json/jsonl/txt files from subfolders (already extracted)
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        for p in folder.rglob('*'):
            if p.suffix.lower() in ('.json', '.jsonl', '.txt'):
                yield p, folder.name

def load_json_lines(path):
    with open(path, 'r', encoding='utf8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                
                try:
                    f.seek(0)
                    data = json.load(f)
                    if isinstance(data, list):
                        for it in data:
                            yield it
                    elif isinstance(data, dict):
                        yield data
                    break
                except Exception:
                    break

def extract_text_from_obj(obj):
    for key in ('body','text','article','content','full_text','description'):
        if key in obj and obj[key]:
            return obj[key]
    t = obj.get('title') or obj.get('headline') or ''
    d = obj.get('description') or obj.get('summary') or ''
    if d:
        return (t + '\n' + d).strip()
    return None

def extract_url(obj):
    for k in ('url','link','source_url','source'):
        if k in obj and obj[k]:
            return obj[k]
    return None

def weak_label_text(text):
    v = analyzer.polarity_scores(text)
    comp = v['compound']
    words = set(w.lower().strip('.,!?:;"\'()') for w in text.split())
    hate_count = sum(1 for w in words if w in HATE_KEYWORDS)
    if hate_count >= 1 or comp < -0.65:
        label = 'hate'
    elif comp > 0.30:
        label = 'positive'
    else:
        label = 'neutral'
    return label, comp, hate_count

def main():
    root = find_root()
    print("Using english_data root:", root)
    seen_hash = set()
    seen_urls = set()
    rows = []
    for p, folder in tqdm(list(iter_files(root)), desc="Scanning files"):
        for obj in load_json_lines(p):
            body = extract_text_from_obj(obj)
            if not body:
                continue
            body = body.strip()
            if len(body) < MIN_BODY_CHARS:
                continue
            url = extract_url(obj) or ''
            h = text_hash(body)
            if h in seen_hash:
                continue
            if url and url in seen_urls:
                continue
            seen_hash.add(h)
            if url:
                seen_urls.add(url)
            title = obj.get('title') or obj.get('headline') or ''
            label, comp, hatecount = weak_label_text(body)
            rows.append({
                'id': h,
                'source_folder': folder,
                'title': title,
                'body': body,
                'url': url,
                'weak_label': label,
                'vader_compound': comp,
                'hate_count': hatecount
            })

    print("Total usable articles:", len(rows))
    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / 'clean_news_dataset.csv'
    # Use escapechar and explicit quoting to avoid CSV writer errors on text fields
    df.to_csv(out_csv, index=False, escapechar='\\', quoting=csv.QUOTE_NONNUMERIC)
    print("Saved:", out_csv)

    # stratified manual sample
    samples = []
    for lab in ['hate','positive','neutral']:
        subset = df[df['weak_label']==lab]
        n = min(SAMPLE_PER_CLASS, len(subset))
        if n>0:
            samples.append(subset.sample(n=n, random_state=42))
    if samples:
        sample_df = pd.concat(samples).sample(frac=1, random_state=42)
        sample_csv = OUT_DIR / 'manual_sample.csv'
        sample_df.to_csv(sample_csv, index=False, escapechar='\\', quoting=csv.QUOTE_NONNUMERIC)
        print("Saved manual sample:", sample_csv)
    else:
        print("Not enough data for sample creation.")

if __name__ == "__main__":
    main()


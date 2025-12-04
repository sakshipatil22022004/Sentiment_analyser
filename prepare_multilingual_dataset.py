# prepare_multilingual_dataset.py
from pathlib import Path
import pandas as pd
import json
from sklearn.model_selection import train_test_split

ROOT = Path.cwd()
EN_PATH = ROOT / "processed_news" / "final_relabels.csv"
MARATHI_ROOT = ROOT / "marathi_data"
OUT_DIR = ROOT / "hf_datasets"
OUT_DIR.mkdir(exist_ok=True)

# final canonical mapping (we treat negative sentiment as 'neutral' per your choice)
LABEL_MAP = {
    'hate': 'hate', 'offensive': 'hate', 'abusive': 'hate', 'toxic': 'hate',
    'positive': 'positive', 'pos': 'positive', 'joy': 'positive', 'happy': 'positive',
    'neutral': 'neutral', 'neu': 'neutral', 'other': 'neutral',
    'negative': 'neutral', 'neg': 'neutral', 'anger': 'neutral', 'fear': 'neutral', 'sad': 'neutral'
}

# candidate text & label column names (will be checked case-insensitively)
TEXT_CANDIDATES = ['text','tweet','marathi_sentence','marathi_text','TEXT','SUMM','TITLE','body','sentence','statement']
LABEL_CANDIDATES = ['label','labels','sentiment','category','emotion','hate','stance']

def load_english():
    print("Loading English:", EN_PATH)
    en = pd.read_csv(EN_PATH)
    en = en.rename(columns={'final_label': 'label'}, errors='ignore')
    en = en[['title','body','label']].dropna(subset=['body'])
    en['label'] = en['label'].astype(str).str.lower()
    en['lang'] = 'en'
    return en

def safe_read_csv(path):
    for enc in ('utf-8','latin-1'):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    print("⚠ Could not read CSV:", path)
    return None

def read_jsonl_lines(path):
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line=line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except:
                continue

def detect_text_col(df):
    cols = [c for c in df.columns]
    lower = {c.lower(): c for c in cols}
    for cand in TEXT_CANDIDATES:
        if cand.lower() in lower:
            return lower[cand.lower()]
    # fallback: pick the longest string column
    strcols = [c for c in cols if df[c].dtype == object]
    if not strcols:
        return None
    # choose column with highest average length
    avg_len = {c: df[c].dropna().astype(str).map(len).mean() if df[c].dropna().shape[0]>0 else 0 for c in strcols}
    return max(avg_len, key=avg_len.get)

def detect_label_col(df):
    cols = [c for c in df.columns]
    lower = {c.lower(): c for c in cols}
    for cand in LABEL_CANDIDATES:
        if cand.lower() in lower:
            return lower[cand.lower()]
    # try common short names
    for c in cols:
        if c.lower() in ('y','target'):
            return c
    return None

def normalize_label(val):
    # handle numeric labels commonly used in L3Cube: -1,0,1
    try:
        if pd.isna(val):
            return 'neutral'
    except:
        pass
    s = str(val).strip().lower()
    # numeric label handling
    if s in ('1','1.0'):
        return 'positive'
    if s in ('0','0.0'):
        return 'neutral'
    if s in ('-1','-1.0'):
        return 'neutral'
    # textual mapping
    for k,v in LABEL_MAP.items():
        if k == s or k in s:
            return v
    # default fallback
    return 'neutral'

def load_marathi():
    rows=[]
    if not MARATHI_ROOT.exists():
        print("⚠ Marathi data folder not found:", MARATHI_ROOT)
        return pd.DataFrame()
    print("Scanning Marathi data:", MARATHI_ROOT)
    for p in MARATHI_ROOT.rglob("*"):
        if p.is_dir(): 
            continue
        if p.suffix.lower() not in ('.csv', '.json', '.jsonl'):
            continue
        try:
            if p.suffix.lower() == '.csv':
                df = safe_read_csv(p)
                if df is None:
                    continue
                df = df.dropna(axis=1, how='all')
                text_col = detect_text_col(df)
                label_col = detect_label_col(df)
                if text_col is None:
                    # nothing textual -- skip
                    continue
                if label_col is None:
                    # no label column present; skip unlabeled corpus (e.g. summarization)
                    continue
                # iterate rows
                for _, r in df.iterrows():
                    text = r.get(text_col)
                    if pd.isna(text) or len(str(text).strip())<10:
                        continue
                    lab = r.get(label_col)
                    lab_norm = normalize_label(lab)
                    rows.append({'title':'','body':str(text),'label':lab_norm,'source':str(p)})
            else:
                # json/jsonl
                for obj in read_jsonl_lines(p):
                    if not isinstance(obj, dict):
                        continue
                    # try to extract text
                    text = None
                    for key in ('text','body','content','full_text','article','summary','description','title'):
                        if obj.get(key):
                            text = obj.get(key)
                            break
                    if not text or len(str(text).strip())<10:
                        continue
                    # label
                    lab = None
                    for key in ('label','labels','sentiment','category','emotion','hate'):
                        if obj.get(key):
                            lab = obj.get(key)
                            break
                    lab_norm = normalize_label(lab)
                    rows.append({'title': obj.get('title',''), 'body': str(text), 'label': lab_norm, 'source': str(p)})
        except Exception as e:
            print("⚠ Failed reading", p, "→", e)

    df = pd.DataFrame(rows)
    if df.empty:
        print("⚠ No Marathi rows loaded.")
        return df
    df['lang'] = 'mr'
    df['label'] = df['label'].astype(str).str.lower().fillna('neutral')
    return df

def combine_and_split(en_df, mr_df, test_size=0.1, val_size=0.1):
    combined = pd.concat([en_df, mr_df], ignore_index=True)
    combined['body'] = combined['body'].astype(str).str.strip()
    combined = combined[combined['body'].str.len() >= 30]
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)
    combined['label'] = combined['label'].apply(lambda x: x if x in ['hate','positive','neutral'] else 'neutral')
    train_plus, test = train_test_split(combined, test_size=test_size, stratify=combined['label'], random_state=42)
    train, val = train_test_split(train_plus, test_size=val_size/(1-test_size), stratify=train_plus['label'], random_state=42)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)

def save_splits(train, val, test):
    train.to_csv(OUT_DIR/'train.csv', index=False)
    val.to_csv(OUT_DIR/'validation.csv', index=False)
    test.to_csv(OUT_DIR/'test.csv', index=False)
    print("Saved train/val/test to:", OUT_DIR)

def main():
    en = load_english()
    mr = load_marathi()
    print("English rows:", len(en))
    print("Marathi rows:", len(mr))
    train, val, test = combine_and_split(en, mr)
    print("Final sizes: Train:", len(train), "Val:", len(val), "Test:", len(test))
    save_splits(train, val, test)

if __name__ == '__main__':
    main()

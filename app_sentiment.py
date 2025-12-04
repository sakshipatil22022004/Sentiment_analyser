# app_sentiment.py
"""
Text-only sentiment API (multilingual)
Model: nlptown/bert-base-multilingual-uncased-sentiment
Provides /health, /labels, /predict_explain, /analyze, /docs and a simple root JSON.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from typing import List, Dict, Any
import re, logging
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path

# ---------- config ----------
MODEL_NAME = "nlptown/bert-base-multilingual-uncased-sentiment"
MAX_LEN = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# set thresholds (tweak as needed)
AVG_POLARITY_THRESH_POS = 0.2
AVG_POLARITY_THRESH_NEG = -0.2

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("app_sentiment")

# ---------- load model ----------
logger.info("Loading tokenizer and model (%s) ...", MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()
logger.info("Model loaded on %s", DEVICE)

STAR_TO_SENT = {1: "very_negative", 2: "negative", 3: "neutral", 4: "positive", 5: "very_positive"}
STAR_TO_POLARITY = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}

# ---------- FastAPI + CORS ----------
app = FastAPI(title="Text Sentiment (multilingual)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],    # dev: allow all origins. Lock down in production.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TextIn(BaseModel):
    text: str

# ---------- helpers ----------
def split_sentences(text: str) -> List[str]:
    if not text or not text.strip():
        return []
    parts = [s.strip() for s in re.split(r'(?<=[\.\?\!\u0964\n])\s+|[.!?\n]+', text) if s.strip()]
    return parts if parts else [text.strip()]

def predict_batch(sentences: List[str]) -> List[Dict[str,Any]]:
    if not sentences:
        return []
    enc = tokenizer(sentences, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
        logits = out.logits
        probs = F.softmax(logits, dim=-1).cpu()
    results = []
    for i, sent in enumerate(sentences):
        p = probs[i].tolist()
        probs_map = {str(star): float(p[star-1]) for star in range(1,6)}
        top_idx = int(torch.argmax(probs[i]).item())
        star = top_idx + 1
        polarity = STAR_TO_POLARITY[star]
        results.append({
            "sentence": sent,
            "star": star,
            "star_label": STAR_TO_SENT[star],
            "polarity": polarity,
            "probs": probs_map,
            "top_score": float(p[top_idx])
        })
    return results

def aggregate_results(per_sent: List[Dict[str,Any]]):
    if not per_sent:
        return {
            "avg_star_probs": {},
            "avg_polarity_score": 0.0,
            "vote_counts": {},
            "vote_label": None,
            "final_star": None,
            "final_label": None,
            "confidence": 0.0
        }
    agg_probs = {str(k): 0.0 for k in range(1,6)}
    for p in per_sent:
        for k,v in p["probs"].items():
            agg_probs[k] += float(v)
    n = len(per_sent)
    avg_star_probs = {k: v / n for k, v in agg_probs.items()}

    polarity_map = {"negative": -1, "neutral": 0, "positive": 1}
    avg_polarity_score = sum(polarity_map.get(p["polarity"], 0) for p in per_sent) / n

    vote_counts = {"negative":0, "neutral":0, "positive":0}
    for p in per_sent:
        vote_counts[p["polarity"]] += 1
    vote_label = max(vote_counts.items(), key=lambda x: x[1])[0]

    avg_star_int = int(max(avg_star_probs.items(), key=lambda kv: kv[1])[0])
    final_star = avg_star_int

    if avg_polarity_score >= AVG_POLARITY_THRESH_POS:
        final_label = "positive"
    elif avg_polarity_score <= AVG_POLARITY_THRESH_NEG:
        final_label = "negative"
    else:
        final_label = "neutral"

    mean_top = sum(float(p.get("top_score", 0.0)) for p in per_sent) / n

    return {
        "avg_star_probs": avg_star_probs,
        "avg_polarity_score": float(avg_polarity_score),
        "vote_counts": vote_counts,
        "vote_label": vote_label,
        "final_star": final_star,
        "final_label": final_label,
        "confidence": float(mean_top)
    }

# ---------- endpoints ----------
@app.get("/health")
def health():
    return {"status":"ok", "device": str(DEVICE), "model": MODEL_NAME}

@app.get("/labels")
def labels():
    return {"star_to_sent": STAR_TO_SENT, "star_to_polarity": STAR_TO_POLARITY}

@app.post("/predict_explain")
def predict_explain(payload: TextIn):
    text = payload.text or ""
    if not text.strip():
        raise HTTPException(status_code=400, detail="Empty text")
    sents = split_sentences(text)
    per_sent = predict_batch(sents)
    agg = aggregate_results(per_sent)
    # most influential sentence index for final_star
    target_star = str(agg["final_star"]) if agg.get("final_star") is not None else "3"
    best_idx, best_score = 0, -1.0
    for i,p in enumerate(per_sent):
        sc = p["probs"].get(target_star, 0.0)
        if sc > best_score:
            best_score = sc; best_idx = i
    explanation = {
        "method": "avg_polarity_score_thresholds + majority_vote",
        "most_influential_sentence_index": best_idx,
        "most_influential_sentence_text": per_sent[best_idx]["sentence"] if per_sent else "",
        "most_influential_sentence_score": float(best_score)
    }
    return {"text": text, "sentences": per_sent, "aggregate": agg, "explanation": explanation}

@app.post("/analyze")
def analyze(payload: TextIn):
    text = payload.text or ""
    if not text.strip():
        raise HTTPException(status_code=400, detail="Empty text")
    sents = split_sentences(text)
    per_sent = predict_batch(sents)
    agg = aggregate_results(per_sent)
    return {
        "label": agg["final_label"],
        "star": agg["final_star"],
        "avg_star_probs": agg["avg_star_probs"],
        "vote_counts": agg["vote_counts"],
        "num_sentences": len(per_sent),
        "confidence": agg["confidence"]
    }

@app.get("/")
def root():
    # if there's a static index.html in ./static serve it
    static_idx = Path("static/index.html")
    if static_idx.exists():
        return FileResponse(str(static_idx))
    return JSONResponse({
        "msg": "Sentiment API running",
        "model": MODEL_NAME,
        "device": str(DEVICE),
        "endpoints": ["/health","/labels","/predict_explain","/analyze","/docs"]
    })

# Run directly
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app_sentiment:app", host="127.0.0.1", port=8000, log_level="info")

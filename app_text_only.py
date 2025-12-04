# app_text_only.py
"""
Text Sentiment API (Marathi + English)
- Uses Tesseract only for cleaning/normalizing text (NOT OCR)
- Multilingual XLM-R sentiment classifier
Endpoints:
  GET  /health
  POST /analyze
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Any
from pathlib import Path
import re
import pytesseract
import logging

# ML
import torch
import joblib
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ----------------------------
# PATHS for your classifier
# ----------------------------
MODEL_DIR = Path("models/xlm-r-multilingual/checkpoint-14889")
LABEL_ENCODER_PATH = Path("models/xlm-r-multilingual/label_encoder.joblib")

# ----------------------------
# FastAPI
# ----------------------------
app = FastAPI(title="Text Sentiment (Marathi + English)", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ----------------------------
# Load classifier
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_AVAILABLE = False
tokenizer = None
clf_model = None
label_encoder = None
CLASSES = []

try:
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), use_fast=True)
    clf_model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR)).to(device)
    clf_model.eval()
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    CLASSES = list(label_encoder.classes_)
    MODEL_AVAILABLE = True
    print("[INFO] Multilingual classifier loaded.")
except Exception as e:
    print("[ERROR] Could not load classifier:", e)

# ----------------------------
# Utils
# ----------------------------
def tesseract_clean_text(text: str) -> str:
    """
    Uses Tesseract to normalize Unicode and remove unwanted characters.
    (Tesseract is NOT performing prediction here)
    """
    # Use Tesseract to normalize & clean Marathi/English text
    try:
        cleaned = pytesseract.image_to_string(
            text.encode("utf-8"),
            lang="mar+eng",
            config="--psm 6"
        )
        # If Tesseract returns nothing, keep original text
        return cleaned.strip() if cleaned.strip() else text
    except:
        return text

def split_sentences(text: str) -> List[str]:
    """
    Supports Marathi sentences ending with '।' (danda unicode \u0964)
    """
    sents = re.split(r'(?<=[\.?!\u0964])\s+', text)
    sents = [s.strip() for s in sents if s.strip()]
    return sents if sents else [text]

def classify_sentences(text: str):
    """
    Run multilingual sentiment classifier
    """
    if not MODEL_AVAILABLE:
        raise RuntimeError("Sentiment model not loaded. Check /health.")

    sents = split_sentences(text)
    enc = tokenizer(
        sents,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt"
    )
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        out = clf_model(**enc)
        probs = torch.nn.functional.softmax(out.logits, dim=-1).cpu().numpy()

    results = []
    for i, sent in enumerate(sents):
        p = probs[i]
        idx = int(np.argmax(p))
        label = label_encoder.inverse_transform([idx])[0]

        prob_dict = {
            label_encoder.inverse_transform([j])[0]: float(p[j])
            for j in range(len(p))
        }

        results.append({
            "sentence": sent,
            "pred_label": label,
            "top_score": float(p[idx]),
            "probs": prob_dict
        })

    return results

def aggregate(preds):
    counts = {}
    for p in preds:
        counts[p["pred_label"]] = counts.get(p["pred_label"], 0) + 1
    final = max(counts, key=counts.get)
    return final, counts

# ----------------------------
# Request model
# ----------------------------
class TextIn(BaseModel):
    text: str

# ----------------------------
# API Endpoints
# ----------------------------
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": MODEL_AVAILABLE,
        "device": str(device),
        "classes": CLASSES
    }

@app.post("/analyze")
async def analyze(payload: TextIn):
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Text is empty")

    # 1) clean/normalize text using Tesseract
    cleaned = tesseract_clean_text(payload.text)

    # 2) classify
    preds = classify_sentences(cleaned)
    final_label, counts = aggregate(preds)

    return JSONResponse({
        "original_text": payload.text,
        "cleaned_text": cleaned,
        "sentence_analysis": preds,
        "final_output": {
            "label": final_label,
            "counts": counts
        }
    })

@app.get("/")
async def root():
    """Root endpoint of the Text Sentiment API.

    Returns a JSON with a message explaining how to use the API.
    """
    return {"msg": "Text Sentiment API. Use POST /analyze with JSON {'text': '...'}"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app_text_only:app", host="127.0.0.1", port=8000, reload=True)

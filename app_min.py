# app_min.py
# Minimal OCR + preprocessing + optional sentiment classifier
# Save this file and run with: python -m uvicorn app_min:app --host 127.0.0.1 --port 8000

import os
import io
import base64
import re
from pathlib import Path
from typing import Optional, List, Dict

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Image + CV
from PIL import Image
import numpy as np
import cv2
import imutils

# OCR
import pytesseract

# Optional ML model (transformers/pytorch); wrapped in try/except to be optional
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import joblib
    HAS_TF_MODEL = True
except Exception:
    HAS_TF_MODEL = False

# ---------------------------
# CONFIG
# ---------------------------
MODEL_DIR = Path("models/xlm-r-multilingual/checkpoint-14889")
LABEL_ENCODER_PATH = Path("models/xlm-r-multilingual/label_encoder.joblib")

# Tesseract settings
TESS_LANG = "mar+eng"   # Marathi + English (change if not installed)
TESS_OEM = 1            # LSTM only
TESS_PSM = 6            # Assume a uniform block of text; try 3/4/6 depending on layout

# Preprocessing defaults
DEFAULT_UPSCALE = 2.5

# Max length of text for classification truncation
MAX_TEXT_LEN = 40000

# ---------------------------
# FASTAPI app
# ---------------------------
app = FastAPI(title="OCR + (Optional) Sentiment API", version="1.0")

# ---------------------------
# Optional classifier load
# ---------------------------
classifier = {}
if HAS_TF_MODEL:
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # load tokenizer + model + label encoder if files present
        if MODEL_DIR.exists() and LABEL_ENCODER_PATH.exists():
            tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), fix_mistral_regex=True)
            clf_model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR)).to(device)
            clf_model.eval()
            label_encoder = joblib.load(LABEL_ENCODER_PATH)
            classifier['tokenizer'] = tokenizer
            classifier['model'] = clf_model
            classifier['label_encoder'] = label_encoder
            classifier['device'] = device
            print(f"[INFO] Loaded classifier from {MODEL_DIR} on device {device}")
        else:
            print("[INFO] Classifier files not found — OCR-only mode.")
            HAS_TF_MODEL = False
    except Exception as e:
        print("[WARN] Failed to load classifier (will continue in OCR-only mode):", e)
        HAS_TF_MODEL = False

# ---------------------------
# Utilities: preprocessing + OCR + classification
# ---------------------------

def preprocess_for_ocr(image_bytes: bytes,
                       upscale_factor: float = DEFAULT_UPSCALE,
                       bilateral: bool = True,
                       adaptive_thresh: bool = True) -> bytes:
    """
    Preprocess bytes for OCR. Returns PNG bytes of processed image.
    Steps: decode -> upscale -> grayscale -> denoise -> CLAHE -> deskew -> adaptive threshold ->
           morphological open -> sharpen -> return PNG bytes.
    """
    # decode
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes")

    # convert to RGB (PIL-friendly)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # upscale
    if upscale_factor and upscale_factor != 1.0:
        neww = int(rgb.shape[1] * upscale_factor)
        newh = int(rgb.shape[0] * upscale_factor)
        rgb = cv2.resize(rgb, (neww, newh), interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # denoise
    if bilateral:
        gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    else:
        gray = cv2.medianBlur(gray, 3)

    # CLAHE for contrast
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
    except Exception:
        pass

    # deskew (approx)
    try:
        thresh_tmp = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        coords = np.column_stack(np.where(thresh_tmp > 0))
        if len(coords) > 0:
            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle
            if abs(angle) > 0.5:
                gray = imutils.rotate_bound(gray, angle)
    except Exception:
        pass

    # adaptive threshold
    if adaptive_thresh:
        # blockSize must be odd; tune 31 and C=10 for newspaper
        try:
            gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 31, 10)
        except Exception:
            _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # morphological open to remove small noise
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1,1))
    try:
        gray = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
    except Exception:
        pass

    # optional sharpening
    try:
        kernel_sharp = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
        gray = cv2.filter2D(gray, -1, kernel_sharp)
    except Exception:
        pass

    # convert to PIL and return bytes
    pil = Image.fromarray(gray)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    processed_bytes = buf.getvalue()
    buf.close()
    return processed_bytes

def tesseract_ocr_on_bytes(image_bytes: bytes, lang: str = TESS_LANG, oem: int = TESS_OEM, psm: int = TESS_PSM) -> str:
    """
    Run pytesseract on bytes and return extracted text.
    """
    try:
        pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        # fallback decode via OpenCV
        arr = np.frombuffer(image_bytes, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    config = f"--oem {oem} --psm {psm}"
    text = pytesseract.image_to_string(pil, lang=lang, config=config)
    return text.strip()

def simple_confidence_from_text(text: str) -> float:
    """
    Heuristic confidence: more characters/words => higher confidence (0..1).
    Not a real model confidence but useful for UI.
    """
    if not text:
        return 0.0
    n = len(text)
    # normalize: 0..200 -> 0..1 (caps)
    conf = min(0.95, max(0.05, n / 400.0))
    return float(conf)

# Classification helpers (if classifier loaded)
def classify_text_sentences(text: str, max_len: int = 256, batch_size: int = 32):
    """
    Returns: list of dicts: [{'sentence':..., 'pred_label':..., 'probs':{...}, 'top_score':...}, ...]
    Only available if classifier loaded.
    """
    if not HAS_TF_MODEL or 'model' not in classifier:
        raise RuntimeError("Classifier not available")

    # split into sentences (lightweight splitter)
    sents = [s.strip() for s in re.split(r'(?<=[\.\?\!\u0964\n])\s+', text) if s.strip()]
    if not sents:
        sents = [text.strip()]

    tok = classifier['tokenizer']
    model = classifier['model']
    le = classifier['label_encoder']
    device = classifier['device']

    softmax = torch.nn.Softmax(dim=-1)

    results = []
    # batch inference
    for i in range(0, len(sents), batch_size):
        batch = sents[i:i+batch_size]
        enc = tok(batch, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
        enc = {k:v.to(device) for k,v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
            logits = out.logits
            probs = softmax(logits).cpu().numpy()
        for j, sent in enumerate(batch):
            p = probs[j]
            pred_id = int(p.argmax())
            label = le.inverse_transform([pred_id])[0]
            prob_dict = {le.inverse_transform([k])[0]: float(p[k]) for k in range(len(p))}
            results.append({
                "sentence": sent,
                "pred_label": label,
                "probs": prob_dict,
                "top_score": float(p[pred_id])
            })
    return results

def aggregate_counts(preds: List[Dict]) -> Dict[str,int]:
    counts = {}
    for p in preds:
        counts[p['pred_label']] = counts.get(p['pred_label'], 0) + 1
    return counts

# ---------------------------
# API endpoints
# ---------------------------

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "ocr_engine": "tesseract",
        "classifier_loaded": bool(HAS_TF_MODEL and 'model' in classifier)
    }

@app.post("/ocr")
async def ocr_endpoint(file: UploadFile = File(...)):
    """
    Upload image file -> returns extracted text + confidence + (base64) debug image of preprocessed input
    """
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    # preprocess
    try:
        proc_bytes = preprocess_for_ocr(data, upscale_factor=DEFAULT_UPSCALE)
    except Exception as e:
        # if preprocessing fails, try raw bytes
        proc_bytes = data

    # OCR with Tesseract on processed image
    try:
        text = tesseract_ocr_on_bytes(proc_bytes, lang=TESS_LANG, oem=TESS_OEM, psm=TESS_PSM)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tesseract failed: {e}")

    conf = simple_confidence_from_text(text)

    # return base64 debug image (optional; useful for inspection)
    debug_b64 = base64.b64encode(proc_bytes).decode('utf-8')

    return JSONResponse({
        "extracted_text": text,
        "confidence": conf,
        "engine": "tesseract",
        "debug_image_base64": debug_b64  # small PNG base64; browser can render via data:image/png;base64,...
    })

@app.post("/ocr_and_analyze")
async def ocr_and_analyze_endpoint(file: UploadFile = File(...)):
    """
    Upload image -> OCR (preprocess) -> sentence-wise classification (if model present) -> aggregate
    """
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    # preprocess
    try:
        proc_bytes = preprocess_for_ocr(data, upscale_factor=DEFAULT_UPSCALE)
    except Exception as e:
        proc_bytes = data

    # OCR
    try:
        ocr_text = tesseract_ocr_on_bytes(proc_bytes, lang=TESS_LANG, oem=TESS_OEM, psm=TESS_PSM)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tesseract failed: {e}")

    conf = simple_confidence_from_text(ocr_text)

    # If classifier is loaded, do sentence-wise classification
    result = {
        "extracted_text": ocr_text,
        "ocr_confidence": conf,
        "engine": "tesseract"
    }

    if HAS_TF_MODEL and 'model' in classifier:
        try:
            # trim long text
            txt = ocr_text if len(ocr_text) < MAX_TEXT_LEN else ocr_text[:MAX_TEXT_LEN]
            sentence_analysis = classify_text_sentences(txt, max_len=256, batch_size=16)
            counts = aggregate_counts(sentence_analysis)
            final_label = max(counts, key=counts.get) if counts else None

            result.update({
                "sentence_analysis": sentence_analysis,
                "final_output": {
                    "label": final_label,
                    "counts": counts
                }
            })
        except Exception as e:
            # don't fail entirely if classification has problem
            result['classification_error'] = str(e)

    return JSONResponse(result)

# ---------------------------
# root: simple message
# ---------------------------
@app.get("/")
async def root():
    return {"msg": "OCR service (Tesseract preprocessing). Use /ocr and /ocr_and_analyze."}

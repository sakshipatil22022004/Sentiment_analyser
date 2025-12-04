# app_paddle.py
"""
PaddleOCR + Sentiment API (ready-to-run)
- GET  /health
- POST /ocr             (form file upload) -> returns extracted text + per-variant meta
- POST /ocr_and_analyze (form file upload) -> runs OCR then sentence-wise sentiment classification
- POST /predict_explain (json {"text": "..."}) -> analyze plain text
- GET  /debug/preprocessed?scale=... -> returns preprocessed image (PNG) for visual debugging
"""
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path
import io, os, re, traceback, logging, math, threading

from PIL import Image
import numpy as np
import cv2
import joblib
import torch
import uvicorn

# Note: PaddleOCR is imported lazily inside try_init_paddleocr
ocr_engine = None
PADDLE_AVAILABLE = False
_paddle_init_lock = threading.Lock()
_PADDLE_OCR_INITIALIZED = False

# ---- Transformers classifier (existing) ----
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ----------------------------
# CONFIG
# ----------------------------
ROOT = Path.cwd()
MODEL_DIR = ROOT / "models" / "xlm-r-multilingual" / "checkpoint-14889"
LABEL_ENCODER_PATH = ROOT / "models" / "xlm-r-multilingual" / "label_encoder.joblib"

MAX_LEN = 256

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PADDLE_USE_GPU = torch.cuda.is_available()  # used in /health

# ----------------------------
# Load text classifier
# ----------------------------
if not MODEL_DIR.exists() or not LABEL_ENCODER_PATH.exists():
    logging.warning("Model dir or label encoder not found. Ensure models are at: %s", MODEL_DIR)

# This may raise if model files are missing — keep as-is from your previous setup
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True, fix_mistral_regex=True)
clf_model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
clf_model.eval()
label_encoder = joblib.load(LABEL_ENCODER_PATH)
CLASSES = list(label_encoder.classes_)

# ----------------------------
# PaddleOCR lazy init helper
# ----------------------------
def try_init_paddleocr():
    """Idempotent, thread-safe initializer for PaddleOCR.
    Sets global `ocr_engine` and `PADDLE_AVAILABLE`.
    Safe to call multiple times; cheap once initialized.
    """
    global ocr_engine, PADDLE_AVAILABLE, _PADDLE_OCR_INITIALIZED
    if _PADDLE_OCR_INITIALIZED:
        return

    with _paddle_init_lock:
        if _PADDLE_OCR_INITIALIZED:
            return
        try:
            from paddleocr import PaddleOCR  # type: ignore
            logging.info("Initializing PaddleOCR engine (lang='hi')...")
            # lang 'hi' is good for Devanagari (Hindi/Marathi)
            ocr_engine = PaddleOCR(use_angle_cls=True, lang="hi")
            PADDLE_AVAILABLE = True
            _PADDLE_OCR_INITIALIZED = True
            logging.info("PaddleOCR initialized successfully.")
        except Exception as e:
            ocr_engine = None
            PADDLE_AVAILABLE = False
            _PADDLE_OCR_INITIALIZED = True  # record that we attempted initialization
            logging.warning("PaddleOCR initialization failed (will fallback to pytesseract if available): %s", repr(e))

# ----------------------------
# Helpers - preprocessing, OCR wrapper, classification
# ----------------------------
def read_image_bytes(img_bytes: bytes) -> np.ndarray:
    """Return OpenCV image (BGR) from bytes."""
    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img

def preprocess_for_ocr(img_bgr: np.ndarray, enhance_contrast=True) -> np.ndarray:
    """Preprocessing pipeline to improve OCR for debug endpoint."""
    if img_bgr is None:
        raise ValueError("Received empty image for preprocessing")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    # Upscale small images to help recognition
    if max(h, w) < 1000:
        gray = cv2.resize(gray, (int(w*2), int(h*2)), interpolation=cv2.INTER_LINEAR)

    den = cv2.bilateralFilter(gray, 9, 75, 75)

    if enhance_contrast:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        den = clahe.apply(den)

    th = cv2.adaptiveThreshold(den, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, 15, 10)
    return th

# ---------- BEGIN: enhanced OCR helpers ----------
def deskew_image(gray: np.ndarray) -> np.ndarray:
    """
    Estimate skew angle and rotate to deskew.
    Input: single-channel gray image (numpy)
    """
    try:
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(bw) > 127:
            bw = 255 - bw
        edges = cv2.Canny(bw, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=int(min(gray.shape)/4), maxLineGap=20)
        angle = 0.0
        if lines is not None and len(lines) > 0:
            angles = []
            for x1,y1,x2,y2 in lines[:,0]:
                a = math.degrees(math.atan2(y2-y1, x2-x1))
                angles.append(a)
            med = np.median(angles)
            angle = med
        else:
            coords = np.column_stack(np.where(bw < 255))
            if coords.shape[0] > 0:
                rect = cv2.minAreaRect(coords)
                angle = rect[-1]
                if angle < -45:
                    angle = angle + 90
        if abs(angle) < 0.5:
            return gray
        (h, w) = gray.shape[:2]
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return rotated
    except Exception:
        return gray

def make_variants(img_bgr: np.ndarray) -> List[Dict[str,Any]]:
    """
    Produce multiple preprocessing variants of input BGR image.
    Each variant is dict: {"name": str, "img": gray_numpy}
    """
    variants = []
    gray0 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h,w = gray0.shape
    if max(h,w) < 1200:
        gray0 = cv2.resize(gray0, (int(w*2), int(h*2)), interpolation=cv2.INTER_CUBIC)
    variants.append({"name":"gray_upscaled", "img": gray0})

    try:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        clahe_img = clahe.apply(gray0)
        variants.append({"name":"clahe", "img": clahe_img})
    except Exception:
        clahe_img = gray0

    den = cv2.bilateralFilter(clahe_img, 9, 75, 75)
    variants.append({"name":"bilateral_clahe", "img": den})

    th = cv2.adaptiveThreshold(den, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 10)
    variants.append({"name":"adaptive_thresh", "img": th})
    variants.append({"name":"adaptive_thresh_inverted", "img": 255 - th})

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    opened = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)
    variants.append({"name":"opened", "img": opened})

    blur = cv2.GaussianBlur(gray0, (3,3), 0)
    th2 = cv2.adaptiveThreshold(blur,255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 9)
    variants.append({"name":"blur_thresh", "img": th2})

    heq = cv2.equalizeHist(gray0)
    variants.append({"name":"hist_equal", "img": heq})

    # deskew some useful variants
    desk_names = ["clahe","adaptive_thresh","opened"]
    for v in list(variants):
        if v["name"] in desk_names:
            ds = deskew_image(v["img"])
            variants.append({"name": v["name"]+"_deskew", "img": ds})

    # dedupe by name
    seen = set()
    final = []
    for v in variants:
        if v["name"] not in seen:
            seen.add(v["name"])
            final.append(v)
    return final

def _clean_text_for_score(s: str) -> str:
    if not s:
        return ""
    s2 = re.sub(r'\s+', ' ', s)
    # keep basic punctuation and Devanagari block
    s2 = re.sub(r'[^\w\u0900-\u097F\s\.\,\-]', '', s2)
    return s2.strip()

# Enhanced paddle_ocr_read: returns (chosen_text, meta)
def paddle_ocr_read(img_bytes: bytes) -> Tuple[str, Dict[str,Any]]:
    """
    Enhanced OCR pipeline:
     - create preprocessing variants
     - run PaddleOCR on each (if available)
     - run pytesseract fallback
     - choose best cleaned text and return meta with per-variant results
    returns: chosen_text, meta
    """
    try_init_paddleocr()  # ensure global ocr_engine is attempted

    meta: Dict[str, Any] = {"variants": [], "chosen_engine": None, "chosen_variant": None, "paddle_available": bool(PADDLE_AVAILABLE)}

    img_bgr = read_image_bytes(img_bytes)
    if img_bgr is None:
        return "", meta

    variants = make_variants(img_bgr)

    best_text = ""
    best_score = -1.0
    best_engine = None
    best_variant = None

    # Run Paddle on variants (if available)
    if PADDLE_AVAILABLE and ocr_engine is not None:
        for v in variants:
            name = v["name"]
            gray = v["img"]
            try:
                rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB) if len(gray.shape) == 2 else gray
            except Exception:
                rgb = gray
            try:
                results = ocr_engine.ocr(rgb)
            except Exception as e:
                meta["variants"].append({"name": name, "engine":"paddle", "error": str(e), "text": "", "score": 0.0})
                continue

            pieces = []
            for res in results:
                # typical nested structure or single tuple
                if isinstance(res, list) and len(res) > 0 and isinstance(res[0], list):
                    for box, (txt, score) in res:
                        if txt and txt.strip():
                            pieces.append(txt.strip())
                else:
                    try:
                        box, (txt, score) = res
                        if txt and txt.strip():
                            pieces.append(txt.strip())
                    except Exception:
                        continue
            joined = "\n".join(pieces).strip()
            cleaned = _clean_text_for_score(joined)
            dev_char_ratio = sum(1 for ch in cleaned if '\u0900' <= ch <= '\u097F') / (max(1, len(cleaned)))
            # score heuristic: length weighted by fraction of Devanagari characters
            score = len(cleaned) * (1.0 + dev_char_ratio*0.5)

            meta["variants"].append({"name": name, "engine":"paddle", "text": joined, "cleaned": cleaned, "score": float(score)})

            if score > best_score:
                best_score = score
                best_text = joined
                best_engine = "paddle"
                best_variant = name

    # Always run Tesseract fallback (if available)
    try:
        from PIL import Image as PILImage
        import pytesseract
        base_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        pil_base = PILImage.fromarray(base_gray).convert("RGB")
        try:
            tess_text_base = pytesseract.image_to_string(pil_base, lang="mar+eng")
        except Exception:
            tess_text_base = pytesseract.image_to_string(pil_base)
        cleaned_base = _clean_text_for_score(tess_text_base)
        dev_char_ratio_base = sum(1 for ch in cleaned_base if '\u0900' <= ch <= '\u097F') / (max(1,len(cleaned_base)))
        score_base = len(cleaned_base) * (1.0 + dev_char_ratio_base*0.5)
        meta["variants"].append({"name":"tesseract_original", "engine":"tesseract", "text": tess_text_base, "cleaned": cleaned_base, "score": float(score_base)})
        if score_base > best_score:
            best_score = score_base
            best_text = tess_text_base
            best_engine = "tesseract"
            best_variant = "tesseract_original"

        # Run Tesseract on best Paddle variant too (helps if Paddle selected variant but tesseract can be better)
        if best_variant and best_engine == "paddle":
            v_img = next((v["img"] for v in variants if v["name"]==best_variant), None)
            if v_img is not None:
                pil_v = PILImage.fromarray(v_img).convert("RGB")
                try:
                    tess_text_v = pytesseract.image_to_string(pil_v, lang="mar+eng")
                except Exception:
                    tess_text_v = pytesseract.image_to_string(pil_v)
                cleaned_v = _clean_text_for_score(tess_text_v)
                dev_char_ratio_v = sum(1 for ch in cleaned_v if '\u0900' <= ch <= '\u097F') / (max(1,len(cleaned_v)))
                score_v = len(cleaned_v) * (1.0 + dev_char_ratio_v*0.5)
                meta["variants"].append({"name":"tesseract_on_best_variant", "engine":"tesseract", "text": tess_text_v, "cleaned": cleaned_v, "score": float(score_v)})
                if score_v > best_score:
                    best_score = score_v
                    best_text = tess_text_v
                    best_engine = "tesseract"
                    best_variant = "tesseract_on_best_variant"

    except Exception as e:
        meta.setdefault("tesseract_error", str(e))

    meta["chosen_engine"] = best_engine
    meta["chosen_variant"] = best_variant
    meta["best_score"] = float(best_score) if best_score is not None else 0.0
    chosen_text = best_text or ""
    return chosen_text, meta
# ---------- END: enhanced OCR helpers ----------

# ----------------------------
# Sentence splitting + classification helpers
# ----------------------------
def split_sentences(text: str) -> List[str]:
    # split on punctuation and newlines; keep Devanagari danda \u0964
    sents = [s.strip() for s in re.split(r'(?<=[\.\?\!\u0964\n])\s+|[.!?\n]', text) if s.strip()]
    return sents if sents else [text.strip()]

def classify_sentences(text: str):
    sents = split_sentences(text)
    if not sents or (len(sents) == 1 and not sents[0]):
        return []
    enc = tokenizer(sents, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    enc = {k: v.to(device) for k,v in enc.items()}
    with torch.no_grad():
        out = clf_model(**enc)
        logits = out.logits
        probs = torch.nn.functional.softmax(logits, dim=-1).cpu().numpy()

    results = []
    for i, sent in enumerate(sents):
        p = probs[i]
        idx = int(p.argmax())
        label = label_encoder.inverse_transform([idx])[0]
        prob_dict = {label_encoder.inverse_transform([j])[0]: float(p[j]) for j in range(len(p))}
        results.append({
            "sentence": sent,
            "pred_label": label,
            "probs": prob_dict,
            "top_score": float(p[idx])
        })
    return results

def aggregate_sentiment(preds: List[Dict[str,Any]]):
    counts = {c: 0 for c in CLASSES}
    for p in preds:
        counts[p["pred_label"]] += 1
    final = max(counts, key=counts.get) if preds else None
    return final, counts

# ----------------------------
# FastAPI app
# ----------------------------
app = FastAPI(title="PaddleOCR + Sentiment API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Static files mount: only mount if directory exists
try:
    from fastapi.staticfiles import StaticFiles
    static_dir = Path("static")
    if static_dir.exists() and static_dir.is_dir():
        app.mount("/static", StaticFiles(directory="static"), name="static")
except Exception:
    logging.debug("Could not mount static directory.")

# Initialize PaddleOCR at startup (lazy). App still runs if Paddle init fails.
@app.on_event("startup")
def startup_event():
    try:
        try_init_paddleocr()
    except Exception:
        logging.exception("Unexpected error during PaddleOCR startup initialization")

@app.get("/health")
async def health():
    return {"status":"ok", "device": str(device), "ocr_engine": ("PaddleOCR" if PADDLE_AVAILABLE else "pytesseract/fallback"), "paddle_available": bool(PADDLE_AVAILABLE), "paddle_use_gpu": bool(PADDLE_USE_GPU)}

@app.post("/ocr")
async def ocr_endpoint(file: UploadFile = File(...)):
    img_bytes = await file.read()
    full_text, meta = paddle_ocr_read(img_bytes)
    if not full_text:
        raise HTTPException(status_code=400, detail="No text extracted")
    return {"extracted_text": full_text, "ocr_meta": meta}

@app.post("/ocr_and_analyze")
async def ocr_and_analyze(file: UploadFile = File(...)):
    img_bytes = await file.read()
    full_text, meta = paddle_ocr_read(img_bytes)
    if not full_text:
        raise HTTPException(status_code=400, detail="No text extracted")
    sentence_analysis = classify_sentences(full_text)
    final_label, counts = aggregate_sentiment(sentence_analysis)
    return {
        "extracted_text": full_text,
        "ocr_meta": meta,
        "sentence_analysis": sentence_analysis,
        "final_output": {"label": final_label, "counts": counts}
    }

@app.post("/predict_explain")
async def predict_explain(payload: Dict[str,Any]):
    text = payload.get("text","")
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Empty text")
    preds = classify_sentences(text)
    cls_list = list(preds[0]["probs"].keys()) if preds else CLASSES
    agg = {c: 0.0 for c in cls_list}
    for p in preds:
        for c,v in p["probs"].items():
            agg[c] += float(v)
    n = max(1,len(preds))
    avg_probs = {c: agg[c]/n for c in cls_list}
    soft_label = max(avg_probs.items(), key=lambda x:x[1])[0]
    votes = {c:0 for c in cls_list}
    for p in preds:
        votes[p["pred_label"]] += 1
    hard_label = max(votes.items(), key=lambda x:x[1])[0]
    best_idx, best_score = 0, -1.0
    for i,p in enumerate(preds):
        score = p["probs"].get(soft_label, 0.0)
        if score > best_score:
            best_score = score; best_idx = i
    explanation = {
        "method":"avg_prob + majority",
        "soft_label": soft_label,
        "soft_label_score": avg_probs[soft_label],
        "hard_label": hard_label,
        "num_sentences": len(preds),
        "most_influential_sentence_index": best_idx,
        "most_influential_sentence_text": preds[best_idx]["sentence"] if preds else "",
        "most_influential_sentence_score": float(best_score)
    }
    return {"text":text, "sentences":preds, "aggregate":{"avg_probabilities":avg_probs,"avg_label":soft_label,"vote_counts":votes,"vote_label":hard_label}, "explanation":explanation}

@app.get("/debug/preprocessed")
async def debug_preprocessed(scale: float = Query(1.0, gt=0.1, le=4.0)):
    sample = Path("static/test.jpg")
    if not sample.exists():
        return JSONResponse({"error":"place static/test.jpg to use this endpoint for debugging"}, status_code=404)
    img_bytes = sample.read_bytes()
    img_bgr = read_image_bytes(img_bytes)
    pre = preprocess_for_ocr(img_bgr)
    h,w = pre.shape
    pre_resized = cv2.resize(pre, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_LINEAR)
    is_success, buffer = cv2.imencode(".png", pre_resized)
    return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/png")

@app.get("/")
def root():
    index = Path("static/index.html")
    if index.exists():
        return FileResponse(index)
    return {"msg":"Paddle OCR app running. Use /ocr and /ocr_and_analyze."}

if __name__ == "__main__":
    uvicorn.run("app_paddle:app", host="127.0.0.1", port=8000, reload=True)

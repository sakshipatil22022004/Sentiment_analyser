import os, io
from pathlib import Path
from jiwer import wer, cer
from PIL import Image

from app import florence_ocr, tesseract_ocr

TEST_DIR = Path("tests/ocr_marathi")

def load_text(gt_path):
    return Path(gt_path).read_text(encoding="utf-8")

def evaluate():
    results = []

    for img_path in TEST_DIR.glob("*.png"):
        gt_path = img_path.with_suffix(".txt")
        if not gt_path.exists():
            print(f"No GT for {img_path}")
            continue

        gt = load_text(gt_path)
        img_bytes = open(img_path, "rb").read()

        flo = florence_ocr(img_bytes)
        tess = tesseract_ocr(img_bytes)

        results.append({
            "image": img_path.name,
            "florence_cer": cer(gt, flo),
            "florence_wer": wer(gt, flo),
            "tesseract_cer": cer(gt, tess),
            "tesseract_wer": wer(gt, tess),
        })

    for r in results:
        print("\n---", r["image"], "---")
        print("Florence-2  CER:", r["florence_cer"], "WER:", r["florence_wer"])
        print("Tesseract   CER:", r["tesseract_cer"], "WER:", r["tesseract_wer"])


# evaluate_ocr_quality.py
import glob, json
from ocr_helpers import ensemble_ocr, clean_extracted_text
import Levenshtein as L

def cer(ref, hyp):
    return L.distance(ref, hyp) / max(1, len(ref))

def wer(ref, hyp):
    r_words = ref.split()
    h_words = hyp.split()
    return L.distance(" ".join(r_words), " ".join(h_words)) / max(1, len(r_words))

tests = glob.glob("tests/ocr_marathi/*.jpg")
results = []
for t in tests:
    with open(t, "rb") as f:
        img = f.read()
    out, meta = ensemble_ocr(img)
    # put ground truth text in tests/ocr_marathi/gt/<filename>.txt
    gt_path = t.replace(".jpg", ".txt")
    try:
        with open(gt_path, "r", encoding="utf-8") as g:
            ref = g.read().strip()
    except FileNotFoundError:
        ref = ""
    results.append((t, ref, out, cer(ref, out) if ref else None, wer(ref, out) if ref else None))

# print summary
for r in results:
    print(r[0], "CER:", r[3], "WER:", r[4])

if __name__ == "__main__":
    evaluate()

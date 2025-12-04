# ocr_sentiment.py
import sys
from pathlib import Path

# PaddleOCR
from paddleocr import PaddleOCR

# Transformers (Hugging Face) for sentiment
from transformers import pipeline
import torch


def get_sentiment_pipeline():
    """
    Initializes the HuggingFace sentiment pipeline.
    Uses GPU if PyTorch CUDA is available.
    """
    device = 0 if torch.cuda.is_available() else -1
    print("torch.cuda.is_available():", torch.cuda.is_available(), " → pipeline device:", device)

    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        device=device
    )


def ocr_image(image_path):
    ocr = PaddleOCR(
        lang="mr",                       # Marathi OCR (change to "en" if needed)
        use_textline_orientation=True,   # replaces deprecated use_angle_cls
        device="gpu:0"                   # GPU enabled
    )

    # OCR processing
    result = ocr.ocr(str(image_path))

    # Extract text cleanly
    texts = []
    for page in result:
        for line in page:
            if len(line) >= 2:
                text = line[1][0]    # line[1] = (text, confidence)
                texts.append(text)

    return texts


def ocr_and_sentiment(image_path: str):
    """
    Performs OCR + sentiment analysis.
    """

    img = Path(image_path)
    if not img.exists():
        raise SystemExit(f"ERROR: image not found: {image_path}")

    # 1) OCR
    print("\n📄 Running OCR...")
    texts = ocr_image(img)
    print("OCR extracted lines:", texts)

    # 2) Sentiment
    print("\n🧠 Running Sentiment Analysis...")
    sent_pipe = get_sentiment_pipeline()

    joined = " ".join(texts).strip()
    results = {}

    # Overall sentiment for the full text
    if joined:
        results["joined"] = sent_pipe(joined, truncation=True)

    # Per-line sentiment
    results["per_line"] = [
        {"text": t, "sentiment": sent_pipe(t, truncation=True)}
        for t in texts
    ]

    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ocr_sentiment.py <imagefile>")
        raise SystemExit(1)

    out = ocr_and_sentiment(sys.argv[1])

    import json
    print("\n\n=== FINAL OUTPUT ===")
    print(json.dumps(out, indent=2, ensure_ascii=False))

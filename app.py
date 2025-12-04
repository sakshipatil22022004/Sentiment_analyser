# app.py
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from paddleocr import PaddleOCR
from transformers import pipeline
import torch
from tempfile import NamedTemporaryFile

app = FastAPI(title="OCR + Sentiment API")

# Initialize once at startup
USE_GPU = True if torch.cuda.is_available() else False
ocr = PaddleOCR(use_angle_cls=True, lang="en", use_gpu=USE_GPU)
sent_pipe = pipeline("sentiment-analysis",
                     model="distilbert-base-uncased-finetuned-sst-2-english",
                     device=0 if torch.cuda.is_available() else -1)

@app.post("/ocr_sentiment")
async def ocr_sentiment(file: UploadFile = File(...)):
    # save upload to temp file
    """
    Runs OCR on an image and performs sentiment analysis on the extracted text.

    Args:
        file: The image to be processed.

    Returns:
        A JSON response containing the extracted text, sentiment analysis for the
        extracted text and sentiment analysis for each line of the extracted text.
    """
    with NamedTemporaryFile(suffix=(Path := file.filename), delete=True) as tmp:
        tmp.write(await file.read())
        tmp.flush()
        # OCR
        ocr_res = ocr.ocr(tmp.name, cls=True)
    # extract text (same logic as in the script)
    texts = []
    for line in ocr_res:
        if isinstance(line, list) and len(line) > 0 and isinstance(line[0], list):
            for item in line:
                if len(item) >= 2 and isinstance(item[1], tuple):
                    texts.append(item[1][0])
                elif len(item) >= 2 and isinstance(item[1], str):
                    texts.append(item[1])
        else:
            try:
                texts.append(line[1][0])
            except Exception:
                pass
    joined = " ".join(texts).strip()
    response = {"ocr_lines": texts}
    if joined:
        response["sentiment_joined"] = sent_pipe(joined, truncation=True)
    response["sentiment_per_line"] = [ {"text": t, "pred": sent_pipe(t, truncation=True)} for t in texts ]
    return JSONResponse(response)

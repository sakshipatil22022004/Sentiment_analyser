# ocr_helpers.py
import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps
import io
import easyocr
import pytesseract
import re
from typing import Tuple, List

# initialize EasyOCR once
_reader = easyocr.Reader(['mr','en'], gpu=False)  # set gpu=True if you have CUDA

def pil_to_cv(img_pil: Image.Image):
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def cv_to_pil(cv_img):
    return Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))

def increase_dpi(img: Image.Image, scale: int = 2):
    w, h = img.size
    return img.resize((w*scale, h*scale), Image.LANCZOS)

def denoise_and_contrast(img: Image.Image) -> Image.Image:
    # convert to gray, bilateral filter for denoise, CLAHE for contrast
    arr = np.array(img.convert('L'))
    arr = cv2.bilateralFilter(arr, d=9, sigmaColor=75, sigmaSpace=75)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    arr = clahe.apply(arr)
    return Image.fromarray(arr)

def binarize(img: Image.Image) -> Image.Image:
    arr = np.array(img.convert('L'))
    th = cv2.adaptiveThreshold(arr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 11, 2)
    return Image.fromarray(th)

def deskew(img: Image.Image) -> Image.Image:
    # compute angle via moments (works for small skew)
    gray = np.array(img.convert('L'))
    coords = np.column_stack(np.where(gray < 255))
    if coords.shape[0] < 10:
        return img
    rect = cv2.minAreaRect(coords)
    angle = rect[-1]
    if angle < -45:
        angle = 90 + angle
    M = cv2.getRotationMatrix2D((img.width/2, img.height/2), angle, 1.0)
    rotated = cv2.warpAffine(np.array(img), M, (img.width, img.height),
                             flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(rotated)

def morphological_clean(img: Image.Image) -> Image.Image:
    arr = np.array(img.convert('L'))
    kernel = np.ones((1,1), np.uint8)
    opened = cv2.morphologyEx(arr, cv2.MORPH_OPEN, kernel)
    return Image.fromarray(opened)

def preprocess_for_ocr(image_bytes: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    # 1) upscale
    img = increase_dpi(img, scale=2)
    # 2) deskew
    img = deskew(img)
    # 3) denoise + contrast
    img = denoise_and_contrast(img)
    # 4) binarize
    img = binarize(img)
    # 5) morphological clean
    img = morphological_clean(img)
    return img

# Basic cleanup of OCR text
def clean_extracted_text(txt: str) -> str:
    # normalize multiple spaces/newlines, remove spurious chars
    txt = txt.replace('\r','\n')
    txt = re.sub(r'\n{2,}', '\n\n', txt)
    txt = re.sub(r'[^\S\r\n]+', ' ', txt)  # collapse spaces
    # remove weird ASCII artifacts often from OCR:
    txt = re.sub(r'[^\u0900-\u097F0-9A-Za-z\.,\-–—:;()\n ]+', '', txt)
    txt = txt.strip()
    return txt

def easyocr_read(img: Image.Image) -> str:
    # returns the concatenated text (line order from EasyOCR)
    res = _reader.readtext(np.array(img), detail=0, paragraph=True)
    return "\n".join([r for r in res if r and r.strip()])

def tesseract_read(img: Image.Image, langs="eng+mar") -> str:
    try:
        txt = pytesseract.image_to_string(img, lang=langs)
    except Exception:
        txt = pytesseract.image_to_string(img)
    return txt

def ensemble_ocr(image_bytes: bytes, prefer='auto') -> Tuple[str, dict]:
    """
    Preprocess -> run EasyOCR and Tesseract -> merge heuristically.
    Returns: (final_text, {'easy_len':..., 'tess_len':..., 'easy':..., 'tess':...})
    """
    img = preprocess_for_ocr(image_bytes)

    easy_txt = easyocr_read(img)
    tess_txt = tesseract_read(img)

    easy_cln = clean_extracted_text(easy_txt)
    tess_cln = clean_extracted_text(tess_txt)

    # prefer the longer non-empty result (good heuristic for newspapers)
    if len(easy_cln) >= len(tess_cln):
        final = easy_cln
        src = 'easyocr'
    else:
        final = tess_cln
        src = 'tesseract'

    meta = {'easy_len': len(easy_cln), 'tess_len': len(tess_cln),
            'easy': easy_cln, 'tesseract': tess_cln, 'chosen': src}
    return final, meta

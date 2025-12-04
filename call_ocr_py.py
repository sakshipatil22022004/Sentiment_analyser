# call_ocr_py.py
import requests
path = r"C:\Sentiment Analyzer\tests\ocr_marathi\Picture5.jpg"   # change to your file
url = "http://127.0.0.1:8000/ocr_and_analyze"
with open(path, "rb") as f:
    files = {"file": ("image.jpg", f, "image/jpeg")}
    r = requests.post(url, files=files, timeout=120)
print("status", r.status_code)
print(r.json())

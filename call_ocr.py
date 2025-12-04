import requests, json, os

img_path = r"C:\Sentiment Analyzer\tests\ocr_marathi\Picture5.jpg"
url = "http://127.0.0.1:8000/ocr"               # or "/ocr_and_analyze"

with open(img_path, "rb") as f:
    files = {"file": ("Picture5.jpg", f, "image/jpeg")}
    r = requests.post(url, files=files, timeout=60)

print("HTTP", r.status_code)
try:
    j = r.json()
except Exception as e:
    print("Non-JSON response:", r.text)
    raise

# Pretty print
print(json.dumps(j, indent=2, ensure_ascii=False))

# quick access
print("\n--- extracted_text ---\n")
print(j.get("extracted_text") or j.get("text") or j.get("extracted_text", "NO TEXT"))
print("\nengine:", j.get("engine", j.get("ocr_engine", "unknown")))
print("confidence:", j.get("confidence", j.get("ocr_confidence", "n/a")))

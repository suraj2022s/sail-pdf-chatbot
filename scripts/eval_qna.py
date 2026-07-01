"""Minimal sanity check for the pipeline.
Run after you've uploaded and ingested at least one PDF in the UI.
"""
import json
import os
import sys

import requests

BACKEND = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
HEADERS = {"X-API-Key": os.environ["API_KEY"]} if os.getenv("API_KEY") else {}

q = sys.argv[1] if len(sys.argv) > 1 else "Give me a 3-bullet executive summary of the document."
payload = {"question": q, "collection": os.getenv("COLLECTION", "default"), "top_k": 6}
r = requests.post(f"{BACKEND}/chat", json=payload, headers=HEADERS, timeout=180)
print(r.status_code)
print(json.dumps(r.json(), indent=2, ensure_ascii=False))

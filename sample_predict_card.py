#!/usr/bin/env python3
import json
import urllib.request

body = json.dumps({"rank": "7", "suit": "hearts"}).encode()
req = urllib.request.Request(
    "http://127.0.0.1:8000/predict/card",
    data=body,
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=10) as resp:
    print(resp.read().decode())
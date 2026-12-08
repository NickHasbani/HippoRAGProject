import json
import subprocess
import time
import urllib.request
from pathlib import Path

BASE_URL = "http://localhost:11434/v1"
MODEL = "llama3.1:8b"
PROMPT = "What is the capital of France? Answer in one word."

body = {
    "model": MODEL,
    "messages": [{"role": "user", "content": PROMPT}],
    "temperature": 0,
    "max_tokens": 20,
}

req = urllib.request.Request(
    f"{BASE_URL}/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
start = time.perf_counter()
with urllib.request.urlopen(req, timeout=300) as resp:
    reply = json.load(resp)
latency_s = time.perf_counter() - start

vram = subprocess.run(
    ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
    capture_output=True, text=True,
).stdout.strip()

record = {
    "model": MODEL,
    "endpoint": BASE_URL,
    "prompt": PROMPT,
    "answer": reply["choices"][0]["message"]["content"],
    "usage": reply.get("usage"),
    "latency_s": round(latency_s, 3),  # first call includes model load
    "gpu_mem_used_total_mib": vram,  # whole GPU
}
print(json.dumps(record, indent=2))

out = Path(__file__).resolve().parent.parent / "results" / "llm_test.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(record, indent=2))
print(f"saved to {out}")

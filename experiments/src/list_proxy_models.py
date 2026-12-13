"""List the model names your LiteLLM proxy offers, to fill in MODEL_* in .env."""
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

base = (os.getenv("LITELLM_PROXY_API_BASE") or "").rstrip("/")
key = os.getenv("LITELLM_PROXY_API_KEY")
if not base:
    raise SystemExit("Set LITELLM_PROXY_API_BASE in .env first.")

resp = httpx.get(f"{base}/v1/models", headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=30)
resp.raise_for_status()
ids = sorted(m["id"] for m in resp.json().get("data", []))
hints = ("jev", "luna", "decision", "decider", "clef", "laya")
print("Likely decision models:")
for i in ids:
    if any(h in i.lower() for h in hints):
        print(f"  litellm_proxy/{i}")
print(f"\nAll {len(ids)} models on the proxy:")
for i in ids:
    print(f"  {i}")

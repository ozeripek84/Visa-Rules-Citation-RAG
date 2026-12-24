"""Settings from the environment (or `.env`). Switching provider is one variable: LLM_PROVIDER."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
CORPUS = Path(os.getenv("CORPUS_DIR", ROOT / "data" / "corpus"))
CACHE = Path(os.getenv("CACHE_DIR", ROOT / ".cache"))
LOG_FILE = Path(os.getenv("LOG_FILE", ROOT / "logs" / "requests.jsonl"))

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "local")  # local | anthropic | openai
LLM_MODEL = os.getenv("LLM_MODEL") or {
    "local": "visa-rules-occ",
    "anthropic": "claude-opus-5-6",
}.get(LLM_PROVIDER, "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL") or ("http://127.0.0.1:11434/v1" if LLM_PROVIDER == "local" else None)

# USD per million tokens (input, output), checked 2026-12-24. Unknown models log a null cost.
PRICES = {
    "visa-rules-occ": (0.0, 0.0),
    "claude-opus-5-6": (4.0, 20.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-haiku-5-5": (0.1, 0.5),
}

TOP_K = 5
CANDIDATES = 20  # how many fused hits the re-ranker sees

# Chosen on evals/dev.jsonl, never on the test set (see evals/tune.py). No value in the sweep changed an
# answer there: 0.0 only saves the model call on hopeless questions (the lowest answerable one scored 4.1),
# and 0.6 stays as a safety net.
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "0.0"))
MIN_SUPPORT = float(os.getenv("MIN_SUPPORT", "0.6"))

DISCLAIMER = (
    "This is not legal advice. Rules and amounts change: "
    "check the linked official source before you act on it."
)
NOT_FOUND = "Not found in the documents."

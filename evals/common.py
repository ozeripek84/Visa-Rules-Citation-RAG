"""Shared by the eval scripts: the question sets, a draft cache and the key-fact scorer."""

import hashlib
import json
import re
import time
from pathlib import Path

from visa_rag import config, numbers
from visa_rag.llm import Draft

EVALS = Path(__file__).parent
RESULTS = EVALS / "results"


def load_set(name: str) -> list[dict]:
    return [json.loads(line) for line in (EVALS / f"{name}.jsonl").open(encoding="utf-8")]


def stated(fact: str, text: str) -> bool:
    """Numbers compare by value (`€5.942,00` = `€5,942`), words compare as whole words."""
    if numbers.tokens(fact):
        rest = numbers.NUMBER.sub("", re.sub(r"[£€]", "", fact)).strip()
        return numbers.values(fact) <= numbers.values(text) and rest.lower().rstrip("s") in text.lower()
    return re.search(rf"(?<!\w){re.escape(fact.strip().lower())}", text.lower()) is not None


def is_correct(row: dict, answer: str) -> bool:
    """Every fact group must be stated; within a group any alternative will do."""
    if row["kind"] == "yesno":
        polarity = re.match(r"\W*(yes|no)\b", answer.lower())
        if polarity:
            return row["reference"].lower().startswith(polarity[1])
    return all(any(stated(fact, answer) for fact in group) for group in row["facts"])


class CachedLLM:
    """Decoding is greedy, so a prompt already answered by this model is not sent again."""

    def __init__(self, llm):
        self.llm = llm
        self.path = config.CACHE / "drafts.jsonl"
        lines = self.path.read_text(encoding="utf-8").splitlines() if self.path.exists() else []
        self.store = {row["key"]: row for row in map(json.loads, lines)}
        modelfile = (config.ROOT / "Modelfile").read_text() if config.LLM_PROVIDER == "ollama" else ""
        self.version = config.LLM_MODEL + modelfile
        self.last_ms = 0

    def answer(self, question: str, sources: list[str]) -> Draft:
        key = hashlib.sha256("\0".join([self.version, question, *sources]).encode()).hexdigest()
        if key not in self.store:
            started = time.perf_counter()
            draft = self.llm.answer(question, sources)
            row = {"key": key, "ms": round((time.perf_counter() - started) * 1000), "draft": draft.__dict__}
            self.store[key] = row
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.last_ms = self.store[key]["ms"]
        return Draft(**self.store[key]["draft"])

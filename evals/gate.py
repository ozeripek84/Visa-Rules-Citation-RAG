"""Hand the results to rag-evalkit, which stops a change that makes the answers worse.

uv run evals/gate.py             write .cache/runs/*.json, fail if rag-evalkit counts other numbers
uv run evals/gate.py --accept    also make the present answers of the full service the baseline.json

CI then compares .cache/runs/full.json with the baseline, question by question.
"""

import json
import sys

from common import EVALS, RESULTS
from rag_evalkit import metrics, runs

from visa_rag import config

# Our name for a number, and the name that rag-evalkit has for it.
SAME = {
    "answerable": "answerable",
    "unanswerable": "unanswerable",
    "recall_at_5": "hit_rate",
    "correct": "correct",
    "answer_accuracy": "accuracy",
    "wrong_answers": "wrong",
    "false_refusals": "not_answered",
    "fabricated": "invented",
    "refusal_accuracy": "refusal_accuracy",
    "citation_accuracy": "citation_accuracy",
    "median_tokens_in": "tokens_in_p50",
    "median_tokens_out": "tokens_out_p50",
    "median_llm_ms": "ms_p50",
}


def as_run(name: str, data: dict) -> dict:
    return {
        "project": "Visa-Rules-Citation-RAG",
        "name": name,
        "date": data["date"],
        "set": f"{data['set']}, {len(data['configs'][name]['rows'])} questions",
        "settings": {"model": data["model"]},
        "rows": [
            {
                "id": r["id"],
                "slice": r["kind"],
                "answerable": r["answerable"],
                "answered": r["answered"],
                "correct": r["correct"],
                "evidence": [r["recall"]] if r["answerable"] else [],
                "citations": [c["gold_paragraph"] for c in r["claims"]],
                "ms": r["llm_ms"],
                "tokens_in": r["tokens_in"],
                "tokens_out": r["tokens_out"],
                "answer": r["answer"],
            }
            for r in data["configs"][name]["rows"]
        ],
    }


def main() -> None:
    data = json.loads((RESULTS / "golden-visa-rules-occ.json").read_text(encoding="utf-8"))
    checked, differ = 0, []
    for name, stored in data["configs"].items():
        run = as_run(name, data)
        counted = metrics.score(run["rows"])
        for ours, theirs in SAME.items():
            a, b = stored["summary"][ours], counted[theirs]
            checked += 1
            if a != b and (a is None or b is None or round(b, 4) != a):
                differ.append(f"{name} {ours}: {a} here, {b} in rag-evalkit")
        runs.write(config.CACHE / "runs" / f"{name}.json", run)
        if name == "full" and "--accept" in sys.argv:
            runs.write(EVALS / "baseline.json", run | {"name": "accepted"})
    print(f"{checked} numbers compared with rag-evalkit, {len(differ)} differ", *differ, sep="\n")
    sys.exit(bool(differ))


if __name__ == "__main__":
    main()

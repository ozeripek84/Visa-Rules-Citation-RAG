"""Run the ablation: uv run python evals/run.py [--set golden|dev] [--retrieval-only]"""

import argparse
import json
import re
import statistics
import sys
from datetime import UTC, datetime

from common import RESULTS, CachedLLM, is_correct, load_set

from visa_rag import config, numbers
from visa_rag.answer import Assistant
from visa_rag.corpus import load
from visa_rag.llm import connect
from visa_rag.search import Search

CONFIGS = {
    "dense": {"mode": "dense", "grounded": False},
    "hybrid": {"mode": "hybrid", "grounded": False},
    "rerank": {"mode": "rerank", "grounded": False},
    "full": {"mode": "rerank", "grounded": True},
    # Negative controls: every question gets the paragraphs retrieved for another question.
    "rerank_shuffled": {"mode": "rerank", "grounded": False, "shuffled": True},
    "full_shuffled": {"mode": "rerank", "grounded": True, "shuffled": True},
}
RECALL_FLOOR = 0.85  # CI fails below this


def holds_evidence(row: dict, chunk) -> bool:
    text = re.sub(r"\s+", " ", chunk.text)
    return any(e["doc"] == chunk.doc_id and e["text"] in text for e in row["evidence"])


def record(row: dict, result, llm_ms: int) -> dict:
    chunks = [c for c, _ in result.hits]
    retrieved = " ".join(c.indexed for c in chunks)
    in_answer = numbers.tokens(result.answer) if result.answered else []
    out = {
        "id": row["id"],
        "kind": row["kind"],
        "answerable": row["answerable"],
        "answered": result.answered,
        "reason": result.reason,
        "answer": result.answer if result.answered else "",
        "draft": result.draft,
        "correct": result.answered and is_correct(row, result.answer)
        if row["answerable"]
        else not result.answered,
        "retrieved": [c.id for c in chunks],
        "top_score": round(result.hits[0][1], 3),
        "recall": any(holds_evidence(row, c) for c in chunks) if row["answerable"] else None,
        "numbers": len(in_answer),
        "numbers_verbatim": sum(n in numbers.tokens(retrieved) for n in in_answer),
        "claims": [
            {
                "text": c.text,
                "chunk": c.chunk.id,
                "quotes": c.quotes,
                "support": c.support,
                "gold_paragraph": holds_evidence(row, c.chunk),
                "quotes_verbatim": all(q in c.chunk.text for q in c.quotes),
            }
            for c in result.claims
        ],
        "tokens_in": result.tokens_in,
        "tokens_out": result.tokens_out,
        "llm_ms": llm_ms if result.tokens_out else 0,
    }
    return out


def rate(values: list) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summarise(rows: list[dict]) -> dict:
    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    claims = [c for r in yes for c in r["claims"]]
    return {
        "answerable": len(yes),
        "unanswerable": len(no),
        "recall_at_5": rate([r["recall"] for r in yes]),
        "correct": sum(r["correct"] for r in yes),
        "answer_accuracy": rate([r["correct"] for r in yes]),
        "wrong_answers": sum(r["answered"] and not r["correct"] for r in yes),
        "false_refusals": sum(not r["answered"] for r in yes),
        "fabricated": sum(r["answered"] for r in no),
        "refusal_accuracy": rate([r["correct"] for r in no]),
        "citation_accuracy": rate([c["gold_paragraph"] for c in claims]),
        "claims": len(claims),
        "quotes_verbatim": rate([c["quotes_verbatim"] for r in rows for c in r["claims"]]),
        "numbers": sum(r["numbers"] for r in rows),
        "numbers_verbatim": sum(r["numbers_verbatim"] for r in rows),
        "median_tokens_in": statistics.median([r["tokens_in"] for r in rows]),
        "median_tokens_out": statistics.median([r["tokens_out"] for r in rows]),
        "median_llm_ms": statistics.median([r["llm_ms"] for r in rows]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="golden", choices=["golden", "dev"])
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--configs", nargs="*", default=list(CONFIGS))
    args = parser.parse_args()

    questions = load_set(args.set)
    chunks = load(config.CORPUS)
    search = Search(chunks)

    if args.retrieval_only:
        answerable = [q for q in questions if q["answerable"]]
        recalls = {
            mode: rate(
                [any(holds_evidence(q, c) for c, _ in search(q["question"], mode)) for q in answerable]
            )
            for mode in ("dense", "hybrid", "rerank")
        }
        print(f"recall@5 on {len(answerable)} answerable questions: {recalls}")
        sys.exit(recalls["rerank"] < RECALL_FLOOR)

    llm = CachedLLM(connect())
    assistant = Assistant(search, llm)
    hits = {}
    out = {
        "set": args.set,
        "date": datetime.now(UTC).date().isoformat(),
        "model": config.LLM_MODEL,
        "chunks": len(chunks),
        "min_rerank_score": config.MIN_RERANK_SCORE,
        "min_support": config.MIN_SUPPORT,
        "configs": {},
    }
    for name in args.configs:
        settings = dict(CONFIGS[name])
        shuffled = settings.pop("shuffled", False)
        mode = settings["mode"]
        if mode not in hits:
            hits[mode] = [search(q["question"], mode) for q in questions]
        shift = len(questions) // 2 if shuffled else 0
        rows = []
        for i, question in enumerate(questions):
            given = hits[mode][(i + shift) % len(questions)]
            result = assistant.ask(question["question"], hits=given, **settings)
            rows.append(record(question, result, llm.last_ms))
            print(f"\r{name} {i + 1}/{len(questions)}", end="", file=sys.stderr, flush=True)
        out["configs"][name] = {"summary": summarise(rows), "rows": rows}
        print(f"\n{name}: {json.dumps(out['configs'][name]['summary'])}", flush=True)

    RESULTS.mkdir(exist_ok=True)
    slug = re.sub(r"\W+", "-", config.LLM_MODEL)
    path = RESULTS / f"{args.set}-{slug}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

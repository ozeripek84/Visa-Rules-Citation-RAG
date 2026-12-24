"""Write the README tables from evals/results. `--check` fails if the README is out of date."""

import json
import re
import sys
from math import sqrt

from common import RESULTS

from visa_rag import config

README = config.ROOT / "README.md"
RUN = RESULTS / "golden-visa-rules-occ.json"
JUDGE = RESULTS / "judge-visa-rules-occ.json"
NAMES = {
    "dense": "Semantic search only, no citations (baseline)",
    "hybrid": "+ lexical search, fused",
    "rerank": "+ re-ranking",
    "full": "+ citation and refusal rules (the service)",
}


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def wilson(hits: int, n: int, z: float = 1.96) -> str:
    p = hits / n
    centre, spread = p + z * z / (2 * n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    low, high = (centre - spread) / (1 + z * z / n), (centre + spread) / (1 + z * z / n)
    return f"{100 * low:.0f}-{100 * high:.0f}%"


def ablation(run: dict) -> str:
    lines = [
        "| Pipeline | Recall@5 | Correct answers | Wrong answers | Invented answers | Cited paragraph is right |",
        "|---|---|---|---|---|---|",
    ]
    for name, label in NAMES.items():
        s = run["configs"][name]["summary"]
        lines.append(
            f"| {label} | {percent(s['recall_at_5'])} | {s['correct']}/{s['answerable']} "
            f"({percent(s['answer_accuracy'])}) | {s['wrong_answers']}/{s['answerable']} "
            f"| {s['fabricated']}/{s['unanswerable']} | {percent(s['citation_accuracy'])} |"
        )
    return "\n".join(lines)


def controls(run: dict) -> str:
    lines = [
        "| Control | Correct answers | Wrong answers | Invented answers |",
        "|---|---|---|---|",
    ]
    for name, label in {
        "rerank": "Re-ranked paragraphs, no rules",
        "rerank_shuffled": "Same, paragraphs swapped between questions",
        "full": "Full service",
        "full_shuffled": "Same, paragraphs swapped between questions",
    }.items():
        s = run["configs"][name]["summary"]
        lines.append(
            f"| {label} | {s['correct']}/{s['answerable']} | {s['wrong_answers']}/{s['answerable']} "
            f"| {s['fabricated']}/{s['unanswerable']} |"
        )
    return "\n".join(lines)


def facts(run: dict) -> str:
    s = run["configs"]["full"]["summary"]
    lines = [
        f"- Correct answers: {s['correct']} of {s['answerable']}, 95% interval "
        f"{wilson(s['correct'], s['answerable'])}. Correct refusals: "
        f"{s['unanswerable'] - s['fabricated']} of {s['unanswerable']}, 95% interval "
        f"{wilson(s['unanswerable'] - s['fabricated'], s['unanswerable'])}.",
        f"- Answerable questions it refused: {s['false_refusals']} of {s['answerable']}.",
        f"- Numbers in answers that appear character for character in the retrieved paragraphs: "
        f"{s['numbers_verbatim']} of {s['numbers']}.",
        f"- Quotes that are exact substrings of the source: {percent(s['quotes_verbatim'])}.",
        f"- Median per question: {s['median_tokens_in']:.0f} tokens in, {s['median_tokens_out']:.0f} out, "
        f"{s['median_llm_ms'] / 1000:.1f} s of model time, $0 (local model).",
    ]
    if JUDGE.exists():
        j = json.loads(JUDGE.read_text(encoding="utf-8"))
        lines.append(
            f"- Graders against {j['n']} hand labels: key-fact matching agrees on "
            f"{percent(j['key_facts']['agreement'])} (kappa {j['key_facts']['kappa']}), the LLM judge on "
            f"{percent(j['llm_judge']['agreement'])} (kappa {j['llm_judge']['kappa']})."
        )
    return "\n".join(lines)


def main() -> None:
    run = json.loads(RUN.read_text(encoding="utf-8"))
    old = new = README.read_text(encoding="utf-8")
    for name, text in {"ablation": ablation(run), "controls": controls(run), "facts": facts(run)}.items():
        block = f"<!-- {name} -->\n{text}\n<!-- /{name} -->"
        new, count = re.subn(rf"<!-- {name} -->.*?<!-- /{name} -->", lambda _, b=block: b, new, flags=re.S)
        assert count == 1, f"README needs one <!-- {name} --> block"
    if "--check" in sys.argv:
        sys.exit("README tables are out of date: run evals/report.py" if new != old else 0)
    README.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main()

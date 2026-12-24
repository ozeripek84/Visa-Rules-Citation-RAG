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
        "| Pipeline | Recall@5 | Correct answers | Wrong answers | Invented answers | Citation correct |",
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


def findings(run: dict) -> str:
    base, full = (run["configs"][name]["summary"] for name in ("dense", "full"))
    failed = [r for r in run["configs"]["full"]["rows"] if r["answerable"] and not r["correct"]]
    refused = full["unanswerable"] - full["fabricated"]
    return "\n".join(
        [
            f"- **The full service beats the baseline, but not by a proven margin.** {full['correct']} against "
            f"{base['correct']} correct answers of {full['answerable']}. The 95% intervals "
            f"({wilson(full['correct'], full['answerable'])} and {wilson(base['correct'], base['answerable'])}) "
            "overlap.",
            f"- **The language model is the bottleneck, not the search.** Of the {len(failed)} questions the "
            f"service failed, {sum(r['recall'] for r in failed)} had the right paragraph among the five. It gave "
            f"a wrong answer to {full['wrong_answers']} and refused {full['false_refusals']}.",
            f"- **It refused {refused} of {full['unanswerable']} questions that the pages do not answer** "
            f"(95% interval {wilson(refused, full['unanswerable'])}) and invented an answer to "
            f"{full['fabricated']}.",
            f"- **Numbers:** {full['numbers_verbatim']} of the {full['numbers']} numbers in its answers appear "
            "character for character in the retrieved paragraphs. All of them match by value, because the "
            f"service drops the rest. Quotes that are exact copies of the source: "
            f"{percent(full['quotes_verbatim'])}.",
            f"- **Speed and cost:** median {full['median_llm_ms'] / 1000:.1f} s of model time, "
            f"{full['median_tokens_in']:.0f} tokens in and {full['median_tokens_out']:.0f} out, $0. Measured on an "
            "8 GB M1 laptop that was busy with other work.",
        ]
    )


def graders() -> str:
    j = json.loads(JUDGE.read_text(encoding="utf-8"))
    return (
        f"Against {j['n']} hand-labelled answers, key-fact matching agreed on "
        f"{percent(j['key_facts']['agreement'])} (after the number fix described below, which one disagreement "
        f"led to) and the local model as a judge on "
        f"{percent(j['llm_judge']['agreement'])} (kappa {j['llm_judge']['kappa']:.2f}). The judge caught "
        f"{j['known_wrong_caught_by_llm_judge']} of {j['known_wrong']} further answers known to be wrong, but it "
        "rejected correct ones too. That is why the tables use key-fact matching."
    )


def model(run: dict) -> str:
    return f"""The repository holds no key. The default is a free local model through Ollama. To use another one, copy
`.env.example` to `.env` and fill in one of these.

Any service or local server with an OpenAI-compatible API (it must support JSON-schema output):

```bash
LLM_PROVIDER=openai
LLM_MODEL=<model id>
OPENAI_BASE_URL=<address ending in /v1>
OPENAI_API_KEY=<your key, or any word if the server needs none>
```

Anthropic:

```bash
LLM_PROVIDER=anthropic
LLM_MODEL=<model id>
ANTHROPIC_API_KEY=<your key>
```

Another model in Ollama: `LLM_MODEL=<name>` alone.

The results above were measured with `{run["model"]}`, the local default, on {run["date"]}, and say nothing about
other models. One command measures yours:

```bash
uv run evals/run.py
```

It sends the {len(run["configs"]["full"]["rows"])} questions through {len(run["configs"])} pipelines, prints the scores and writes
`evals/results/golden-<model>.json`. The tests run each of these paths against a fake server. No hosted model has
been called for real."""


def main() -> None:
    run = json.loads(RUN.read_text(encoding="utf-8"))
    old = new = README.read_text(encoding="utf-8")
    blocks = {
        "ablation": ablation(run),
        "findings": findings(run),
        "controls": controls(run),
        "graders": graders(),
        "model": model(run),
    }
    for name, text in blocks.items():
        block = f"<!-- {name} -->\n{text}\n<!-- /{name} -->"
        new, count = re.subn(rf"<!-- {name} -->.*?<!-- /{name} -->", lambda _, b=block: b, new, flags=re.S)
        assert count == 1, f"README needs one <!-- {name} --> block"
    if "--check" in sys.argv:
        sys.exit("README tables are out of date: run evals/report.py" if new != old else 0)
    README.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main()

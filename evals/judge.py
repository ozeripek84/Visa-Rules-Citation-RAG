"""Grade answers with the configured LLM and compare both graders with hand labels.

uv run python evals/judge.py evals/results/golden-<model>.json

hand_labels.json holds two groups. `blind`: a seeded random sample (20 answers of the full service, 12 of the
other pipelines), labelled by reading the answer next to the source paragraph, without seeing any score.
`known_wrong`: 8 wrong answers added later, because the sample holds few, to test the LLM judge on them.
"""

import json
import sys
from pathlib import Path

from common import EVALS, load_set

from visa_rag import config
from visa_rag.llm import connect


def kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    chance = (sum(a) * sum(b) + (n - sum(a)) * (n - sum(b))) / n**2
    return None if chance == 1 else round((observed - chance) / (1 - chance), 3)


def main() -> None:
    path = Path(sys.argv[1])
    run = json.loads(path.read_text(encoding="utf-8"))
    questions = {q["id"]: q for q in load_set(run["set"])}
    hand = json.loads((EVALS / "hand_labels.json").read_text(encoding="utf-8"))
    judge = connect()

    def grade(key: str, label: bool) -> dict:
        name, qid = key.split("/")
        answer = next(r for r in run["configs"][name]["rows"] if r["id"] == qid)
        verdict = judge.judge(questions[qid]["question"], questions[qid]["reference"], answer["answer"])
        print(key, label, answer["correct"], verdict, flush=True)
        return {"key": key, "hand": label, "key_facts": answer["correct"], "llm_judge": verdict}

    blind = [grade(key, label) for key, label in hand["blind"].items()]
    wrong = [grade(key, False) for key in hand["known_wrong"]]

    labels = [r["hand"] for r in blind]
    out = {"judge_model": config.LLM_MODEL, "n": len(blind), "hand_correct": sum(labels)}
    for grader in ("key_facts", "llm_judge"):
        verdicts = [r[grader] for r in blind]
        out[grader] = {
            "agreement": round(sum(a == b for a, b in zip(labels, verdicts, strict=True)) / len(blind), 4),
            "kappa": kappa(labels, verdicts),
        }
    out["known_wrong"] = len(wrong)
    out["known_wrong_caught_by_llm_judge"] = sum(not r["llm_judge"] for r in wrong)
    out["rows"] = blind + wrong
    target = path.with_name(path.stem.replace("golden", "judge") + ".json")
    target.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()

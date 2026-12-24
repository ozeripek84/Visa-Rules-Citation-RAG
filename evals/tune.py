"""Choose the two refusal thresholds on the development set (run `run.py --set dev` first)."""

from common import CachedLLM, is_correct, load_set

from visa_rag import config
from visa_rag.answer import Assistant
from visa_rag.corpus import load
from visa_rag.llm import connect
from visa_rag.search import Search

questions = load_set("dev")
search = Search(load(config.CORPUS))
hits = [search(q["question"]) for q in questions]
assistant = Assistant(search, CachedLLM(connect()))

print(
    "top re-rank score, answerable:  ",
    sorted(round(h[0][1], 1) for q, h in zip(questions, hits, strict=True) if q["answerable"]),
)
print(
    "top re-rank score, unanswerable:",
    sorted(round(h[0][1], 1) for q, h in zip(questions, hits, strict=True) if not q["answerable"]),
)
print("min_score min_support | correct answers, wrong answers, fabricated, model calls saved")
for score in (-99.0, -6.0, -4.0, -2.0, 0.0, 2.0):
    for support in (0.0, 0.4, 0.6, 0.8, 1.0):
        config.MIN_RERANK_SCORE, config.MIN_SUPPORT = score, support
        correct = wrong = fabricated = saved = 0
        for question, given in zip(questions, hits, strict=True):
            result = assistant.ask(question["question"], hits=given)
            saved += result.reason == "low_relevance"
            if question["answerable"]:
                good = result.answered and is_correct(question, result.answer)
                correct += good
                wrong += result.answered and not good
            else:
                fabricated += result.answered
        print(f"{score:9} {support:11} | {correct:2} {wrong:2} {fabricated:2} {saved:2}")

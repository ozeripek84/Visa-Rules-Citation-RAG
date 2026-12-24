"""The pipeline: search, draft, then keep only what a source paragraph supports.

The model never writes a quotation. It drafts a claim; the code finds the source lines that support it, cuts
them out of the document verbatim, and drops the claim if its numbers or wording are not there.
"""

import re
import time
from dataclasses import asdict, dataclass, field

from . import config, numbers
from .corpus import Chunk
from .llm import cost
from .search import Mode, Search, tokenize

STOPWORDS = set(
    tokenize(
        "a an the of to in on at for from by with and or if is are be was were been has have had do does did "
        "can could may might must will would shall should not no yes it its this that these those you your "
        "they their them he she his her we our i my me as than then so any all also only within up out into "
        "there here which who whom what when where how per each other another such"
    )
)
SPECIAL_TOKENS = re.compile(r"<\|.*?\|>")


@dataclass
class Claim:
    text: str
    quotes: list[str]
    support: float
    chunk: Chunk


@dataclass
class Result:
    answered: bool
    answer: str
    reason: str = ""  # why nothing was answered: low_relevance | model_abstained | unsupported
    claims: list[Claim] = field(default_factory=list)
    hits: list[tuple[Chunk, float]] = field(default_factory=list)
    draft: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: dict[str, int] = field(default_factory=dict)

    def public(self) -> dict:
        """What the API returns."""
        return {
            "answered": self.answered,
            "answer": self.answer,
            "reason": self.reason,
            "claims": [
                {
                    "text": c.text,
                    "quotes": c.quotes,
                    "source": {k: v for k, v in asdict(c.chunk).items() if k not in ("id", "doc_id")},
                }
                for c in self.claims
            ],
            "disclaimer": config.DISCLAIMER,
            "usage": {
                "latency_ms": self.latency_ms,
                "tokens_in": self.tokens_in,
                "tokens_out": self.tokens_out,
                "cost_usd": cost(self.tokens_in, self.tokens_out),
                "model": config.LLM_MODEL,
            },
        }


def content(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and not t.isdigit()}


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z‘“(])|\n+", text) if s.strip()]


def pick_quotes(claim: set[str], question: set[str], amounts: set[str], chunk: Chunk) -> list[str]:
    """Up to three verbatim lines of the chunk that cover the claim, in document order.

    The question only helps to find the first line; a further line must add something the claim says. On a tie
    the line that states fewer other amounts wins, so a table row about another case is not quoted.
    """
    lines = sentences(chunk.text)
    picked: list[int] = []
    words_left, amounts_left = claim | question, set(amounts)
    while len(picked) < 3:
        gains = [
            (
                3 * len(numbers.values(line) & amounts_left) + len(content(line) & words_left),
                -len(numbers.values(line) - amounts),
                -i,
            )
            for i, line in enumerate(lines)
        ]
        gain, _, position = max(gains)
        if gain < (2 if picked else 1):
            break
        picked.append(-position)
        words_left = (words_left & claim) - content(lines[-position])
        amounts_left -= numbers.values(lines[-position])
    return [lines[i] for i in sorted(picked)]


def ground(text: str, question: str, chunks: list[Chunk], cited: list[int]) -> Claim | None:
    """Attach a claim to the one paragraph that supports it best, or return None."""
    given = content(question)
    wanted, amounts = content(text) - given, numbers.values(text) - numbers.values(question)
    best, best_rank = None, 0.0
    for i, chunk in enumerate(chunks, 1):
        if amounts - numbers.values(chunk.indexed):
            continue  # a number the paragraph does not contain
        support = len(wanted & content(chunk.indexed)) / len(wanted) if wanted else 1.0
        # A bare "Yes" gives nothing to match, so fall back on the question to locate the passage.
        overlap = len((wanted | given) & content(chunk.indexed)) / max(1, len(wanted | given))
        rank = support + 0.5 * overlap + (0.25 if i in cited else 0) - 0.01 * i
        if support >= config.MIN_SUPPORT and rank > best_rank:
            quotes = pick_quotes(wanted, given, numbers.values(text), chunk)
            if quotes:
                best, best_rank = Claim(text, quotes, round(support, 2), chunk), rank
    return best


class Assistant:
    def __init__(self, search: Search, llm) -> None:
        self.search = search
        self.llm = llm

    def ask(self, question: str, mode: Mode = "rerank", grounded: bool = True, hits=None) -> Result:
        """`mode`, `grounded` and `hits` exist for the ablation; the service uses the defaults."""
        question = SPECIAL_TOKENS.sub("", question).strip()  # a user must not be able to forge a source
        started = time.perf_counter()
        hits = self.search(question, mode) if hits is None else hits
        searched = time.perf_counter()
        result = Result(False, config.NOT_FOUND, hits=hits)
        result.latency_ms = {"search": round((searched - started) * 1000), "llm": 0}

        if grounded and hits[0][1] < config.MIN_RERANK_SCORE:
            result.reason = "low_relevance"
            return result

        chunks = [c for c, _ in hits]
        draft = self.llm.answer(question, [c.indexed for c in chunks])
        result.latency_ms["llm"] = round((time.perf_counter() - searched) * 1000)
        result.draft, result.tokens_in, result.tokens_out = draft.answer, draft.tokens_in, draft.tokens_out
        if not draft.answerable:
            result.reason = "model_abstained"
            return result
        if not grounded:
            result.answered, result.answer = True, draft.answer
            return result

        claims = [ground(s, question, chunks, draft.sources) for s in sentences(draft.answer)]
        result.claims = [c for c in claims if c]
        if not result.claims:
            result.reason = "unsupported"
            return result
        result.answered, result.answer = True, " ".join(c.text for c in result.claims)
        return result

"""One thin interface over three providers. The model only drafts; answer.py quotes and checks."""

import json
import re
from dataclasses import dataclass, field

from . import config

SYSTEM = """You answer questions about work-visa rules using only the numbered sources you are given.
- Use nothing you know from elsewhere. If the sources do not state the answer, set answerable to false.
- A related fact is not an answer: another country, year, permit or fee does not count.
- Copy amounts, dates and limits exactly as the source writes them. Do not calculate.
- Include any exception or condition the source attaches to the rule.
- Answer in one to three plain sentences and list the numbers of the sources you used."""

JUDGE_SYSTEM = """You grade an answer about visa rules against a reference answer.
Set correct to true only if the candidate states the key facts of the reference and contradicts none of them.
Extra detail is fine. A missing or different amount, date, limit or condition is not."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "sources": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["answerable", "answer", "sources"],
    "additionalProperties": False,
}
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"correct": {"type": "boolean"}},
    "required": ["correct"],
    "additionalProperties": False,
}


class LLMError(RuntimeError):
    """The provider returned nothing usable."""


@dataclass
class Draft:
    answerable: bool
    answer: str
    sources: list[int] = field(default_factory=list)  # 1-based positions in the source list
    tokens_in: int = 0
    tokens_out: int = 0


def cost(tokens_in: int, tokens_out: int) -> float | None:
    price = config.PRICES.get(config.LLM_MODEL)
    return price and round((tokens_in * price[0] + tokens_out * price[1]) / 1e6, 6)


def numbered(question: str, sources: list[str]) -> str:
    listing = "\n\n".join(f"[{i}] {s}" for i, s in enumerate(sources, 1))
    return f"Sources:\n\n{listing}\n\nQuestion: {question}"


class JsonLLM:
    """Shared behaviour of the general-purpose providers; subclasses implement `complete`."""

    def complete(self, system: str, user: str, schema: dict) -> tuple[dict, int, int]:
        raise NotImplementedError

    def answer(self, question: str, sources: list[str]) -> Draft:
        data, tokens_in, tokens_out = self.complete(SYSTEM, numbered(question, sources), ANSWER_SCHEMA)
        return Draft(data["answerable"], data["answer"].strip(), data["sources"], tokens_in, tokens_out)

    def judge(self, question: str, reference: str, candidate: str) -> bool:
        user = f"Question: {question}\n\nReference answer: {reference}\n\nCandidate answer: {candidate}"
        return self.complete(JUDGE_SYSTEM, user, JUDGE_SCHEMA)[0]["correct"]


class Claude(JsonLLM):
    def __init__(self) -> None:
        import anthropic

        self.client = anthropic.Anthropic()

    def complete(self, system: str, user: str, schema: dict) -> tuple[dict, int, int]:
        response = self.client.beta.messages.create(
            model=config.LLM_MODEL,
            max_tokens=4000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason != "end_turn":
            raise LLMError(f"no usable output: {response.stop_reason}")
        text = [b.text for b in response.content if b.type == "text"][-1]
        return json.loads(text), response.usage.input_tokens, response.usage.output_tokens


class OpenAICompatible(JsonLLM):
    """Any service or local server with this API and JSON-schema output, or a general model in Ollama."""

    def __init__(self) -> None:
        import openai

        key = "ollama" if config.LLM_PROVIDER == "ollama" else None  # None: the client reads OPENAI_API_KEY
        self.client = openai.OpenAI(base_url=config.LLM_BASE_URL, api_key=key)

    def complete(self, system: str, user: str, schema: dict) -> tuple[dict, int, int]:
        response = self.client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": schema, "strict": True},
            },
        )
        choice = response.choices[0]
        if choice.finish_reason != "stop" or not choice.message.content:
            raise LLMError(f"no usable output: {choice.finish_reason}")
        usage = response.usage
        return json.loads(choice.message.content), usage.prompt_tokens, usage.completion_tokens


class LocalOcc:
    """OCC-RAG-0.6B through Ollama: its own prompt format, and always an answerability status.

    Older Ollama versions (0.9) send the marks between the sections, newer ones (0.40) leave them out. Then
    the answer is what follows the line that says ANSWERABLE, and the list of used sources stays empty.
    """

    ANSWER = re.compile(r"<\|answer_start\|>|^ANSWERABLE\s*\n", re.M)

    def __init__(self) -> None:
        import openai

        self.client = openai.OpenAI(base_url=config.LLM_BASE_URL, api_key="ollama", timeout=180)

    def answer(self, question: str, sources: list[str]) -> Draft:
        prompt = f"<|query_start|>{question}<|query_end|>\n" + "".join(
            f"<|source_start|><|source_id|>{i} {s}<|source_end|>\n" for i, s in enumerate(sources, 1)
        )
        response = self.client.chat.completions.create(
            model=config.LLM_MODEL, messages=[{"role": "user", "content": prompt}], temperature=0
        )
        text, usage = response.choices[0].message.content or "", response.usage
        answer = "".join(self.ANSWER.split(text, maxsplit=1)[1:]).strip()
        reasoning = text.partition("<|reasoning_start|>")[2].partition("<|reasoning_end|>")[0]
        return Draft(
            # No answer section means the model ran out of tokens while looping: treat it as no answer.
            answerable=bool(answer)
            and "UNANSWERABLE" not in text
            and "not enough information" not in answer.lower(),
            answer=answer,
            sources=sorted({int(n) for n in re.findall(r"<\|source_id\|>\s*(\d+)", reasoning)}),
            tokens_in=usage.prompt_tokens,
            tokens_out=usage.completion_tokens,
        )

    def judge(self, question: str, reference: str, candidate: str) -> bool:
        """Off-label use: the model is trained for grounded QA, so the grading task is phrased as one."""
        draft = self.answer(
            "Does the candidate answer state the same facts as the reference answer? Answer Yes or No.",
            [f"Question: {question}", f"Reference answer: {reference}", f"Candidate answer: {candidate}"],
        )
        return draft.answer.lower().startswith("yes")


def connect() -> JsonLLM | LocalOcc:
    providers = {"ollama": OpenAICompatible, "openai": OpenAICompatible, "anthropic": Claude}
    if config.LLM_PROVIDER not in providers:
        raise LLMError(f"LLM_PROVIDER is {config.LLM_PROVIDER!r}, expected one of {', '.join(providers)}")
    if not config.LLM_MODEL:
        raise LLMError("set LLM_MODEL to the model id of your provider")
    if config.LLM_PROVIDER == "ollama" and "occ" in config.LLM_MODEL.lower():
        return LocalOcc()  # the default model has its own prompt format
    return providers[config.LLM_PROVIDER]()

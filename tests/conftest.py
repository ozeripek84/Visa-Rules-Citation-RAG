import pytest

from visa_rag.corpus import Chunk
from visa_rag.llm import Draft


def chunk(text: str, heading: str = "Fees", n: int = 0) -> Chunk:
    return Chunk(
        f"doc#{n}",
        "doc",
        "Test guide",
        heading,
        text,
        "https://example.org/a",
        "OGL",
        "2026-12-24",
        "2026-11-30",
    )


class FakeLLM:
    def __init__(self, draft: Draft):
        self.draft = draft
        self.calls: list[tuple[str, list[str]]] = []

    def answer(self, question: str, sources: list[str]) -> Draft:
        self.calls.append((question, sources))
        return self.draft


@pytest.fixture
def make_chunk():
    return chunk


@pytest.fixture
def fake_llm():
    return FakeLLM

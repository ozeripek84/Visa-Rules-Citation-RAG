"""Gold labels must stay true to the corpus. After `visa-rag fetch`, a failure names a stale label."""

import json
import re

import pytest

from visa_rag import config
from visa_rag.corpus import load

CHUNKS = load(config.CORPUS)
ROWS = {
    name: [json.loads(line) for line in (config.ROOT / "evals" / f"{name}.jsonl").open(encoding="utf-8")]
    for name in ("golden", "dev")
}
LABELS = [(r["id"], e["doc"], e["text"]) for rows in ROWS.values() for r in rows for e in r["evidence"]]


@pytest.mark.parametrize(
    ("qid", "doc", "text"), LABELS, ids=[f"{q}-{i}" for i, (q, _, _) in enumerate(LABELS)]
)
def test_evidence_is_verbatim_in_one_chunk(qid, doc, text):
    assert any(text in re.sub(r"\s+", " ", c.text) for c in CHUNKS if c.doc_id == doc)


def test_set_sizes_and_separation():
    golden, dev = ROWS["golden"], ROWS["dev"]
    assert len(golden) >= 60
    assert sum(not r["answerable"] for r in golden) >= 15
    assert not {r["question"] for r in golden} & {r["question"] for r in dev}

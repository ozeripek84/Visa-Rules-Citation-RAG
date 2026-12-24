import json

import pytest
from fastapi.testclient import TestClient

from visa_rag import app as service
from visa_rag import config
from visa_rag.answer import Assistant
from visa_rag.llm import Draft


@pytest.fixture
def client(make_chunk, fake_llm, monkeypatch, tmp_path):
    chunks = [make_chunk("The standard fee is £819 per person.")]
    monkeypatch.setattr(config, "LOG_FILE", tmp_path / "requests.jsonl")
    monkeypatch.setattr(service, "load", lambda folder: chunks)
    monkeypatch.setattr(service, "Search", lambda c: lambda question, mode: [(c[0], 5.0)])
    monkeypatch.setattr(service, "connect", lambda: fake_llm(Draft(True, "£819", [1], 700, 50)))
    with TestClient(service.app) as client:
        yield client


def test_answer_has_source_disclaimer_and_usage(client):
    body = client.post("/ask", json={"question": "What is the standard fee?"}).json()
    assert body["answered"] and body["claims"][0]["source"]["url"]
    assert body["disclaimer"] == config.DISCLAIMER
    assert body["usage"]["tokens_in"] == 700


def test_log_records_usage_but_not_the_question(client):
    client.post("/ask", json={"question": "My passport is X123, what is the standard fee?"})
    line = config.LOG_FILE.read_text()
    assert "X123" not in line
    assert {"latency_ms", "tokens_in", "tokens_out", "cost_usd"} <= json.loads(line).keys()


def test_bad_input_and_dead_provider(client, monkeypatch):
    assert client.post("/ask", json={"question": "x" * 501}).status_code == 422

    def fail(self, question):
        raise ConnectionError("no model")

    monkeypatch.setattr(Assistant, "ask", fail)
    assert client.post("/ask", json={"question": "What is the fee?"}).status_code == 503


def test_page_and_health(client):
    assert "Visa rules" in client.get("/").text
    assert client.get("/health").json()["documents"] == 1

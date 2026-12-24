import importlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import anthropic
import httpx
import httpx2
import openai
import pytest

from visa_rag import config, llm

PAYLOAD = {"answerable": True, "answer": "£819", "sources": [1]}
OCC = (
    "analysis<|query_analysis_end|>\n<|reasoning_start|>\n<|source_id|>2 states it.<|reasoning_end|>\n"
    "<|status_start|>\n{status}<|status_end|>\n<|answer_start|>\n{answer}"
)


def chat_response(content: str) -> dict:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def stub_openai(content: str, seen: list) -> openai.OpenAI:
    def handle(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=chat_response(content))

    return openai.OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handle)))


def test_local_model_output_is_parsed():
    model, seen = llm.LocalOcc(), []
    model.client = stub_openai(OCC.format(status="ANSWERABLE", answer="£819"), seen)
    draft = model.answer("Fee?", ["a", "b"])
    assert (draft.answerable, draft.answer, draft.sources) == (True, "£819", [2])
    assert "<|source_start|><|source_id|>2 b<|source_end|>" in seen[0]["messages"][0]["content"]


# Written by the same model in Ollama 0.40.25, shortened. This version leaves out the marks between sections.
WITHOUT_MARKS = (
    "The user is asking for the specific amount of the 'healthcare surcharge' per year.\n\n"
    '- 1: Explicitly states: "pay the healthcare surcharge - this is usually £1,035 per year".\n\n'
    "No other source contradicts this figure. Therefore, the answer is derived directly from 1.\n\n"
    "{status}\n\n{answer}"
)


def test_an_answer_without_marks_is_found():
    model = llm.LocalOcc()
    model.client = stub_openai(WITHOUT_MARKS.format(status="ANSWERABLE", answer="£1,035"), [])
    draft = model.answer("Fee?", ["a", "b"])
    assert (draft.answerable, draft.answer) == (True, "£1,035")


@pytest.mark.parametrize(
    "text",
    [
        OCC.format(status="UNANSWERABLE", answer="Not enough information"),
        "<|source_id|>1 loops forever",
        WITHOUT_MARKS.format(status="UNANSWERABLE", answer="Not enough information"),
        WITHOUT_MARKS.partition("{status}")[0],
    ],
)
def test_abstention_and_runaway_output_are_not_answers(text):
    model = llm.LocalOcc()
    model.client = stub_openai(text, [])
    assert not model.answer("Fee?", ["a"]).answerable


def test_openai_compatible_request(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(config, "LLM_MODEL", "some-model")
    model, seen = llm.OpenAICompatible(), []
    model.client = stub_openai(json.dumps(PAYLOAD), seen)
    assert model.answer("Fee?", ["a"]).answer == "£819"
    assert seen[0]["response_format"]["type"] == "json_schema"


def claude_response(stop_reason: str) -> dict:
    return {
        "id": "msg",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-6",
        "content": [{"type": "text", "text": json.dumps(PAYLOAD)}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


def claude(monkeypatch, stop_reason: str, seen: list) -> llm.Claude:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(config, "LLM_MODEL", "claude-opus-5-6")

    def handle(request):
        seen.append(json.loads(request.content))
        return httpx2.Response(200, json=claude_response(stop_reason))

    model = llm.Claude()
    model.client = anthropic.Anthropic(
        api_key="test", http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handle))
    )
    return model


def test_claude_request_and_cost(monkeypatch):
    seen = []
    draft = claude(monkeypatch, "end_turn", seen).answer("Fee?", ["a"])
    assert draft.answer == "£819"
    assert seen[0]["output_config"]["format"]["type"] == "json_schema"
    assert llm.cost(1_000_000, 1_000_000) == 24.0


def test_claude_refusal_is_an_error_not_an_answer(monkeypatch):
    with pytest.raises(llm.LLMError):
        claude(monkeypatch, "refusal", []).answer("Fee?", ["a"])


@pytest.fixture
def server():
    """A fake provider on this machine that speaks both APIs and remembers what it was sent."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            path = self.path.partition("?")[0]
            key = self.headers["x-api-key"] or self.headers["Authorization"].removeprefix("Bearer ")
            fake.seen.append((path, key, body["model"]))
            occ = "occ" in body["model"]
            draft = OCC.format(status="ANSWERABLE", answer="£819") if occ else json.dumps(PAYLOAD)
            reply = claude_response("end_turn") if path == "/v1/messages" else chat_response(draft)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *_):
            pass

    fake = HTTPServer(("127.0.0.1", 0), Handler)
    fake.seen, fake.url = [], f"http://127.0.0.1:{fake.server_port}"
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    yield fake
    fake.shutdown()
    fake.server_close()


@pytest.fixture
def settings(monkeypatch):
    """Load the settings again as if only these variables were set (empty ones also hide the .env file)."""
    names = ["LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL", "OLLAMA_BASE_URL", "OPENAI_BASE_URL"]

    def load(**env):
        for name in [*names, "OPENAI_API_KEY", "ANTHROPIC_API_KEY"]:
            monkeypatch.setenv(name, env.get(name, ""))
        monkeypatch.setenv("ANTHROPIC_BASE_URL", env.get("ANTHROPIC_BASE_URL", "http://127.0.0.1:9"))
        importlib.reload(config)

    yield load
    monkeypatch.undo()
    importlib.reload(config)


CHAT, MESSAGES = "/v1/chat/completions", "/v1/messages"


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"OLLAMA_BASE_URL": "{url}/v1"}, (CHAT, "ollama", "visa-rules-occ")),
        (
            {"LLM_PROVIDER": "ollama", "LLM_MODEL": "other", "OLLAMA_BASE_URL": "{url}/v1"},
            (CHAT, "ollama", "other"),
        ),
        (
            {
                "LLM_PROVIDER": "openai",
                "LLM_MODEL": "other",
                "OPENAI_BASE_URL": "{url}/v1",
                "OPENAI_API_KEY": "k",
                "OLLAMA_BASE_URL": "http://127.0.0.1:9/v1",  # as in the Docker image: must not be used
            },
            (CHAT, "k", "other"),
        ),
        (
            {"LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "k", "ANTHROPIC_BASE_URL": "{url}"},
            (MESSAGES, "k", "claude-opus-5-6"),
        ),
        # The names this repository used first.
        ({"LLM_PROVIDER": "local", "LLM_BASE_URL": "{url}/v1"}, (CHAT, "ollama", "visa-rules-occ")),
        (
            {
                "LLM_PROVIDER": "openai",
                "LLM_MODEL": "other",
                "LLM_BASE_URL": "{url}/v1",
                "OPENAI_API_KEY": "k",
            },
            (CHAT, "k", "other"),
        ),
    ],
    ids=["default", "ollama-other", "openai", "anthropic", "old-local", "old-openai"],
)
def test_each_provider_is_reached_through_its_variables(server, settings, env, expected):
    settings(**{name: value.format(url=server.url) for name, value in env.items()})
    assert llm.connect().answer("Fee?", ["a", "b"]).answer == "£819"
    assert server.seen == [expected]


@pytest.mark.parametrize("env", [{"LLM_PROVIDER": "typo"}, {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "k"}])
def test_incomplete_settings_say_what_is_missing(settings, env):
    settings(**env)
    with pytest.raises(llm.LLMError, match="LLM_"):
        llm.connect()


def test_env_example_lists_the_shared_names_and_no_key():
    lines = (config.ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    values = dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))
    assert values == {
        "LLM_PROVIDER": "ollama",
        "LLM_MODEL": "",
        "OPENAI_BASE_URL": "",
        "OPENAI_API_KEY": "",
        "ANTHROPIC_API_KEY": "",
    }

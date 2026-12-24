import json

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


@pytest.mark.parametrize(
    "text",
    [OCC.format(status="UNANSWERABLE", answer="Not enough information"), "<|source_id|>1 loops forever"],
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


def claude(monkeypatch, stop_reason: str, seen: list) -> llm.Claude:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(config, "LLM_MODEL", "claude-opus-5-6")

    def handle(request):
        seen.append(json.loads(request.content))
        body = {
            "id": "msg",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": [{"type": "text", "text": json.dumps(PAYLOAD)}],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        return httpx2.Response(200, json=body)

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

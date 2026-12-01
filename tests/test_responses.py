import json
import os
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fastrag.responses import responses_prompt_text
from fastrag.server import app

_TESTS_DIR = os.path.dirname(__file__)
_BLOCK_MESSAGE = "Blocked by a guard."


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("CODE_DIR", os.path.join(_TESTS_DIR, "models", "python3_dummy_responses"))
    monkeypatch.setenv("TARGET_TYPE", "textgeneration")
    with TestClient(app) as c:
        yield c


def _sse_events(body: str) -> list[dict]:
    return [
        json.loads(line[len("data: ") :]) for line in body.splitlines() if line.startswith("data: ")
    ]


def _moderation_pipeline(blocked: bool) -> MagicMock:
    """A stand-in for the datarobot-moderations pipeline with one prompt guard."""
    prescore_df = pd.DataFrame(
        {
            "promptText": ["x"],
            "blocked_promptText": [blocked],
            "blocked_message_promptText": [_BLOCK_MESSAGE],
        }
    )
    pipeline = MagicMock()
    pipeline._pipeline.get_input_column.return_value = "promptText"
    pipeline._pipeline.get_association_id_column_name.return_value = "association_id"
    pipeline._async_run_prescore_guards = AsyncMock(return_value=(prescore_df, prescore_df, 0.0))
    return pipeline


@pytest.mark.parametrize("path", ["/responses", "/v1/responses"])
def test_responses_returns_the_hook_result(client, path):
    response = client.post(path, json={"model": "test-model", "input": "hello"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["object"] == "response"
    assert payload["output"][0]["content"][0]["text"] == "my.responses with input: hello"


def test_responses_passes_unknown_request_fields_to_the_hook(client):
    seen = {}

    async def fake_responses(params, **kwargs):
        seen.update(params)
        return {"object": "response", "output": []}

    client.app.state.model_adapter.responses = fake_responses
    body = {"model": "m", "input": "hi", "tools": [{"type": "web_search"}], "store": False}
    assert client.post("/responses", json=body).status_code == 200
    assert seen == body


def test_responses_streams_events_as_sse(client):
    body = {"model": "test-model", "input": "hello", "stream": True}
    with client.stream("POST", "/responses", json=body) as response:
        text = "".join(response.iter_text())
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: response.output_text.delta\n" in text
    assert [event["type"] for event in _sse_events(text)] == [
        "response.created",
        "response.output_text.delta",
        "response.completed",
    ]


def test_responses_streams_a_sync_iterator(client):
    async def fake_responses(params, **kwargs):
        return iter([{"type": "response.output_text.delta", "delta": "hi"}])

    client.app.state.model_adapter.responses = fake_responses
    with client.stream("POST", "/responses", json={"input": "hello", "stream": True}) as response:
        text = "".join(response.iter_text())
    assert _sse_events(text) == [{"type": "response.output_text.delta", "delta": "hi"}]


def test_responses_stream_failure_emits_an_error_event(client):
    async def fake_responses(params, **kwargs):
        async def _stream():
            yield {"type": "response.output_text.delta", "delta": "partial"}
            raise RuntimeError("boom")

        return _stream()

    client.app.state.model_adapter.responses = fake_responses
    with client.stream("POST", "/responses", json={"input": "hello", "stream": True}) as response:
        text = "".join(response.iter_text())
    assert [event["type"] for event in _sse_events(text)] == ["response.output_text.delta", "error"]
    assert "boom" not in text


def test_responses_without_the_hook_is_not_implemented(monkeypatch):
    monkeypatch.setenv("CODE_DIR", os.path.join(_TESTS_DIR, "dummy_model"))
    monkeypatch.setenv("TARGET_TYPE", "textgeneration")
    with TestClient(app) as c:
        response = c.post("/responses", json={"model": "test-model", "input": "hello"})
    assert response.status_code == 501


def test_blocked_prompt_is_answered_without_calling_the_hook(client):
    adapter = client.app.state.model_adapter
    adapter._mod_pipeline = _moderation_pipeline(blocked=True)
    adapter.hooks.responses = AsyncMock()

    response = client.post("/responses", json={"model": "test-model", "input": "secret"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "completed"
    assert payload["output"][0]["content"][0]["text"] == _BLOCK_MESSAGE
    adapter.hooks.responses.assert_not_called()
    adapter._mod_pipeline._pipeline.report_custom_metrics.assert_called_once()


def test_blocked_prompt_is_answered_as_a_stream_when_streaming(client):
    adapter = client.app.state.model_adapter
    adapter._mod_pipeline = _moderation_pipeline(blocked=True)

    body = {"model": "test-model", "input": "secret", "stream": True}
    with client.stream("POST", "/responses", json=body) as response:
        events = _sse_events("".join(response.iter_text()))

    assert [event["type"] for event in events] == [
        "response.created",
        "response.output_item.done",
        "response.completed",
    ]
    assert events[-1]["response"]["output"][0]["content"][0]["text"] == _BLOCK_MESSAGE


def test_prompt_guards_see_the_prompt_and_let_it_through(client):
    adapter = client.app.state.model_adapter
    adapter._mod_pipeline = _moderation_pipeline(blocked=False)

    response = client.post("/responses", json={"model": "test-model", "input": "hello"})

    assert response.json()["output"][0]["content"][0]["text"] == "my.responses with input: hello"
    (data,) = adapter._mod_pipeline._async_run_prescore_guards.call_args.args
    assert list(data["promptText"]) == ["hello"]
    assert data["association_id"].notna().all()
    adapter._mod_pipeline._pipeline.report_custom_metrics.assert_called_once()


def test_moderation_failure_does_not_reach_the_hook(client):
    adapter = client.app.state.model_adapter
    adapter._mod_pipeline = _moderation_pipeline(blocked=False)
    adapter._mod_pipeline._async_run_prescore_guards.side_effect = RuntimeError("guard down")
    adapter.hooks.responses = AsyncMock()

    response = client.post("/responses", json={"model": "test-model", "input": "hello"})

    assert response.status_code == 500
    adapter.hooks.responses.assert_not_called()


def test_prompt_text_is_the_last_user_message_and_every_tool_output():
    params = {
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "first"}],
            },
            {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "file content"},
            {"type": "message", "role": "user", "content": "second"},
            {
                "type": "custom_tool_call_output",
                "call_id": "c2",
                "output": [{"type": "input_text", "text": "x"}],
            },
        ]
    }
    assert (
        responses_prompt_text(params)
        == 'second\nfile content\n[{"type": "input_text", "text": "x"}]'
    )


@pytest.mark.parametrize("params", [{}, {"input": []}, {"input": [{"type": "reasoning"}]}])
def test_prompt_text_is_none_without_user_text_or_tool_output(params):
    assert responses_prompt_text(params) is None

import asyncio
import json
import os
import shutil

import httpx
import pandas as pd
import pytest
import wrapt
from fastapi.testclient import TestClient
from openai import AsyncOpenAI
from openai import OpenAI
from openai.types.chat import ChatCompletionChunk

from fastrag.server import _is_async_streaming_response
from fastrag.server import app


@pytest.fixture
def test_model_dir():
    return os.path.join(os.path.dirname(__file__), "dummy_model")


@pytest.fixture
def client(monkeypatch, test_model_dir):
    monkeypatch.setenv("CODE_DIR", test_model_dir)
    monkeypatch.setenv("RUNTIME_PARAMS_FILE", os.path.join(test_model_dir, "model-metadata.yaml"))

    with TestClient(app) as c:
        yield c


def test_info(client):
    response = client.get("/info/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_predict_valid_csv(client):
    csv_content = b"a,promptText\n1,foo"
    files = {"X": ("test.csv", csv_content, "text/csv")}
    response = client.post("/predict/", files=files)
    assert response.status_code == 200
    json_resp = response.json()
    assert "predictions" in json_resp
    assert json_resp["predictions"][0]["predictions"] == "score: foo"


def test_predict_empty_csv(client):
    csv_content = b""
    files = {"X": ("test.csv", csv_content, "text/csv")}
    response = client.post("/predict/", files=files)
    assert response.status_code == 400
    assert "Invalid CSV file" in response.json()["detail"]


def test_chat_valid_json(client):
    response = client.post("/chat/completions", json={"model": "test-model", "messages": []})
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Hello form fastrag!"


def test_chat_forwards_request_headers_to_hook(client):
    captured_kwargs = {}

    async def fake_chat(payload, **kwargs):
        captured_kwargs.update(kwargs)
        return {
            "id": "association_id",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
        }

    client.app.state.model_adapter.chat = fake_chat

    response = client.post(
        "/chat/completions",
        json={"model": "test-model", "messages": []},
        headers={"X-DataRobot-Identity-Token": "test-token"},
    )
    assert response.status_code == 200
    assert captured_kwargs["headers"]["X-DataRobot-Identity-Token"] == "test-token"
    assert captured_kwargs["headers"]["x-datarobot-identity-token"] == "test-token"


def test_predict_forwards_request_headers_to_hook(client):
    captured_kwargs = {}

    async def fake_score(data, **kwargs):
        captured_kwargs.update(kwargs)
        return pd.DataFrame({"predictions": ["score: foo"]})

    client.app.state.model_adapter.score = fake_score

    csv_content = b"a,promptText\n1,foo"
    files = {"X": ("test.csv", csv_content, "text/csv")}
    response = client.post(
        "/predict/", files=files, headers={"X-DataRobot-Identity-Token": "test-token"}
    )
    assert response.status_code == 200
    assert captured_kwargs["headers"]["X-DataRobot-Identity-Token"] == "test-token"
    assert captured_kwargs["headers"]["x-datarobot-identity-token"] == "test-token"


def test_chat_invalid_json(client):
    response = client.post(
        "/chat/completions", content=b"{invalid_json", headers={"content-type": "application/json"}
    )
    assert response.status_code == 422


def test_chat_streaming_response(client):
    with client.stream(
        "POST",
        "/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        },
    ) as response:
        body = "".join(response.iter_text())
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert "data: [DONE]" in body
        assert "chat.completion.chunk" in body


def test_chat_async_streaming_response(client):
    async def fake_chat(payload, **kwargs):
        async def _agen():
            yield {"object": "chat.completion.chunk", "choices": [{"delta": {"content": "Echo:"}}]}
            yield {"object": "chat.completion.chunk", "choices": [{"delta": {"content": "hello"}}]}

        return _agen()

    client.app.state.model_adapter.chat = fake_chat

    with client.stream(
        "POST",
        "/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        },
    ) as response:
        body = "".join(response.iter_text())
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert "data: [DONE]" in body
        assert "chat.completion.chunk" in body


def _stream_chunk(content):
    return {"object": "chat.completion.chunk", "choices": [{"delta": {"content": content}}]}


def _read_stream(client):
    with client.stream(
        "POST",
        "/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    ) as response:
        return response, "".join(response.iter_text())


def _assert_error_event_then_done(body):
    events = [e for e in body.split("\n\n") if e]
    assert events[-1] == "data: [DONE]"
    error = json.loads(events[-2].removeprefix("data: "))["error"]
    assert error["type"] == "server_error"
    assert "boom" not in body  # real cause is logged, not leaked to the client
    return events


@pytest.mark.parametrize("is_async", [False, True])
def test_chat_stream_failure_emits_error_event_and_done(client, caplog, is_async):
    async def fake_chat(payload, **kwargs):
        if is_async:

            async def agen():
                yield _stream_chunk("Echo:")
                yield _stream_chunk("hi")
                raise RuntimeError("boom")

            return agen()

        def gen():
            yield _stream_chunk("Echo:")
            yield _stream_chunk("hi")
            raise RuntimeError("boom")

        return gen()

    client.app.state.model_adapter.chat = fake_chat

    with caplog.at_level("ERROR", logger="fastrag.server"):
        response, body = _read_stream(client)

    assert response.status_code == 200
    events = _assert_error_event_then_done(body)
    assert len(events) == 4  # two chunks, error event, [DONE]
    assert "Echo:" in events[0]
    assert any("failed mid-stream" in r.getMessage() and r.exc_info for r in caplog.records)


def test_chat_stream_failure_before_first_chunk_emits_error_event(client):
    async def fake_chat(payload, **kwargs):
        def gen():
            raise RuntimeError("boom")
            yield

        return gen()

    client.app.state.model_adapter.chat = fake_chat

    response, body = _read_stream(client)
    assert response.status_code == 200
    events = _assert_error_event_then_done(body)
    assert len(events) == 2


def test_predict_contract_violation_returns_422(monkeypatch, test_model_dir):
    monkeypatch.setenv("CODE_DIR", test_model_dir)
    monkeypatch.setenv("TARGET_TYPE", "binary")
    monkeypatch.setenv("POSITIVE_CLASS_LABEL", "Yes")
    monkeypatch.setenv("NEGATIVE_CLASS_LABEL", "No")

    with TestClient(app) as c:
        csv_content = b"a,promptText\n1,foo"
        files = {"X": ("test.csv", csv_content, "text/csv")}
        response = c.post("/predict/", files=files)

    assert response.status_code == 422
    assert response.json()["detail"]


def _sse_payloads(body: str) -> list[dict]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


def test_chat_generates_association_id_and_returns_it(client):
    captured = {}
    original_chat = client.app.state.model_adapter.chat

    async def spy_chat(payload, association_id=None, **kwargs):
        captured["association_id"] = association_id
        return await original_chat(payload, association_id=association_id, **kwargs)

    client.app.state.model_adapter.chat = spy_chat

    response = client.post("/chat/completions", json={"model": "test-model", "messages": []})
    assert response.status_code == 200
    association_id = response.json()["datarobot_association_id"]
    assert association_id == captured["association_id"]
    assert len(association_id) == 36


def test_chat_uses_caller_association_id(client):
    response = client.post(
        "/chat/completions",
        json={"model": "test-model", "messages": [], "datarobot_association_id": "caller-id"},
    )
    assert response.status_code == 200
    assert response.json()["datarobot_association_id"] == "caller-id"


def test_chat_stream_chunks_carry_association_id(client):
    with client.stream(
        "POST",
        "/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "datarobot_association_id": "caller-id",
        },
    ) as response:
        payloads = _sse_payloads("".join(response.iter_text()))
    assert payloads
    assert all(p["datarobot_association_id"] == "caller-id" for p in payloads)


def test_chat_openai_stream_chunks_carry_association_id(client):
    async def fake_chat(payload, **kwargs):
        async def gen():
            yield ChatCompletionChunk.model_validate(
                {
                    "id": "c1",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "m",
                    "choices": [{"index": 0, "delta": {"content": "hi"}}],
                }
            )

        return gen()

    client.app.state.model_adapter.chat = fake_chat
    with client.stream(
        "POST",
        "/chat/completions",
        json={"model": "m", "messages": [], "stream": True},
    ) as response:
        payloads = _sse_payloads("".join(response.iter_text()))
    assert len(payloads) == 1
    assert payloads[0]["choices"][0]["delta"] == {"content": "hi"}
    assert len(payloads[0]["datarobot_association_id"]) == 36


def test_chat_overwrites_upstream_association_id(client):
    hook_response = {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}
        ],
        "datarobot_association_id": "upstream-id",
    }

    async def fake_chat(payload, **kwargs):
        return hook_response

    client.app.state.model_adapter.chat = fake_chat
    response = client.post(
        "/chat/completions",
        json={"model": "m", "messages": [], "datarobot_association_id": "caller-id"},
    )
    assert response.status_code == 200
    assert response.json()["datarobot_association_id"] == "caller-id"
    assert hook_response["datarobot_association_id"] == "upstream-id"


def test_chat_stream_overwrites_upstream_association_id(client):
    async def fake_chat(payload, **kwargs):
        async def gen():
            yield {
                "object": "chat.completion.chunk",
                "choices": [{"delta": {"content": "hi"}}],
                "datarobot_association_id": "upstream-id",
            }

        return gen()

    client.app.state.model_adapter.chat = fake_chat
    with client.stream(
        "POST",
        "/chat/completions",
        json={
            "model": "m",
            "messages": [],
            "stream": True,
            "datarobot_association_id": "caller-id",
        },
    ) as response:
        payloads = _sse_payloads("".join(response.iter_text()))
    assert [p["datarobot_association_id"] for p in payloads] == ["caller-id"]


def test_predict_uses_target_type_from_code_dir_metadata(monkeypatch, tmp_path, test_model_dir):
    shutil.copy(os.path.join(test_model_dir, "custom.py"), tmp_path / "custom.py")
    (tmp_path / "model-metadata.yaml").write_text("targetType: textgeneration\n")
    monkeypatch.setenv("CODE_DIR", str(tmp_path))
    for name in ("RUNTIME_PARAMS_FILE", "TARGET_TYPE"):
        monkeypatch.delenv(name, raising=False)

    with TestClient(app) as c:
        files = {"X": ("test.csv", b"promptText\nfoo", "text/csv")}
        response = c.post("/predict/", files=files)

    assert response.status_code == 200
    assert response.json()["predictions"] == ["score: foo"]


def _openai_sse_stream_response():
    chunk = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}],
    }
    body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


@pytest.mark.parametrize("is_async", [False, True])
def test_chat_openai_client_stream_under_instrumentation(client, is_async):
    """An instrumented sync OpenAI stream has `__aiter__` too, but only iterates synchronously."""
    if is_async:
        openai_client = AsyncOpenAI(
            api_key="k",
            base_url="http://upstream.invalid/v1",
            http_client=httpx.AsyncClient(
                transport=httpx.MockTransport(lambda _: _openai_sse_stream_response())
            ),
        )
    else:
        openai_client = OpenAI(
            api_key="k",
            base_url="http://upstream.invalid/v1",
            http_client=httpx.Client(
                transport=httpx.MockTransport(lambda _: _openai_sse_stream_response())
            ),
        )

    async def fake_chat(payload, **kwargs):
        stream = openai_client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}], stream=True
        )
        return await stream if is_async else stream

    client.app.state.model_adapter.chat = fake_chat

    response, body = _read_stream(client)

    assert response.status_code == 200
    assert '"content": "hi"' in body
    assert "data: [DONE]" in body
    assert "error" not in body


def _sync_gen():
    yield 1


async def _async_gen():
    yield 1


class _SyncAndAsyncWrapper:
    """Like a tracing wrapper: iterable both ways, whatever it wraps."""

    def __init__(self, inner):
        self.__wrapped__ = inner

    def __iter__(self):
        return iter(self.__wrapped__)

    def __aiter__(self):
        return self.__wrapped__.__aiter__()


class _AsyncOnlyWrapper:
    def __init__(self, inner):
        self.__wrapped__ = inner

    def __aiter__(self):
        return _async_gen().__aiter__()


class _AsyncProxy(wrapt.ObjectProxy):
    """A wrapt proxy over an async stream; wrapt itself adds no class-level `__aiter__`."""

    def __aiter__(self):
        return self.__wrapped__.__aiter__()


def _consume(response, is_async):
    async def collect():
        return [item async for item in response]

    return asyncio.run(collect()) if is_async else list(response)


@pytest.mark.parametrize(
    ("make_response", "expected_async"),
    [
        (_sync_gen, False),
        (_async_gen, True),
        (lambda: wrapt.ObjectProxy(_sync_gen()), False),
        (lambda: wrapt.ObjectProxy(wrapt.ObjectProxy(_sync_gen())), False),
        (lambda: _AsyncProxy(_async_gen()), True),
        (lambda: _AsyncProxy(_AsyncProxy(_async_gen())), True),
        (lambda: _SyncAndAsyncWrapper(_sync_gen()), False),
        (lambda: _SyncAndAsyncWrapper(_async_gen()), True),
        (lambda: _SyncAndAsyncWrapper(_SyncAndAsyncWrapper(_sync_gen())), False),
        (lambda: _SyncAndAsyncWrapper(_SyncAndAsyncWrapper(_async_gen())), True),
        (lambda: _AsyncOnlyWrapper(_sync_gen()), True),
        (lambda: _SyncAndAsyncWrapper(_AsyncOnlyWrapper(_sync_gen())), True),
    ],
    ids=[
        "sync-gen",
        "async-gen",
        "wrapt-sync",
        "wrapt-nested-sync",
        "wrapt-async",
        "wrapt-nested-async",
        "both-wrapper-sync",
        "both-wrapper-async",
        "both-wrapper-nested-sync",
        "both-wrapper-nested-async",
        "async-only-wrapper",
        "both-wrapper-over-async-only-wrapper",
    ],
)
def test_is_async_streaming_response(make_response, expected_async):
    """The chosen path is the expected one, and the response really iterates that way."""
    assert _is_async_streaming_response(make_response()) is expected_async
    assert _consume(make_response(), expected_async) == [1]

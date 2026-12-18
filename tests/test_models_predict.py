import os

import pytest
from fastapi.testclient import TestClient

from fastrag.model_metadata import UnsupportedTargetTypeError
from fastrag.server import app

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

_SCORE_CASES = [
    {
        "target": "textgen",
        "env": {"TARGET_TYPE": "textgeneration"},
        "csv": b"input\nhello",
    },
    {
        "target": "vectordatabase",
        # DataRobot exports TARGET_NAME wrapped in double quotes.
        "env": {"TARGET_TYPE": "vectordatabase", "TARGET_NAME": '"relevant"'},
        "csv": b"promptText\nwhat is autopilot",
    },
]

MODEL_CASES = []
for case in _SCORE_CASES:
    for suffix, label in [("", "sync"), ("_async", "async")]:
        MODEL_CASES.append(
            {
                "id": f"{case['target']}_{label}",
                "dir": f"python3_dummy_{case['target']}{suffix}",
                "env": case["env"],
                "csv": case["csv"],
            }
        )


@pytest.fixture(params=MODEL_CASES, ids=lambda c: c["id"])
def model_client(request, monkeypatch):
    case = request.param
    model_dir = os.path.join(MODELS_DIR, case["dir"])
    monkeypatch.setenv("CODE_DIR", model_dir)
    for k, v in case["env"].items():
        monkeypatch.setenv(k, v)

    with TestClient(app) as c:
        yield c, case


def test_info_per_model(model_client):
    client, _ = model_client
    response = client.get("/info/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


def test_predict_per_model(model_client):
    client, case = model_client
    files = {"X": ("test.csv", case["csv"], "text/csv")}
    response = client.post("/predict/", files=files)
    assert response.status_code == 200
    json_resp = response.json()
    assert "predictions" in json_resp
    assert len(json_resp["predictions"]) > 0


VECTOR_DATABASE_CASES = [
    {"id": "vectordatabase_sync", "dir": "python3_dummy_vectordatabase"},
    {"id": "vectordatabase_async", "dir": "python3_dummy_vectordatabase_async"},
]


@pytest.fixture(params=VECTOR_DATABASE_CASES, ids=lambda c: c["id"])
def vector_database_client(request, monkeypatch):
    model_dir = os.path.join(MODELS_DIR, request.param["dir"])
    monkeypatch.setenv("CODE_DIR", model_dir)
    monkeypatch.setenv("TARGET_TYPE", "vectordatabase")
    monkeypatch.setenv("TARGET_NAME", '"relevant"')
    with TestClient(app) as c:
        yield c


def test_vector_database_predictions_are_lists(vector_database_client):
    """DataRobot rejects the response unless every prediction is itself a list."""
    files = {"X": ("test.csv", b"promptText\nwhat is autopilot\nwhat is drum", "text/csv")}
    response = vector_database_client.post("/predict/", files=files)

    assert response.status_code == 200
    data = response.json()
    assert data["predictions"] == [
        ["chunk about what is autopilot", "supporting chunk"],
        ["chunk about what is drum", "supporting chunk"],
    ]
    assert data["extraModelOutput"]["columns"] == ["CITATION_SOURCE_0", "CITATION_PAGE_0"]


CHAT_CASES = [
    {"id": "chat_sync", "dir": "python3_dummy_chat"},
    {"id": "chat_async", "dir": "python3_dummy_chat_async"},
]


@pytest.fixture(params=CHAT_CASES, ids=lambda c: c["id"])
def chat_client(request, monkeypatch):
    model_dir = os.path.join(MODELS_DIR, request.param["dir"])
    monkeypatch.setenv("CODE_DIR", model_dir)
    monkeypatch.setenv("TARGET_TYPE", "textgeneration")
    with TestClient(app) as c:
        yield c


def test_chat_per_model(chat_client):
    response = chat_client.post(
        "/chat/completions",
        json={"model": "test", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["choices"][0]["message"]["content"]


@pytest.mark.parametrize(
    "target_type", ["textgeneration", "VectorDatabase", "agenticworkflow", "unstructured"]
)
def test_server_starts_for_served_target_types(monkeypatch, target_type):
    monkeypatch.setenv("CODE_DIR", os.path.join(MODELS_DIR, "python3_dummy_textgen"))
    if target_type is None:
        monkeypatch.delenv("TARGET_TYPE", raising=False)
    else:
        monkeypatch.setenv("TARGET_TYPE", target_type)
    with TestClient(app) as c:
        assert c.get("/info/").status_code == 200


@pytest.mark.parametrize(
    "target_type", ["regression", "Binary", "multiclass", "anomaly", "geopoint"]
)
def test_server_refuses_unsupported_target_types(monkeypatch, target_type):
    monkeypatch.setenv("CODE_DIR", os.path.join(MODELS_DIR, "python3_dummy_textgen"))
    monkeypatch.setenv("TARGET_TYPE", target_type)
    with pytest.raises(UnsupportedTargetTypeError, match="use a DRUM-based drop-in environment"):
        with TestClient(app):
            pass

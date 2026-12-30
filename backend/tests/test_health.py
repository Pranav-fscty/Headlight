from fastapi.testclient import TestClient

from headlight.main import app
from headlight.stage import Stage


def test_health_before_anything_is_loaded(monkeypatch):
    monkeypatch.setattr("headlight.main.stage", Stage())
    body = TestClient(app).get("/api/health").json()
    assert body == {
        "device": "cpu",
        "default_model": "openai-community/gpt2",
        "models": [],
        "loading": None,
        "error": None,
    }

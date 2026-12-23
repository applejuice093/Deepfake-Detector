import pytest

import main


@pytest.mark.parametrize(
    "raw,expected",
    [(None, 10), ("", 10), ("25", 25), ("10mb", 10), ("0", 10), ("-5", 10)],
)
def test_env_int_falls_back_on_invalid_values(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("SOME_LIMIT", raising=False)
    else:
        monkeypatch.setenv("SOME_LIMIT", raw)
    assert main._env_int("SOME_LIMIT", 10) == expected


def test_cors_origins_default_and_list(monkeypatch):
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    assert main._cors_origins() == ["*"]
    monkeypatch.setenv("CORS_ORIGINS", " https://a.com, https://b.com ,")
    assert main._cors_origins() == ["https://a.com", "https://b.com"]
    monkeypatch.setenv("CORS_ORIGINS", " , ")
    assert main._cors_origins() == ["*"]


def test_pillow_bomb_limit_matches_configured_limit():
    from PIL import Image

    assert Image.MAX_IMAGE_PIXELS == main.MAX_IMAGE_PIXELS


def test_cors_only_allows_methods_the_api_uses():
    from fastapi.testclient import TestClient

    client = TestClient(main.app)
    headers = {"Origin": "https://example.com"}
    ok = client.options("/analyze", headers={**headers, "Access-Control-Request-Method": "POST"})
    assert ok.status_code == 200
    denied = client.options("/analyze", headers={**headers, "Access-Control-Request-Method": "DELETE"})
    assert denied.status_code == 400


def test_env_int_accepts_surrounding_whitespace(monkeypatch):
    monkeypatch.setenv("SOME_LIMIT", "  25 ")
    assert main._env_int("SOME_LIMIT", 10) == 25


def test_env_int_warns_when_falling_back(monkeypatch, caplog):
    monkeypatch.setenv("SOME_LIMIT", "ten")
    with caplog.at_level("WARNING", logger="deepfake_detector"):
        assert main._env_int("SOME_LIMIT", 10) == 10
    assert "SOME_LIMIT" in caplog.text and "ten" in caplog.text

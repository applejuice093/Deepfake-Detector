"""Tests for lazy model loading, using a fake `transformers` module so no
weights are downloaded."""
import sys
import threading
import time
import types

import pytest

import main


class _FakeConfig:
    id2label = {"0": "Fake", "1": "Real"}


class _FakeModel:
    config = _FakeConfig()

    def eval(self):
        return self


@pytest.fixture
def fake_transformers(monkeypatch):
    calls = {"processor": 0, "model": 0}

    class AutoImageProcessor:
        @staticmethod
        def from_pretrained(name):
            calls["processor"] += 1
            return object()

    class AutoModelForImageClassification:
        @staticmethod
        def from_pretrained(name):
            calls["model"] += 1
            time.sleep(0.05)  # widen the race window
            return _FakeModel()

    module = types.SimpleNamespace(
        AutoImageProcessor=AutoImageProcessor,
        AutoModelForImageClassification=AutoModelForImageClassification,
    )
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setattr(main, "_processor", None)
    monkeypatch.setattr(main, "_model", None)
    monkeypatch.setattr(main, "_fake_label_index", None)
    return calls


def test_fake_label_index_comes_from_config(fake_transformers):
    _, _, fake_idx = main._load_model()
    assert fake_idx == 0


def test_model_is_loaded_once_under_concurrency(fake_transformers):
    threads = [threading.Thread(target=main._load_model) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert fake_transformers == {"processor": 1, "model": 1}


def test_fake_label_lookup_is_case_insensitive():
    assert main._find_fake_label({"0": "real", "1": " FAKE "}) == 1


def test_missing_fake_label_raises_clear_error():
    with pytest.raises(RuntimeError, match="no 'fake' label"):
        main._find_fake_label({0: "cat", 1: "dog"})


def test_failed_load_is_retried_on_the_next_request(fake_transformers, monkeypatch):
    import main as m

    attempts = {"n": 0}
    original = sys.modules["transformers"].AutoModelForImageClassification.from_pretrained

    def flaky(name):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise OSError("network down")
        return original(name)

    monkeypatch.setattr(sys.modules["transformers"].AutoModelForImageClassification, "from_pretrained", flaky)
    with pytest.raises(OSError):
        m._load_model()
    # A failed first load must not be cached as a broken model.
    assert m._model is None
    _, model, fake_idx = m._load_model()
    assert model is not None and fake_idx == 0
    assert attempts["n"] == 2


def test_model_without_fake_label_is_not_cached(fake_transformers, monkeypatch):
    class Config:
        id2label = {"0": "cat", "1": "dog"}

    class Model:
        config = Config()

        def eval(self):
            return self

    monkeypatch.setattr(
        sys.modules["transformers"].AutoModelForImageClassification, "from_pretrained", lambda name: Model()
    )
    with pytest.raises(RuntimeError, match="no 'fake' label"):
        main._load_model()
    assert main._model is None

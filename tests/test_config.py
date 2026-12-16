from pathlib import Path

import pytest

from philodebat.config import Settings

ROOT = Path(__file__).resolve().parents[1]


def test_example_config_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PHILODEBAT_CONFIG", str(ROOT / "config.example.yaml"))
    settings = Settings()
    assert settings.mode == "api"
    assert settings.retrieval.rrf_k == 60
    assert settings.active_llm is settings.llm.api


def test_env_overrides_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PHILODEBAT_CONFIG", str(ROOT / "config.example.yaml"))
    monkeypatch.setenv("PHILODEBAT__MODE", "ollama")
    monkeypatch.setenv("PHILODEBAT__RETRIEVAL__N_FINAL", "12")
    settings = Settings()
    assert settings.mode == "ollama"
    assert settings.retrieval.n_final == 12
    assert settings.active_llm is settings.llm.ollama


def test_missing_config_file_uses_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PHILODEBAT_CONFIG", str(tmp_path / "absent.yaml"))
    assert Settings().retrieval.n_candidates == 50


def test_api_key_read_from_env_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PHILODEBAT_CONFIG", str(ROOT / "config.example.yaml"))
    monkeypatch.setenv("PHILODEBAT_API_KEY", "sk-test")
    assert Settings().llm.api.api_key() == "sk-test"

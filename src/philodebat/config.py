"""Chargement de la configuration : config.yaml, surchargé par les variables d'environnement.

Ordre de priorité (du plus fort au plus faible) : arguments explicites, variables
d'environnement `PHILODEBAT__<SECTION>__<CLÉ>`, `config.yaml`, valeurs par défaut.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

CONFIG_PATH_ENV = "PHILODEBAT_CONFIG"
DEFAULT_CONFIG_PATH = Path("config.yaml")


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LLMEndpoint(_Section):
    base_url: str
    api_key_env: str | None = None
    model: str
    adapters: dict[str, str] = Field(default_factory=dict)

    def api_key(self) -> str | None:
        """Lit la clé dans la variable d'environnement déclarée, jamais dans le fichier."""
        return os.environ.get(self.api_key_env) if self.api_key_env else None


class RequestSettings(_Section):
    timeout_s: float = 120
    max_retries_invalid_output: int = 1


class LLMSettings(_Section):
    api: LLMEndpoint = LLMEndpoint(
        base_url="https://api.example.com/v1", api_key_env="PHILODEBAT_API_KEY", model="TODO"
    )
    local: LLMEndpoint = LLMEndpoint(base_url="http://localhost:8000/v1", model="TODO")
    ollama: LLMEndpoint = LLMEndpoint(base_url="http://localhost:11434/v1", model="TODO")
    judge: LLMEndpoint = LLMEndpoint(
        base_url="https://api.example.com/v1", api_key_env="PHILODEBAT_JUDGE_API_KEY", model="TODO"
    )
    request: RequestSettings = RequestSettings()


class SamplingParams(_Section):
    temperature: float
    top_p: float | None = None
    max_tokens: int


class GenerationSettings(_Section):
    philosopher_turn: SamplingParams = SamplingParams(temperature=0.65, top_p=0.9, max_tokens=600)
    query_rewrite: SamplingParams = SamplingParams(temperature=0.3, max_tokens=150)
    hyde: SamplingParams = SamplingParams(temperature=0.7, max_tokens=250)
    moderator_plan: SamplingParams = SamplingParams(temperature=0.2, max_tokens=500)
    moderator_bridge: SamplingParams = SamplingParams(temperature=0.4, max_tokens=250)
    moderator_synthesis: SamplingParams = SamplingParams(temperature=0.3, max_tokens=700)


class BM25Settings(_Section):
    k1: float = 1.2
    b: float = 0.75
    stemmer: str = "french"


class RetrievalSettings(_Section):
    embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    device: Literal["cuda", "cpu"] = "cuda"
    n_rewrites: int = 4
    use_hyde: bool = True
    rrf_k: int = 60
    n_candidates: int = 50
    n_rerank_keep: int = 20
    n_final: int = 10
    mmr_lambda: float = 0.7
    max_per_work: int = 3
    expand_to_parent_below_tokens: int = 120
    bm25: BM25Settings = BM25Settings()


class VerificationSettings(_Section):
    nli_model: str = "TODO"
    support_threshold: float = 0.5
    guardrail_similarity_threshold: float = 0.8


class DebateSettings(_Section):
    max_philosopher_turns: int = 10
    turns_per_breakpoint: int = 3
    max_breakpoints: int = 3


class APISettings(_Section):
    host: str = "127.0.0.1"
    port: int = 8000


class PathSettings(_Section):
    philosophers: Path = Path("philosophers")
    private: Path = Path("private")
    corpus: Path = Path("corpus")
    index: Path = Path("index")
    eval: Path = Path("eval")


class LoggingSettings(_Section):
    level: str = "INFO"
    json_output: bool = False


class Settings(BaseSettings):
    """Configuration complète, miroir de `config.example.yaml`."""

    model_config = SettingsConfigDict(
        env_prefix="PHILODEBAT__",
        env_nested_delimiter="__",
        extra="forbid",
    )

    mode: Literal["api", "local", "ollama"] = "api"
    llm: LLMSettings = LLMSettings()
    generation: GenerationSettings = GenerationSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    verification: VerificationSettings = VerificationSettings()
    debate: DebateSettings = DebateSettings()
    api: APISettings = APISettings()
    paths: PathSettings = PathSettings()
    logging: LoggingSettings = LoggingSettings()

    @property
    def active_llm(self) -> LLMEndpoint:
        """Le point d'accès LLM du mode courant (api, local ou ollama)."""
        endpoint: LLMEndpoint = getattr(self.llm, self.mode)
        return endpoint

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        path = Path(os.environ.get(CONFIG_PATH_ENV, DEFAULT_CONFIG_PATH))
        yaml_source = YamlConfigSettingsSource(settings_cls, yaml_file=path)
        return (init_settings, env_settings, yaml_source)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Configuration partagée par l'application (mise en cache)."""
    return Settings()

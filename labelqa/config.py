from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LABELQA_")

    database_url: str = "postgresql://labels:labels@127.0.0.1:56749/labels"
    bootstrap: Path | None = None
    provider: Literal["fake", "ollama", "hosted"] = "fake"
    model_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:1.5b"
    model_key: str | None = None
    input_usd_per_million: float = 0
    output_usd_per_million: float = 0
    strategy: Literal["vector", "hybrid", "rerank"] = "rerank"
    keyword: Literal["postgres", "opensearch"] = "postgres"
    opensearch_url: str = "http://127.0.0.1:59200"
    onnx_dir: Path | None = None

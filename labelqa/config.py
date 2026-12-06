from pathlib import Path
from typing import Literal

from psycopg.conninfo import make_conninfo
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LABELQA_")

    database_url: str = "postgresql://labels:labels@127.0.0.1:56749/labels"
    database_password: SecretStr | None = None
    bootstrap: Path | None = None
    provider: Literal["fake", "ollama", "hosted"] = "fake"
    model_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:1.5b"
    model_key: SecretStr | None = None
    input_usd_per_million: float = 0
    output_usd_per_million: float = 0
    strategy: Literal["vector", "hybrid", "rerank"] = "rerank"
    keyword: Literal["postgres", "opensearch"] = "postgres"
    opensearch_url: str = "http://127.0.0.1:59200"
    onnx_dir: Path | None = None

    def database_conninfo(self) -> str:
        if self.database_password:
            return make_conninfo(
                self.database_url, password=self.database_password.get_secret_value()
            )
        return self.database_url

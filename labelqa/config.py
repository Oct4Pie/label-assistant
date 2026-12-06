from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from psycopg.conninfo import make_conninfo
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ModelRate = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LABELQA_", hide_input_in_errors=True)

    database_url: str = Field(
        default="postgresql://labels:labels@127.0.0.1:56749/labels", repr=False
    )
    database_password: SecretStr | None = None
    bootstrap: Path | None = None
    provider: Literal["fake", "ollama", "hosted"] = "fake"
    model_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:1.5b"
    model_key: SecretStr | None = None
    input_usd_per_million: ModelRate = 0
    output_usd_per_million: ModelRate = 0
    strategy: Literal["vector", "hybrid", "rerank"] = "rerank"
    keyword: Literal["postgres", "opensearch"] = "postgres"
    opensearch_url: str = "http://127.0.0.1:59200"
    onnx_dir: Path | None = None

    @model_validator(mode="after")
    def check_hosted_provider(self) -> Self:
        if self.provider == "hosted":
            if not self.model_key or not self.model_key.get_secret_value().strip():
                raise ValueError("A hosted provider requires LABELQA_MODEL_KEY")
            endpoint = urlsplit(self.model_url)
            if (
                endpoint.scheme != "https"
                or not endpoint.hostname
                or endpoint.username is not None
                or endpoint.password is not None
                or endpoint.query
                or endpoint.fragment
            ):
                raise ValueError("A hosted provider requires a plain HTTPS endpoint URL")
        return self

    def database_conninfo(self) -> str:
        if self.database_password:
            return make_conninfo(
                self.database_url, password=self.database_password.get_secret_value()
            )
        return self.database_url

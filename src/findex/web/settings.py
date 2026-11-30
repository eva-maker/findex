from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    # Where the search index comes from:
    #   file     — a prebuilt index file (INDEX_PATH) over .txt files (CORPUS_DIR); read-only.
    #   database — built from the documents table at startup and kept in sync with it.
    index_source: Literal["file", "database"] = "file"
    index_path: Path | None = None
    corpus_dir: Path | None = None
    log_level: str = "INFO"
    enable_bench_routes: bool = False
    # Семантичний пошук увімкнено, лише якщо задано файл векторів (див. `findex embed`).
    embeddings_path: Path | None = None
    embedding_cache: Path | None = None
    # PostgreSQL connection string. Without it the /api/v1 document and analytics endpoints answer 503.
    database_url: str | None = None
    # How often (seconds) a worker checks the database for documents changed by other workers.
    index_sync_interval: float = Field(default=2.0, gt=0)

    @model_validator(mode="after")
    def _check_source(self) -> Self:
        if self.index_source == "file" and self.index_path is None:
            raise ValueError("INDEX_PATH is required when INDEX_SOURCE=file")
        if self.index_source == "database" and not self.database_url:
            raise ValueError("DATABASE_URL is required when INDEX_SOURCE=database")
        return self

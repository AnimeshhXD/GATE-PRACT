from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+psycopg://gate:gate@localhost:5432/gate_mock"
    pyq_directory: str = r"C:\Users\ANIMESH\Desktop\CS"
    syllabus_path: str = r"C:\Users\ANIMESH\Desktop\interview\CS_GATE2027_Syllabus.pdf"
    llm_provider: str = "ollama"
    llm_free_tier: bool = True
    embedding_provider: str = "local_hash"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    llm_api_key: str = ""
    app_password: str = ""
    app_token_secret: str = ""
    ollama_base_url: str = "http://host.docker.internal:11434"
    llm_model: str = "qwen3:8b"
    llm_fallback_model: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 256
    similarity_threshold: float = 0.88
    generation_retries: int = 3
    generation_concurrency: int = Field(default=3, ge=1, le=4)
    generation_queue_limit: int = 10
    daily_generation_job_cap: int = Field(default=10, ge=0)
    generation_worker_poll_seconds: float = 2.0
    generation_job_lease_seconds: int = 900
    recent_year_decay: float = 0.85
    cors_origins: str = "http://localhost:5173"
    db_pool_size: int = 5
    db_max_overflow: int = 5
    db_pool_timeout: int = 30
    db_pool_recycle_seconds: int = 1800


@lru_cache
def get_settings() -> Settings:
    return Settings()

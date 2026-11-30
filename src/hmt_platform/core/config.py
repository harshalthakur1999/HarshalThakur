"""Application configuration powered by Pydantic Settings."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Platform configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "HMT Enterprise AI Intelligence & Decision Platform"
    app_env: str = "development"
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    log_level: str = "INFO"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"

    hf_token: str = ""
    hf_sentiment_model: str = "distilbert-base-uncased-finetuned-sst-2-english"

    vector_db_backend: str = "auto"
    chroma_persist_dir: str = str(BASE_DIR / "storage" / "chroma")
    upload_dir: str = str(BASE_DIR / "storage" / "uploads")
    models_dir: str = str(BASE_DIR / "models")
    sample_data_dir: str = str(BASE_DIR / "data" / "sample")
    frontend_dist_dir: str = str(BASE_DIR / "frontend" / "dist")
    database_url: str = ""


settings = Settings()

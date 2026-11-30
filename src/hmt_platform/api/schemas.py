"""Pydantic request and response schemas for the FastAPI REST API."""

from typing import Any
from pydantic import BaseModel, Field


class CleanRequest(BaseModel):
    drop_duplicates: bool = True
    numeric_strategy: str = Field(default="median", pattern="^(median|mean|zero)$")
    categorical_strategy: str = Field(default="mode", pattern="^(mode|unknown)$")
    trim_strings: bool = True


class MLTrainRequest(BaseModel):
    target_column: str
    task_type: str = Field(default="auto", pattern="^(auto|classification|regression)$")
    n_estimators: int = Field(default=120, ge=10, le=500)
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)


class MLPredictRequest(BaseModel):
    features: dict[str, Any]


class ForecastRequest(BaseModel):
    value_column: str = "Revenue"
    date_column: str | None = "Date"
    horizon: int = Field(default=6, ge=1, le=24)


class SegmentRequest(BaseModel):
    n_clusters: int = Field(default=4, ge=2, le=6)


class DLTrainRequest(BaseModel):
    target_column: str
    epochs: int = Field(default=30, ge=5, le=120)
    hidden_dim: int = Field(default=64, ge=16, le=256)
    learning_rate: float = Field(default=0.005, gt=0.0001, le=0.1)


class NLPRequest(BaseModel):
    text: str = Field(min_length=3)


class RAGSearchRequest(BaseModel):
    query: str = Field(min_length=2)
    top_k: int = Field(default=4, ge=1, le=12)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)


class AgentRunRequest(BaseModel):
    query: str = Field(min_length=2)
    mode: str = "decision"


class SettingsUpdateRequest(BaseModel):
    openai_api_key: str | None = None
    openai_model: str | None = None
    openai_base_url: str | None = None
    vector_db_backend: str | None = None

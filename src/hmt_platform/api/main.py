"""FastAPI REST API & Static Frontend Server for HMT Enterprise AI Platform."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import shutil
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from hmt_platform import __version__
from hmt_platform.api.schemas import (
    AgentRunRequest,
    ChatRequest,
    CleanRequest,
    DLTrainRequest,
    ForecastRequest,
    MLPredictRequest,
    MLTrainRequest,
    NLPRequest,
    RAGSearchRequest,
    SegmentRequest,
    SettingsUpdateRequest,
)
from hmt_platform.core.config import settings
from hmt_platform.core.sample_data import ensure_sample_assets
from hmt_platform.core.state import platform_state


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.models_dir).mkdir(parents=True, exist_ok=True)
    platform_state.bootstrap_defaults()
    yield


app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description="Enterprise-Grade AI/ML, Deep Learning, NLP, RAG, and LangGraph Decision Platform",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_df():
    if platform_state.df is None:
        raise HTTPException(status_code=400, detail="No dataset loaded. Upload a CSV/Excel file or load sample data.")
    return platform_state.df


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "healthy",
        "app_name": settings.app_name,
        "version": __version__,
        "dataset_loaded": platform_state.dataset_name or None,
        "vector_backend": platform_state.rag_engine.active_backend,
        "llm_configured": bool((settings.openai_api_key or "").strip()),
    }


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    eval_report = platform_state.evaluation_engine.build_report(platform_state)
    recs = platform_state.agent_engine._generate_recommendations()
    return {
        "health": health_check(),
        "profile": platform_state.profile,
        "financials": platform_state.financials,
        "evaluation": eval_report,
        "recommendations": recs,
        "ml_metadata": platform_state.ml_engine.active_metadata or None,
        "dl_report": platform_state.dl_engine.last_report or None,
        "rag_inventory": platform_state.rag_engine.list_documents(),
        "last_nlp": platform_state.last_nlp_analysis,
    }


@app.post("/api/data/load-sample")
def load_sample_data() -> dict[str, Any]:
    assets = ensure_sample_assets(Path(settings.sample_data_dir))
    df = platform_state.data_engine.load_tabular_file(assets["csv"])
    res = platform_state.set_dataframe(df, name=assets["csv"].name)
    platform_state.rag_engine.ingest_file(assets["pdf"])
    platform_state.rag_engine.ingest_file(assets["csv"])
    return {
        "message": "Enterprise sample CSV and Strategy PDF loaded.",
        **res,
    }


@app.post("/api/data/upload")
async def upload_data_or_document(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".csv", ".xlsx", ".xls", ".pdf", ".txt", ".md"}:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{suffix}'.")

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / Path(file.filename).name
    with dest.open("wb") as buf:
        shutil.copyfileobj(file.file, buf)

    if suffix in {".csv", ".xlsx", ".xls"}:
        df = platform_state.data_engine.load_tabular_file(dest)
        data_res = platform_state.set_dataframe(df, name=dest.name)
        rag_res = platform_state.rag_engine.ingest_file(dest)
        return {
            "kind": "tabular",
            "filename": dest.name,
            **data_res,
            "rag_chunks_indexed": rag_res["chunks_indexed"],
        }

    rag_res = platform_state.rag_engine.ingest_file(dest)
    nlp_res = platform_state.nlp_engine.analyze_document(rag_res.get("raw_text", ""))
    platform_state.last_nlp_analysis = nlp_res
    return {
        "kind": "document",
        "filename": dest.name,
        "rag": {k: v for k, v in rag_res.items() if k != "raw_text"},
        "nlp": nlp_res,
    }


@app.get("/api/data/profile")
def get_data_profile() -> dict[str, Any]:
    _require_df()
    return {
        "profile": platform_state.profile,
        "financials": platform_state.financials,
        "cleaning_history": platform_state.cleaning_history,
    }


@app.post("/api/data/clean")
def clean_active_dataset(req: CleanRequest) -> dict[str, Any]:
    df = _require_df()
    cleaned_df, report = platform_state.data_engine.clean_dataset(
        df,
        drop_duplicates=req.drop_duplicates,
        numeric_strategy=req.numeric_strategy,
        categorical_strategy=req.categorical_strategy,
        trim_strings=req.trim_strings,
    )
    res = platform_state.set_dataframe(cleaned_df, name=platform_state.dataset_name)
    platform_state.cleaning_history.append(report)
    return {"cleaning_report": report, **res}


@app.get("/api/data/financials")
def get_financial_analysis() -> dict[str, Any]:
    _require_df()
    return platform_state.financials or {}


@app.post("/api/ml/train")
def train_ml_model(req: MLTrainRequest) -> dict[str, Any]:
    df = _require_df()
    try:
        return platform_state.ml_engine.train_supervised(
            df,
            target_col=req.target_column,
            task_type=req.task_type,
            n_estimators=req.n_estimators,
            test_size=req.test_size,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/ml/predict")
def predict_ml(req: MLPredictRequest) -> dict[str, Any]:
    try:
        return platform_state.ml_engine.predict(req.features)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/ml/forecast")
def forecast_series(req: ForecastRequest) -> dict[str, Any]:
    df = _require_df()
    try:
        return platform_state.ml_engine.forecast_series(
            df,
            value_col=req.value_column,
            date_col=req.date_column,
            horizon=req.horizon,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/ml/segment")
def segment_customers(req: SegmentRequest) -> dict[str, Any]:
    df = _require_df()
    try:
        return platform_state.ml_engine.segment_customers(df, n_clusters=req.n_clusters)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/dl/train")
def train_deep_learning(req: DLTrainRequest) -> dict[str, Any]:
    df = _require_df()
    try:
        return platform_state.dl_engine.train(
            df,
            target_col=req.target_column,
            epochs=req.epochs,
            hidden_dim=req.hidden_dim,
            learning_rate=req.learning_rate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/dl/predict")
def predict_deep_learning(req: MLPredictRequest) -> dict[str, Any]:
    try:
        return platform_state.dl_engine.predict(req.features)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/nlp/analyze")
def analyze_nlp(req: NLPRequest) -> dict[str, Any]:
    res = platform_state.nlp_engine.analyze_document(req.text)
    platform_state.last_nlp_analysis = res
    return res


@app.post("/api/rag/upload")
async def upload_rag_document(file: UploadFile = File(...)) -> dict[str, Any]:
    return await upload_data_or_document(file)


@app.post("/api/rag/search")
def rag_semantic_search(req: RAGSearchRequest) -> dict[str, Any]:
    hits = platform_state.rag_engine.semantic_search(req.query, top_k=req.top_k)
    return {
        "query": req.query,
        "vector_backend": platform_state.rag_engine.active_backend,
        "results": hits,
    }


@app.get("/api/rag/documents")
def list_rag_documents() -> dict[str, Any]:
    return platform_state.rag_engine.list_documents()


@app.post("/api/chat")
def chat_with_copilot(req: ChatRequest) -> dict[str, Any]:
    return platform_state.agent_engine.chat(req.message)


@app.get("/api/chat/history")
def get_chat_history() -> dict[str, Any]:
    return {"history": platform_state.agent_engine.chat_history}


@app.post("/api/agent/run")
def run_langgraph_agent(req: AgentRunRequest) -> dict[str, Any]:
    return platform_state.agent_engine.run_workflow(query=req.query, mode=req.mode)


@app.get("/api/agent/recommendations")
def get_decision_recommendations() -> dict[str, Any]:
    return {"recommendations": platform_state.agent_engine._generate_recommendations()}


@app.get("/api/evaluation/report")
def get_evaluation_report() -> dict[str, Any]:
    return platform_state.evaluation_engine.build_report(platform_state)


@app.get("/api/settings")
def get_platform_settings() -> dict[str, Any]:
    masked = ""
    if settings.openai_api_key:
        k = settings.openai_api_key
        masked = f"{k[:6]}...{k[-4:]}" if len(k) > 10 else "***"
    return {
        "app_name": settings.app_name,
        "openai_configured": bool((settings.openai_api_key or "").strip()),
        "openai_key_masked": masked,
        "openai_model": settings.openai_model,
        "openai_base_url": settings.openai_base_url,
        "vector_db_backend": settings.vector_db_backend,
        "active_vector_engine": platform_state.rag_engine.active_backend,
    }


@app.post("/api/settings")
def update_platform_settings(req: SettingsUpdateRequest) -> dict[str, Any]:
    if req.openai_api_key is not None:
        settings.openai_api_key = req.openai_api_key.strip()
    if req.openai_model:
        settings.openai_model = req.openai_model.strip()
    if req.openai_base_url:
        settings.openai_base_url = req.openai_base_url.strip()
    if req.vector_db_backend:
        settings.vector_db_backend = req.vector_db_backend.strip()
        platform_state.rag_engine.preferred_backend = settings.vector_db_backend
        platform_state.rag_engine._rebuild_index()
    return {"message": "Settings updated successfully.", "settings": get_platform_settings()}


# Serve built React SPA if frontend/dist exists
_dist_dir = Path(settings.frontend_dist_dir)
if _dist_dir.exists() and (_dist_dir / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(_dist_dir / "assets")), name="assets")


@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found.")
    index_file = Path(settings.frontend_dist_dir) / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {
        "message": "HMT Enterprise AI Platform API is running. Build frontend/dist to view the web UI, or open /docs for Swagger API.",
    }

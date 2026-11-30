"""Comprehensive automated test suite for HMT Enterprise AI Intelligence & Decision Platform."""

from pathlib import Path
import sys
import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hmt_platform.api.main import app
from hmt_platform.core.sample_data import ensure_sample_assets
from hmt_platform.data_engine.processor import DataEngine
from hmt_platform.dl_engine.neural_net import DeepLearningEngine
from hmt_platform.ml_engine.trainer import MLEngine
from hmt_platform.nlp_engine.analyzer import NLPEngine
from hmt_platform.rag_engine.vector_rag import RAGEngine


def test_data_engine_profile_clean_and_financials(tmp_path: Path):
    assets = ensure_sample_assets(tmp_path)
    engine = DataEngine()
    df = engine.load_tabular_file(assets["csv"])
    profile = engine.profile_dataset(df, name="sample.csv")

    assert profile["shape"]["rows"] == 244
    assert profile["quality"]["total_missing"] > 0
    assert profile["quality"]["duplicate_rows"] == 4

    cleaned, report = engine.clean_dataset(df)
    assert report["duplicates_removed"] == 4
    assert report["missing_after"] == 0
    assert len(cleaned) == 240

    fin = engine.analyze_financials(cleaned)
    assert fin["kpis"]["total_revenue"] > 0
    assert len(fin["by_region"]) >= 4
    assert len(fin["monthly_trends"]) >= 4


def test_ml_and_dl_engines(tmp_path: Path):
    assets = ensure_sample_assets(tmp_path)
    data_eng = DataEngine()
    df, _ = data_eng.clean_dataset(data_eng.load_tabular_file(assets["csv"]))

    ml = MLEngine(tmp_path / "models")
    clf_res = ml.train_supervised(df, target_col="Churned", task_type="classification", n_estimators=30)
    assert clf_res["task_type"] == "classification"
    assert clf_res["metrics"]["accuracy"] >= 0.5
    pred = ml.predict(clf_res["sample_input"])
    assert "prediction" in pred

    forecast = ml.forecast_series(df, value_col="Revenue", date_col="Date", horizon=4)
    assert len(forecast["forecast"]) == 4

    seg = ml.segment_customers(df, n_clusters=4)
    assert seg["n_clusters"] == 4
    assert len(seg["clusters"]) == 4

    dl = DeepLearningEngine(tmp_path / "models")
    dl_res = dl.train(df, target_col="Churned", epochs=8, hidden_dim=24)
    assert len(dl_res["history"]) == 8
    assert dl_res["parameter_count"] > 0
    dl_pred = dl.predict(clf_res["sample_input"])
    assert "prediction" in dl_pred


def test_nlp_and_rag_engines(tmp_path: Path):
    assets = ensure_sample_assets(tmp_path)
    rag = RAGEngine()
    ing = rag.ingest_file(assets["pdf"])
    assert ing["chunks_indexed"] >= 1

    hits = rag.semantic_search("What is the churn probability for high support tickets?", top_k=2)
    assert len(hits) >= 1
    assert hits[0]["source_name"] == assets["pdf"].name

    nlp = NLPEngine()
    nlp_res = nlp.analyze_document(ing["raw_text"])
    assert nlp_res["sentiment"]["label"] in {"Positive", "Neutral", "Negative"}
    assert nlp_res["stats"]["words"] > 20


def test_fastapi_end_to_end_endpoints():
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "healthy"

        r_overview = client.get("/api/overview")
        assert r_overview.status_code == 200
        ov = r_overview.json()
        assert ov["profile"]["shape"]["rows"] >= 240
        assert ov["financials"]["kpis"]["total_revenue"] > 0

        r_clean = client.post("/api/data/clean", json={"drop_duplicates": True})
        assert r_clean.status_code == 200
        assert r_clean.json()["cleaning_report"]["missing_after"] == 0

        r_ml = client.post("/api/ml/train", json={"target_column": "Revenue", "task_type": "regression", "n_estimators": 30})
        assert r_ml.status_code == 200
        assert "r2_score" in r_ml.json()["metrics"]

        r_search = client.post("/api/rag/search", json={"query": "operating margins and APAC", "top_k": 3})
        assert r_search.status_code == 200
        assert len(r_search.json()["results"]) >= 1

        r_agent = client.post("/api/agent/run", json={"query": "Recommend actions to reduce churn and grow revenue"})
        assert r_agent.status_code == 200
        agent_data = r_agent.json()
        assert len(agent_data["trace"]) == 6
        assert len(agent_data["recommendations"]) >= 1

        r_chat = client.post("/api/chat", json={"message": "Summarize Q4 financial outlook and top revenue region"})
        assert r_chat.status_code == 200
        assert len(r_chat.json()["reply"]) > 40

        r_eval = client.get("/api/evaluation/report")
        assert r_eval.status_code == 200
        assert r_eval.json()["enterprise_ai_readiness"] > 0

        r_dl = client.post("/api/dl/train", json={"target_column": "Churned", "epochs": 8, "hidden_dim": 32})
        assert r_dl.status_code == 200
        assert len(r_dl.json()["history"]) == 8

        r_forecast = client.post("/api/ml/forecast", json={"value_column": "Revenue", "date_column": "Date", "horizon": 4})
        assert r_forecast.status_code == 200
        assert len(r_forecast.json()["forecast"]) == 4

        r_seg = client.post("/api/ml/segment", json={"n_clusters": 4})
        assert r_seg.status_code == 200
        assert r_seg.json()["n_clusters"] == 4

        r_nlp = client.post("/api/nlp/analyze", json={"text": "Strong 25% revenue growth and improved margins across APAC."})
        assert r_nlp.status_code == 200
        assert r_nlp.json()["sentiment"]["label"] == "Positive"

        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "HMT Enterprise AI Intelligence" in r_ui.text

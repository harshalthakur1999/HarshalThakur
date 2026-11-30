"""Central Platform State coordinating all AI/ML, Deep Learning, NLP, RAG, and Agent engines."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import pandas as pd

from hmt_platform.core.config import settings
from hmt_platform.core.logger import get_logger
from hmt_platform.core.sample_data import ensure_sample_assets
from hmt_platform.data_engine.processor import DataEngine
from hmt_platform.ml_engine.trainer import MLEngine
from hmt_platform.dl_engine.neural_net import DeepLearningEngine
from hmt_platform.nlp_engine.analyzer import NLPEngine
from hmt_platform.rag_engine.vector_rag import RAGEngine
from hmt_platform.agent_engine.workflow import EnterpriseAgentEngine
from hmt_platform.evaluation.evaluator import EvaluationEngine

logger = get_logger(__name__)


class PlatformState:
    """Singleton-style orchestrator maintaining live datasets, models, vector store, and metrics."""

    def __init__(self) -> None:
        self.data_engine = DataEngine()
        self.ml_engine = MLEngine(Path(settings.models_dir))
        self.dl_engine = DeepLearningEngine(Path(settings.models_dir))
        self.nlp_engine = NLPEngine()
        self.rag_engine = RAGEngine(preferred_backend=settings.vector_db_backend)
        self.evaluation_engine = EvaluationEngine()
        self.agent_engine = EnterpriseAgentEngine(self)

        self.df: pd.DataFrame | None = None
        self.dataset_name: str = ""
        self.profile: dict[str, Any] | None = None
        self.financials: dict[str, Any] | None = None
        self.cleaning_history: list[dict[str, Any]] = []
        self.last_nlp_analysis: dict[str, Any] | None = None
        self._bootstrapped = False

    def set_dataframe(self, df: pd.DataFrame, name: str) -> dict[str, Any]:
        """Register a DataFrame and compute profiling + financial analytics."""
        self.df = df
        self.dataset_name = name
        self.profile = self.data_engine.profile_dataset(df, name=name)
        self.financials = self.data_engine.analyze_financials(df)
        return {"profile": self.profile, "financials": self.financials}

    def bootstrap_defaults(self) -> None:
        """Load enterprise sample CSV + PDF and train baseline ML & DL models on first start."""
        if self._bootstrapped:
            return
        try:
            assets = ensure_sample_assets(Path(settings.sample_data_dir))
            df = self.data_engine.load_tabular_file(assets["csv"])
            self.set_dataframe(df, name=assets["csv"].name)

            rag_res = self.rag_engine.ingest_file(assets["pdf"])
            self.rag_engine.ingest_file(assets["csv"])
            if rag_res.get("raw_text"):
                self.last_nlp_analysis = self.nlp_engine.analyze_document(rag_res["raw_text"])

            # Train baseline ML & PyTorch DL models on cleaned sample copy so dashboards are immediately populated
            clean_df, _ = self.data_engine.clean_dataset(df)
            if "Churned" in clean_df.columns:
                self.ml_engine.train_supervised(clean_df, target_col="Churned", task_type="classification")
                self.dl_engine.train(clean_df, target_col="Churned", epochs=25, hidden_dim=48)

            self._bootstrapped = True
            logger.info("HMT Platform bootstrapped with sample enterprise data, RAG index, ML, and DL models.")
        except Exception as exc:
            logger.warning("Bootstrap encountered non-fatal issue: %s", exc)


platform_state = PlatformState()

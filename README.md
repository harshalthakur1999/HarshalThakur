# HMT Enterprise AI Intelligence & Decision Platform

An end-to-end, production-structured **Enterprise AI/ML + Generative AI Intelligence Platform** built for Financial Analytics, Predictive Machine Learning, PyTorch Deep Learning, NLP, FAISS Vector RAG, and LangGraph Multi-Agent Decision Intelligence, paired with a fully animated dark-mode React command center.

## Architecture

```text
USER -> Animated React + Framer Motion UI -> FastAPI REST Backend
             |
   +---------+---------+
   |         |         |
   v         v         v
DATA       ML/DL     GENAI
ENGINE    ENGINE    ENGINE
(Pandas) (Sklearn/  (LangChain +
          PyTorch)   OpenAI / Local)
   |         |         |
   +---------+---------+
             |
             v
    RAG VECTOR SYSTEM (FAISS / Cosine)
             |
             v
    LANGGRAPH 6-NODE WORKFLOW
             |
             v
    UNIFIED EVALUATION ENGINE
```

## Key Modules & Capabilities

1. **AI Data Analyst (`data_engine`)**: CSV/Excel/PDF ingestion, automatic profiling, data quality scorecards, missing-value & duplicate detection, one-click data cleaning, correlation EDA, revenue & monthly trend analytics.
2. **ML Prediction Engine (`ml_engine`)**: Automated Classification & Regression pipelines (Scikit-Learn RandomForest + ColumnTransformer), feature importance, live real-time inference, harmonic Ridge time-series forecasting, and K-Means + PCA customer segmentation.
3. **PyTorch Deep Learning Studio (`dl_engine`)**: Tabular Multi-Layer Perceptron (`LayerNorm` + `GELU` + `Dropout` + `AdamW`) with epoch-by-epoch loss/accuracy curves and `.pt` checkpoint persistence.
4. **NLP & Document Intelligence (`nlp_engine`)**: Financial sentiment scoring, monetary/percentage/entity extraction, top keyword frequency, and extractive summarization.
5. **RAG Document Assistant (`rag_engine`)**: Overlapping chunking + `FAISS IndexFlatIP` semantic vector search across PDF, Excel, CSV, and text documents.
6. **LangGraph Multi-Agent Workflow & AI Chatbot (`agent_engine`)**: 6-node stateful `StateGraph` (`Intent Router -> AI Data Analyst -> ML/DL Strategist -> RAG Retriever -> Decision Synthesizer -> Quality & Grounding Guard`) with optional OpenAI/LangChain upgrade and full local analytical reasoning out-of-the-box.
7. **Evaluation Engine (`evaluation`)**: Unified readiness scorecard, confusion matrix, ML vs DL benchmarking, and RAG grounding/latency telemetry.
8. **Animated Enterprise UI (`frontend`)**: 10 interactive, Framer Motion + Canvas + SVG + Recharts animated dashboard modules served seamlessly by FastAPI.

## Quick Start (Windows / PowerShell)

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Launch the full platform (FastAPI + Animated Web UI)
python run_app.py
```

Open **http://127.0.0.1:8000** in your browser (Swagger API docs available at **http://127.0.0.1:8000/docs**).

## Running Automated Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```

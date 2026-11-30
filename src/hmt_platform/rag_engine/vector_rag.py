"""Document Ingestion (PDF, Excel, CSV, TXT), Chunking, Vector Indexing, and Semantic RAG."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import uuid
import numpy as np
import pandas as pd
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import faiss  # type: ignore
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    faiss = None


@dataclass
class DocumentChunk:
    """Represents an indexed text chunk with provenance metadata."""

    chunk_id: str
    source_name: str
    file_type: str
    chunk_index: int
    content: str
    char_count: int


class RAGEngine:
    """Enterprise RAG engine supporting PDF/Excel/CSV/TXT ingestion and semantic vector search."""

    def __init__(self, preferred_backend: str = "auto") -> None:
        self.preferred_backend = preferred_backend
        self.chunks: list[DocumentChunk] = []
        self.documents_meta: dict[str, dict[str, Any]] = {}
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix: np.ndarray | None = None
        self._faiss_index: Any = None
        self.active_backend: str = "FAISS Vector Index" if FAISS_AVAILABLE else "NumPy Cosine Vector Store"

    @staticmethod
    def extract_text_from_file(file_path: Path) -> tuple[str, str]:
        """Extract structured text from PDF, Excel, CSV, or plain text files."""
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(file_path))
            pages = []
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    pages.append(f"[Page {idx}]\n{txt}")
            return "\n\n".join(pages), "pdf"

        if suffix == ".csv":
            df = pd.read_csv(file_path)
            summary_lines = [
                f"CSV Dataset: {file_path.name} ({len(df)} rows, {len(df.columns)} columns)",
                f"Columns: {', '.join(map(str, df.columns))}",
            ]
            for idx, row in df.head(60).iterrows():
                row_str = "; ".join(f"{col}: {row[col]}" for col in df.columns)
                summary_lines.append(f"Row {idx + 1}: {row_str}")
            return "\n".join(summary_lines), "csv"

        if suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(file_path)
            summary_lines = [
                f"Excel Workbook: {file_path.name} ({len(df)} rows, {len(df.columns)} columns)",
                f"Columns: {', '.join(map(str, df.columns))}",
            ]
            for idx, row in df.head(60).iterrows():
                row_str = "; ".join(f"{col}: {row[col]}" for col in df.columns)
                summary_lines.append(f"Row {idx + 1}: {row_str}")
            return "\n".join(summary_lines), "excel"

        if suffix in {".txt", ".md"}:
            return file_path.read_text(encoding="utf-8", errors="ignore"), "text"

        raise ValueError(f"Unsupported document type: {suffix}")

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 550, overlap: int = 90) -> list[str]:
        """Split text into overlapping semantic chunks respecting paragraph/line boundaries."""
        clean = text.strip()
        if not clean:
            return []
        if len(clean) <= chunk_size:
            return [clean]

        chunks: list[str] = []
        start = 0
        while start < len(clean):
            end = min(len(clean), start + chunk_size)
            if end < len(clean):
                split_nl = clean.rfind("\n", start + chunk_size // 2, end)
                split_sp = clean.rfind(" ", start + chunk_size // 2, end)
                cut = split_nl if split_nl != -1 else split_sp
                if cut > start:
                    end = cut
            piece = clean[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= len(clean):
                break
            start = max(start + 1, end - overlap)
        return chunks

    def _rebuild_index(self) -> None:
        """Fit vector embeddings and populate FAISS / dense vector index."""
        if not self.chunks:
            self._vectorizer = None
            self._matrix = None
            self._faiss_index = None
            return

        corpus = [c.content for c in self.chunks]
        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=4096,
            sublinear_tf=True,
        )
        sparse = self._vectorizer.fit_transform(corpus)
        dense = sparse.toarray().astype(np.float32)

        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        dense = dense / norms
        self._matrix = dense

        if FAISS_AVAILABLE and self.preferred_backend != "local":
            dim = dense.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(dense)
            self._faiss_index = index
            self.active_backend = "FAISS IndexFlatIP"
        else:
            self._faiss_index = None
            self.active_backend = "NumPy Cosine Vector Store"

    def ingest_file(self, file_path: Path, chunk_size: int = 550, overlap: int = 90) -> dict[str, Any]:
        """Extract, chunk, and index a file into the vector store."""
        text, ftype = self.extract_text_from_file(file_path)
        if not text.strip():
            raise ValueError(f"No readable text extracted from {file_path.name}.")

        doc_chunks = self.chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        source_name = file_path.name

        # Remove previous chunks from same filename to avoid stale duplicates
        self.chunks = [c for c in self.chunks if c.source_name != source_name]
        for idx, piece in enumerate(doc_chunks):
            self.chunks.append(
                DocumentChunk(
                    chunk_id=str(uuid.uuid4())[:8],
                    source_name=source_name,
                    file_type=ftype,
                    chunk_index=idx + 1,
                    content=piece,
                    char_count=len(piece),
                )
            )

        self.documents_meta[source_name] = {
            "source_name": source_name,
            "file_type": ftype,
            "chunk_count": len(doc_chunks),
            "total_chars": len(text),
            "raw_preview": text[:1500],
        }
        self._rebuild_index()

        return {
            "source_name": source_name,
            "file_type": ftype,
            "chunks_indexed": len(doc_chunks),
            "total_documents": len(self.documents_meta),
            "total_chunks": len(self.chunks),
            "vector_backend": self.active_backend,
            "raw_text": text,
        }

    def ingest_text(self, title: str, text: str, file_type: str = "note") -> dict[str, Any]:
        """Ingest raw text directly into the vector index."""
        doc_chunks = self.chunk_text(text)
        self.chunks = [c for c in self.chunks if c.source_name != title]
        for idx, piece in enumerate(doc_chunks):
            self.chunks.append(
                DocumentChunk(
                    chunk_id=str(uuid.uuid4())[:8],
                    source_name=title,
                    file_type=file_type,
                    chunk_index=idx + 1,
                    content=piece,
                    char_count=len(piece),
                )
            )
        self.documents_meta[title] = {
            "source_name": title,
            "file_type": file_type,
            "chunk_count": len(doc_chunks),
            "total_chars": len(text),
            "raw_preview": text[:1500],
        }
        self._rebuild_index()
        return {
            "source_name": title,
            "chunks_indexed": len(doc_chunks),
            "vector_backend": self.active_backend,
        }

    def semantic_search(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        """Retrieve the top-k most semantically relevant document chunks."""
        if not self.chunks or self._vectorizer is None or self._matrix is None:
            return []

        q_vec = self._vectorizer.transform([query]).toarray().astype(np.float32)
        norm = np.linalg.norm(q_vec, axis=1, keepdims=True)
        if norm[0, 0] > 0:
            q_vec = q_vec / norm

        k = min(top_k, len(self.chunks))
        results: list[dict[str, Any]] = []

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_vec, k)
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self.chunks):
                    continue
                chunk = self.chunks[int(idx)]
                results.append({
                    **asdict(chunk),
                    "similarity": round(max(0.0, float(score)), 4),
                })
        else:
            sims = cosine_similarity(q_vec, self._matrix)[0]
            top_idx = np.argsort(sims)[::-1][:k]
            for idx in top_idx:
                chunk = self.chunks[int(idx)]
                results.append({
                    **asdict(chunk),
                    "similarity": round(max(0.0, float(sims[int(idx)])), 4),
                })

        return results

    def list_documents(self) -> dict[str, Any]:
        """Return indexed document inventory and vector store status."""
        return {
            "vector_backend": self.active_backend,
            "total_documents": len(self.documents_meta),
            "total_chunks": len(self.chunks),
            "documents": list(self.documents_meta.values()),
        }

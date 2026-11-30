"""NLP Processing, Financial Sentiment Analysis, Entity Extraction, and Summarization."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "is", "was", "are", "were", "be", "been", "being", "have",
    "has", "had", "do", "does", "did", "will", "would", "could", "should", "may",
    "might", "can", "this", "that", "these", "those", "it", "its", "their", "our",
    "we", "they", "you", "your", "into", "over", "under", "more", "than", "per",
}

_POSITIVE_LEXICON = {
    "growth": 1.4, "acceleration": 1.6, "profit": 1.5, "profitable": 1.6, "expansion": 1.3,
    "strong": 1.2, "record": 1.4, "exceeds": 1.5, "exceed": 1.4, "increase": 1.1,
    "improved": 1.3, "improvement": 1.3, "gain": 1.2, "gains": 1.2, "outperform": 1.6,
    "surge": 1.5, "resilient": 1.2, "efficient": 1.1, "opportunity": 1.1, "scale": 1.0,
    "reduced": 0.9, "retention": 1.1, "proactive": 1.0, "optimal": 1.3, "success": 1.4,
    "high": 0.7, "leading": 1.2, "solid": 1.1, "upgrade": 1.2, "innovation": 1.2,
}

_NEGATIVE_LEXICON = {
    "loss": -1.6, "losses": -1.6, "decline": -1.4, "declining": -1.4, "churn": -1.4,
    "churned": -1.5, "risk": -1.1, "risks": -1.1, "drop": -1.3, "weak": -1.3,
    "contraction": -1.5, "deficit": -1.5, "delay": -1.1, "failure": -1.6, "error": -1.2,
    "expensive": -1.0, "costly": -1.1, "low": -0.8, "volatile": -1.0, "warning": -1.1,
    "debt": -1.1, "slowdown": -1.3, "miss": -1.3, "underperform": -1.5, "critical": -0.9,
}

_NEGATIONS = {"not", "no", "never", "neither", "without", "hardly"}


class NLPEngine:
    """Provides tokenization, sentiment scoring, entity extraction, and extractive summary."""

    def __init__(self, use_transformers: bool = False) -> None:
        self._hf_pipeline = None
        if use_transformers:
            try:
                from transformers import pipeline
                self._hf_pipeline = pipeline("sentiment-analysis", local_files_only=True)
            except Exception:
                self._hf_pipeline = None

    @staticmethod
    def preprocess(text: str) -> dict[str, Any]:
        """Clean and tokenize text into sentences and filtered tokens."""
        clean_text = re.sub(r"\s+", " ", text).strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_text) if s.strip()]
        tokens = re.findall(r"[A-Za-z0-9%$]+(?:[-'][A-Za-z0-9]+)*", clean_text.lower())
        content_tokens = [t for t in tokens if t not in _STOPWORDS and len(t) > 2]
        return {
            "clean_text": clean_text,
            "sentences": sentences,
            "tokens": tokens,
            "content_tokens": content_tokens,
        }

    def analyze_sentiment(self, text: str) -> dict[str, Any]:
        """Score sentiment using cached Transformers (if available) or calibrated financial lexicon."""
        if self._hf_pipeline is not None and text.strip():
            try:
                res = self._hf_pipeline(text[:512])[0]
                lbl = res["label"].upper()
                score = float(res["score"])
                polarity = score if "POS" in lbl else -score
                return {
                    "engine": "HuggingFace Transformer",
                    "label": "Positive" if polarity > 0.1 else ("Negative" if polarity < -0.1 else "Neutral"),
                    "polarity": round(polarity, 4),
                    "confidence": round(score, 4),
                }
            except Exception:
                pass

        prep = self.preprocess(text)
        tokens = prep["tokens"]
        if not tokens:
            return {"engine": "Financial Lexicon NLP", "label": "Neutral", "polarity": 0.0, "confidence": 0.5}

        score = 0.0
        hits = 0
        for idx, tok in enumerate(tokens):
            weight = _POSITIVE_LEXICON.get(tok, 0.0) or _NEGATIVE_LEXICON.get(tok, 0.0)
            if weight != 0.0:
                window = tokens[max(0, idx - 2) : idx]
                if any(w in _NEGATIONS for w in window):
                    weight *= -0.8
                score += weight
                hits += 1

        polarity = max(-1.0, min(1.0, score / max(2.5, hits * 1.4)))
        label = "Positive" if polarity > 0.12 else ("Negative" if polarity < -0.12 else "Neutral")
        confidence = round(min(0.98, 0.55 + abs(polarity) * 0.42), 4)
        return {
            "engine": "Financial Lexicon NLP",
            "label": label,
            "polarity": round(polarity, 4),
            "confidence": confidence,
        }

    def extract_entities_and_keywords(self, text: str, top_k: int = 10) -> dict[str, Any]:
        """Extract financial figures, percentages, quarters, capitalized phrases, and keywords."""
        prep = self.preprocess(text)
        money = re.findall(r"\$\s?\d+(?:,\d{3})*(?:\.\d+)?(?:\s?[MBKmbk])?", text)
        percentages = re.findall(r"\d+(?:\.\d+)?%", text)
        quarters = re.findall(r"\bQ[1-4](?:[- ]\d{4})?\b", text)
        multipliers = re.findall(r"\b\d+(?:\.\d+)?x\b", text)
        proper_terms = re.findall(r"\b[A-Z][A-Za-z0-9]{2,}(?:\s+[A-Z][A-Za-z0-9]{2,}){0,2}\b", text)

        term_counts = Counter(prep["content_tokens"])
        keywords = [{"term": k, "count": int(v)} for k, v in term_counts.most_common(top_k)]

        return {
            "financial_figures": list(dict.fromkeys(money))[:12],
            "percentages": list(dict.fromkeys(percentages))[:12],
            "quarters": list(dict.fromkeys(quarters))[:8],
            "multipliers": list(dict.fromkeys(multipliers))[:8],
            "key_entities": list(dict.fromkeys(proper_terms))[:15],
            "top_keywords": keywords,
        }

    def summarize(self, text: str, max_sentences: int = 3) -> str:
        """Produce an extractive summary selecting highest-information sentences."""
        prep = self.preprocess(text)
        sentences = prep["sentences"]
        if len(sentences) <= max_sentences:
            return " ".join(sentences)

        freq = Counter(prep["content_tokens"])
        scored: list[tuple[float, int, str]] = []
        for idx, sent in enumerate(sentences):
            words = re.findall(r"[A-Za-z0-9]+", sent.lower())
            content = [w for w in words if w not in _STOPWORDS]
            if not content:
                continue
            score = sum(freq[w] for w in content) / (len(content) ** 0.7)
            if re.search(r"\d+%|\$\d+", sent):
                score *= 1.25
            scored.append((score, idx, sent))

        top = sorted(sorted(scored, key=lambda x: x[0], reverse=True)[:max_sentences], key=lambda x: x[1])
        return " ".join(item[2] for item in top)

    def analyze_document(self, text: str) -> dict[str, Any]:
        """Full NLP analysis combining stats, sentiment, entities, and summary."""
        prep = self.preprocess(text)
        unique_tokens = len(set(prep["content_tokens"]))
        total_tokens = len(prep["tokens"])
        return {
            "stats": {
                "characters": len(text),
                "words": total_tokens,
                "sentences": len(prep["sentences"]),
                "unique_keywords": unique_tokens,
                "lexical_diversity": round(unique_tokens / max(1, len(prep["content_tokens"])), 4),
            },
            "sentiment": self.analyze_sentiment(text),
            "entities": self.extract_entities_and_keywords(text),
            "summary": self.summarize(text, max_sentences=3),
        }

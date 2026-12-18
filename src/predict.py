"""Inference wrapper for the trained SMS Spam Detection pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

from src.features import extract_surface_signals
from src.train import DEFAULT_METRICS_PATH, DEFAULT_MODEL_PATH


def _risk_level(spam_prob: float) -> str:
    if spam_prob >= 0.80:
        return "high"
    if spam_prob >= 0.50:
        return "medium"
    if spam_prob >= 0.25:
        return "low"
    return "safe"


class SpamClassifier:
    """Loads a persisted SMS spam pipeline and produces explained predictions."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        metrics_path: str | Path = DEFAULT_METRICS_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}. "
                "Run `python -m src.train` first."
            )

        artifact = joblib.load(self.model_path)
        self.model_name: str = artifact["model_name"]
        self.pipeline: Pipeline = artifact["pipeline"]
        self.threshold: float = float(artifact.get("threshold", 0.5))
        self.trained_at: str = artifact.get("trained_at", "")

        self._word_vectorizer: TfidfVectorizer | None = None
        self._word_names: np.ndarray | None = None
        self._word_weights: np.ndarray | None = None
        self._init_explanation_weights()

    def _init_explanation_weights(self) -> None:
        features = self.pipeline.named_steps.get("features")
        clf = self.pipeline.named_steps.get("clf")
        if not isinstance(features, FeatureUnion):
            return
        word_vec = features.named_transformers.get("word_tfidf")
        if not isinstance(word_vec, TfidfVectorizer):
            return

        names = np.array(word_vec.get_feature_names_out())
        n_word = len(names)
        weights: np.ndarray | None = None

        if hasattr(clf, "coef_"):
            weights = np.asarray(clf.coef_[0][:n_word], dtype=float)
        elif hasattr(clf, "feature_log_prob_"):
            lp = np.asarray(clf.feature_log_prob_, dtype=float)
            weights = lp[1, :n_word] - lp[0, :n_word]
        elif hasattr(clf, "calibrated_classifiers_"):
            coefs = [
                np.asarray(cc.estimator.coef_[0][:n_word], dtype=float)
                for cc in clf.calibrated_classifiers_
                if hasattr(cc.estimator, "coef_")
            ]
            if coefs:
                weights = np.mean(coefs, axis=0)

        if weights is not None:
            self._word_vectorizer = word_vec
            self._word_names = names
            self._word_weights = weights

    def _explain_message(self, message: str, top_k: int = 6) -> list[dict[str, Any]]:
        if self._word_vectorizer is None or self._word_weights is None or self._word_names is None:
            return []

        vec = self._word_vectorizer.transform([message])
        indices = vec.indices
        values = vec.data
        if len(indices) == 0:
            return []

        contributions = values * self._word_weights[indices]
        order = np.argsort(np.abs(contributions))[::-1][:top_k]

        explanation: list[dict[str, Any]] = []
        for pos in order:
            idx = indices[pos]
            score = float(contributions[pos])
            if abs(score) < 1e-4:
                continue
            explanation.append(
                {
                    "term": str(self._word_names[idx]),
                    "direction": "spam" if score > 0 else "ham",
                    "impact": round(score, 4),
                }
            )
        return explanation

    def predict(self, message: str) -> dict[str, Any]:
        """Classify a single SMS message with probability and explanations."""
        text = (message or "").strip()
        if not text:
            raise ValueError("Message text cannot be empty.")

        spam_prob = float(self.pipeline.predict_proba([text])[0, 1])
        is_spam = spam_prob >= self.threshold
        label = "spam" if is_spam else "ham"
        confidence = spam_prob if is_spam else (1.0 - spam_prob)

        return {
            "message": text,
            "label": label,
            "is_spam": is_spam,
            "spam_probability": round(spam_prob, 4),
            "ham_probability": round(1.0 - spam_prob, 4),
            "confidence": round(confidence, 4),
            "risk_level": _risk_level(spam_prob),
            "threshold": self.threshold,
            "model_name": self.model_name,
            "top_terms": self._explain_message(text),
            "signals": extract_surface_signals(text),
        }

    def predict_batch(self, messages: list[str]) -> list[dict[str, Any]]:
        """Classify multiple SMS messages."""
        results: list[dict[str, Any]] = []
        for msg in messages:
            cleaned = (msg or "").strip()
            if cleaned:
                results.append(self.predict(cleaned))
        return results

    def load_metrics(self) -> dict[str, Any]:
        """Load the saved evaluation metrics JSON if available."""
        if not self.metrics_path.exists():
            return {}
        return json.loads(self.metrics_path.read_text(encoding="utf-8"))

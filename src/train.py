"""Train, benchmark, and persist the SMS Spam Detection model pipeline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.data import DEFAULT_DATASET_PATH, PROJECT_ROOT, load_sms_dataset
from src.features import normalize_sms

DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "sms_spam_model.joblib"
DEFAULT_METRICS_PATH = DEFAULT_MODEL_DIR / "metrics.json"
RANDOM_STATE = 42


def build_vectorizer_union() -> FeatureUnion:
    """Combine word n-grams and character n-grams for robust SMS modeling."""
    return FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    preprocessor=normalize_sms,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    token_pattern=r"(?u)\b\w+\b",
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    preprocessor=normalize_sms,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def build_candidate_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Create candidate classification pipelines to benchmark."""
    return {
        "Multinomial Naive Bayes": Pipeline(
            [
                ("features", build_vectorizer_union()),
                ("clf", MultinomialNB(alpha=0.25)),
            ]
        ),
        "Complement Naive Bayes": Pipeline(
            [
                ("features", build_vectorizer_union()),
                ("clf", ComplementNB(alpha=0.25)),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("features", build_vectorizer_union()),
                (
                    "clf",
                    LogisticRegression(
                        C=4.0,
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Calibrated Linear SVM": Pipeline(
            [
                ("features", build_vectorizer_union()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(
                            C=1.0,
                            class_weight="balanced",
                            random_state=random_state,
                        ),
                        method="sigmoid",
                        cv=5,
                    ),
                ),
            ]
        ),
    }


def _evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def _extract_top_terms(pipeline: Pipeline, limit: int = 15) -> dict[str, list[dict[str, Any]]]:
    """Extract top spam and ham indicator terms from word TF-IDF if supported."""
    features: FeatureUnion = pipeline.named_steps["features"]
    word_vec: TfidfVectorizer = features.named_transformers["word_tfidf"]
    feature_names = np.array(word_vec.get_feature_names_out())
    n_word = len(feature_names)
    clf = pipeline.named_steps["clf"]

    scores: np.ndarray | None = None
    if hasattr(clf, "coef_"):
        scores = np.asarray(clf.coef_[0][:n_word], dtype=float)
    elif hasattr(clf, "feature_log_prob_"):
        log_prob = np.asarray(clf.feature_log_prob_, dtype=float)
        scores = log_prob[1, :n_word] - log_prob[0, :n_word]
    elif hasattr(clf, "calibrated_classifiers_"):
        coefs = [
            np.asarray(cc.estimator.coef_[0][:n_word], dtype=float)
            for cc in clf.calibrated_classifiers_
            if hasattr(cc.estimator, "coef_")
        ]
        if coefs:
            scores = np.mean(coefs, axis=0)

    if scores is None:
        return {"spam_terms": [], "ham_terms": []}

    top_spam_idx = np.argsort(scores)[::-1][:limit]
    top_ham_idx = np.argsort(scores)[:limit]

    return {
        "spam_terms": [
            {"term": str(feature_names[i]), "weight": round(float(scores[i]), 4)}
            for i in top_spam_idx
        ],
        "ham_terms": [
            {"term": str(feature_names[i]), "weight": round(float(-scores[i]), 4)}
            for i in top_ham_idx
        ],
    }


def train_and_save(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    *,
    test_size: float = 0.2,
    cv_folds: int = 5,
    random_state: int = RANDOM_STATE,
    deduplicate: bool = True,
) -> dict[str, Any]:
    """Load data, compare models via CV + holdout split, and save the winner."""
    df, data_stats = load_sms_dataset(dataset_path, deduplicate=deduplicate)

    X = df["message"].to_numpy()
    y = df["target"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    candidates = build_candidate_pipelines(random_state=random_state)

    benchmark: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}

    for name, pipeline in candidates.items():
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "precision", "recall", "accuracy", "roc_auc"],
            n_jobs=-1,
        )
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        test_metrics = _evaluate_predictions(y_test, y_pred, y_prob)

        benchmark.append(
            {
                "name": name,
                "cv": {
                    "f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
                    "f1_std": round(float(np.std(cv_scores["test_f1"])), 4),
                    "precision_mean": round(float(np.mean(cv_scores["test_precision"])), 4),
                    "recall_mean": round(float(np.mean(cv_scores["test_recall"])), 4),
                    "accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
                    "roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
                },
                "test": test_metrics,
            }
        )

    # Select best model by cross-validated F1 (tie-break by test PR-AUC and ROC-AUC)
    # so selection does not overfit the holdout test set.
    benchmark.sort(
        key=lambda item: (
            item["cv"]["f1_mean"],
            item["cv"]["roc_auc_mean"],
            item["test"]["f1"],
        ),
        reverse=True,
    )
    best_entry = benchmark[0]
    best_name = best_entry["name"]
    best_model = fitted_models[best_name]

    model_file = Path(model_path)
    metrics_file = Path(metrics_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model_name": best_name,
        "pipeline": best_model,
        "threshold": 0.5,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(artifact, model_file)

    metrics = {
        "best_model": best_name,
        "trained_at": artifact["trained_at"],
        "dataset": {
            **data_stats,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_ham": int((y_test == 0).sum()),
            "test_spam": int((y_test == 1).sum()),
            "deduplicated": deduplicate,
            "test_size": test_size,
            "cv_folds": cv_folds,
        },
        "best_test_metrics": best_entry["test"],
        "best_cv_metrics": best_entry["cv"],
        "models": benchmark,
        "top_terms": _extract_top_terms(best_model, limit=15),
    }
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def _print_summary(metrics: dict[str, Any]) -> None:
    ds = metrics["dataset"]
    print("=" * 68)
    print("SMS Spam Detection - Training Summary")
    print("=" * 68)
    print(
        f"Dataset : {ds['final_rows']} messages "
        f"(ham={ds['final_ham']}, spam={ds['final_spam']}, "
        f"duplicates_removed={ds['duplicates_removed']})"
    )
    print(
        f"Split   : train={ds['train_rows']} | test={ds['test_rows']} "
        f"(ham={ds['test_ham']}, spam={ds['test_spam']})"
    )
    print("-" * 68)
    print(f"{'Model':<26} {'CV F1':>9} {'Test F1':>9} {'Prec':>8} {'Recall':>8} {'Acc':>8}")
    print("-" * 68)
    for row in metrics["models"]:
        marker = "*" if row["name"] == metrics["best_model"] else " "
        cv_f1 = row["cv"]["f1_mean"]
        t = row["test"]
        print(
            f"{marker}{row['name']:<25} {cv_f1:>9.4f} {t['f1']:>9.4f} "
            f"{t['precision']:>8.4f} {t['recall']:>8.4f} {t['accuracy']:>8.4f}"
        )
    print("-" * 68)
    cm = metrics["best_test_metrics"]["confusion_matrix"]
    print(f"Winner  : {metrics['best_model']}")
    print(
        f"Test CM : TN={cm['tn']}  FP={cm['fp']}  FN={cm['fn']}  TP={cm['tp']} "
        f"(ROC-AUC={metrics['best_test_metrics']['roc_auc']:.4f})"
    )
    print(f"Saved   : {DEFAULT_MODEL_PATH}")
    print(f"Metrics : {DEFAULT_METRICS_PATH}")
    print("=" * 68)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SMS Spam Detection model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_PATH, help="Path to SMSSpamCollection file.")
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH, help="Output path for trained model.")
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS_PATH, help="Output path for metrics JSON.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout test fraction.")
    parser.add_argument("--cv-folds", type=int, default=5, help="Stratified CV folds.")
    parser.add_argument("--keep-duplicates", action="store_true", help="Do not deduplicate messages before splitting.")
    args = parser.parse_args()

    metrics = train_and_save(
        dataset_path=args.data,
        model_path=args.model_out,
        metrics_path=args.metrics_out,
        test_size=args.test_size,
        cv_folds=args.cv_folds,
        deduplicate=not args.keep_duplicates,
    )
    _print_summary(metrics)


if __name__ == "__main__":
    main()

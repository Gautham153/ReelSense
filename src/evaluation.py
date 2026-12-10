"""
Offline evaluation of ReelSense on the official MovieLens 100K split.

Protocol
--------
* ``u1.base`` (80,000 ratings) is the training set. Global genre statistics,
  every user profile and every movie average rating are fitted on it only.
* ``u1.test`` (20,000 ratings) is held out. No test rating is ever seen by the
  Bayesian model or by the CSP.
* Classification metrics answer: "can the model tell whether this user will
  like this movie?" (accuracy, precision, recall, F1, ROC-AUC, log loss,
  Brier score).
* Ranking metrics answer: "are the right movies placed at the top of the
  list?" (precision@K, recall@K, hit-rate@K, nDCG@K, catalogue coverage).

Two baselines are reported next to the model so the numbers stay honest:
a constant global like-rate predictor and a popularity ranking by Bayesian
weighted average rating.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config
from src import preprocessing
from src.bayesian_model import (
    BayesianPreferenceModel,
    UserProfile,
    brier_score,
    build_profiles_from_frame,
    log_loss,
)
from src.preprocessing import Dataset


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _safe_metric(function, *args, **kwargs) -> float | None:
    try:
        value = function(*args, **kwargs)
        return float(value) if np.isfinite(value) else None
    except ValueError:
        return None


def _ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    dcg = sum(
        1.0 / np.log2(position + 2)
        for position, movie_id in enumerate(recommended[:k])
        if movie_id in relevant
    )
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return float(dcg / ideal) if ideal > 0 else 0.0


def _ranking_metrics(
    ranked: pd.Series,
    relevant: set[int],
    k: int,
    catalog_size: int,
) -> dict[str, float]:
    top = ranked.head(k).index.tolist()
    hits = len(set(top) & relevant)
    recommended = set(top)
    return {
        "precision": hits / k,
        "recall": hits / len(relevant) if relevant else 0.0,
        "hit": 1.0 if hits else 0.0,
        "ndcg": _ndcg_at_k(top, relevant, k),
        "recommended": recommended,
        "catalog": catalog_size,
    }


@dataclass
class EvaluationResult:
    classification: dict[str, object]
    ranking: dict[str, object]
    baselines: dict[str, object]
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "ranking": self.ranking,
            "baselines": self.baselines,
            "metadata": self.metadata,
        }

    def markdown(self) -> str:
        """Human-readable summary used in the report and in AI Insights."""
        cls = self.classification
        rank = self.ranking
        base = self.baselines
        lines = [
            "## Held-out evaluation (official u1 split)",
            "",
            f"* Training ratings: {self.metadata.get('n_train'):,}",
            f"* Test ratings: {self.metadata.get('n_test'):,}",
            f"* Users evaluated: {self.metadata.get('n_users'):,}",
            f"* Catalogue size: {self.metadata.get('n_movies'):,}",
            "",
            "### Classification (does the model predict likes correctly?)",
            "",
            "| Metric | ReelSense | Prior-only | Constant baseline |",
            "|---|---|---|---|",
            f"| Accuracy | {cls['accuracy']:.4f} | {base['prior_only']['accuracy']:.4f} | {base['constant']['accuracy']:.4f} |",
            f"| Precision | {cls['precision']:.4f} | {base['prior_only']['precision']:.4f} | {base['constant']['precision']:.4f} |",
            f"| Recall | {cls['recall']:.4f} | {base['prior_only']['recall']:.4f} | {base['constant']['recall']:.4f} |",
            f"| F1 | {cls['f1']:.4f} | {base['prior_only']['f1']:.4f} | {base['constant']['f1']:.4f} |",
            f"| ROC-AUC | {_fmt(cls['roc_auc'])} | {_fmt(base['prior_only']['roc_auc'])} | n/a |",
            f"| Log loss | {cls['log_loss']:.4f} | {base['prior_only']['log_loss']:.4f} | {base['constant']['log_loss']:.4f} |",
            f"| Brier score | {cls['brier']:.4f} | {base['prior_only']['brier']:.4f} | {base['constant']['brier']:.4f} |",
            "",
            f"Positive (liked) share in the test set: {cls['positive_rate']:.3f} "
            f"({cls['n_positives']:,} of {cls['n_samples']:,} ratings).",
            "",
            "### Ranking (are good movies placed at the top?)",
            "",
            "| Metric | ReelSense | Popularity baseline |",
            "|---|---|---|",
            f"| Precision@10 | {rank['precision_at_k']:.4f} | {base['popularity']['precision_at_k']:.4f} |",
            f"| Recall@10 | {rank['recall_at_k']:.4f} | {base['popularity']['recall_at_k']:.4f} |",
            f"| Hit-rate@10 | {rank['hit_rate_at_k']:.4f} | {base['popularity']['hit_rate_at_k']:.4f} |",
            f"| nDCG@10 | {rank['ndcg_at_k']:.4f} | {base['popularity']['ndcg_at_k']:.4f} |",
            f"| Catalogue coverage@10 | {rank['coverage_at_k']:.4f} | {base['popularity']['coverage_at_k']:.4f} |",
            f"| MAP@10 | {rank['map_at_k']:.4f} | n/a |",
            "",
            "Coverage = unique movies recommended across all users / catalogue size.",
        ]
        return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def run_evaluation(
    dataset: Dataset,
    split: str = config.EVAL_SPLIT,
    k: int = config.EVAL_K,
    save: bool = True,
) -> EvaluationResult:
    """Evaluate the Bayesian engine against held-out ratings."""
    started = time.perf_counter()
    split_data = preprocessing.load_split(split)
    train, test = split_data["train"], split_data["test"]

    genres = list(config.GENRES)
    model = BayesianPreferenceModel(train, dataset.genre_matrix, genres=genres)
    global_stats = model.global_stats
    profiles = build_profiles_from_frame(
        train, dataset.genre_matrix, global_stats, quality=model.quality
    )

    catalog_ids = np.sort(dataset.movies["movie_id"].unique())
    catalog_size = len(catalog_ids)
    movie_index = dataset.movie_stats.set_index("movie_id")

    # ------------------------------------------------------------------
    # 1. Classification on the held-out rating pairs
    # ------------------------------------------------------------------
    test_profiles: dict[int, UserProfile] = {}
    y_true: list[int] = []
    y_prob_model: list[float] = []
    y_prob_prior: list[float] = []

    for user_id, group in test.groupby("user_id"):
        profile = profiles.get(int(user_id))
        if profile is None:
            continue
        test_profiles[int(user_id)] = profile
        predictions = model.predict_movies(profile, group["movie_id"].to_numpy())
        y_true.extend(group["liked"].tolist())
        y_prob_model.extend(predictions["probability"].tolist())
        y_prob_prior.extend([profile.like_rate] * len(group))

    y = np.asarray(y_true)
    p_model = np.asarray(y_prob_model)
    p_prior = np.asarray(y_prob_prior)
    threshold = 0.5
    y_pred_model = (p_model >= threshold).astype(int)
    y_pred_prior = (p_prior >= threshold).astype(int)

    classification = {
        "n_samples": int(len(y)),
        "n_positives": int(y.sum()),
        "positive_rate": float(y.mean()),
        "accuracy": float(accuracy_score(y, y_pred_model)),
        "precision": float(precision_score(y, y_pred_model, zero_division=0)),
        "recall": float(recall_score(y, y_pred_model, zero_division=0)),
        "f1": float(f1_score(y, y_pred_model, zero_division=0)),
        "roc_auc": _safe_metric(roc_auc_score, y, p_model),
        "average_precision": _safe_metric(average_precision_score, y, p_model),
        "log_loss": log_loss(y, p_model),
        "brier": brier_score(y, p_model),
        "threshold": threshold,
        "mean_probability": float(p_model.mean()),
        "n_users_evaluated": int(len(test_profiles)),
    }

    # Constant predictor: always output the training like rate.
    constant_probability = np.full_like(p_model, global_stats.prior_like_rate)
    baselines: dict[str, object] = {
        "constant": {
            "accuracy": float(accuracy_score(y, (constant_probability >= threshold).astype(int))),
            "precision": float(
                precision_score(y, (constant_probability >= threshold).astype(int), zero_division=0)
            ),
            "recall": float(
                recall_score(y, (constant_probability >= threshold).astype(int), zero_division=0)
            ),
            "f1": float(
                f1_score(y, (constant_probability >= threshold).astype(int), zero_division=0)
            ),
            "log_loss": log_loss(y, constant_probability),
            "brier": brier_score(y, constant_probability),
            "roc_auc": None,
        },
        "prior_only": {
            "accuracy": float(accuracy_score(y, y_pred_prior)),
            "precision": float(precision_score(y, y_pred_prior, zero_division=0)),
            "recall": float(recall_score(y, y_pred_prior, zero_division=0)),
            "f1": float(f1_score(y, y_pred_prior, zero_division=0)),
            "roc_auc": _safe_metric(roc_auc_score, y, p_prior),
            "log_loss": log_loss(y, p_prior),
            "brier": brier_score(y, p_prior),
        },
    }

    # ------------------------------------------------------------------
    # 2. Top-K ranking against held-out likes
    # ------------------------------------------------------------------
    training_movie_stats = preprocessing.build_movie_stats(train, dataset.movies)
    popularity_rank = (
        training_movie_stats[training_movie_stats["num_ratings"] > 0]
        .sort_values("bayes_avg_rating", ascending=False)
        .set_index("movie_id")["bayes_avg_rating"]
    )

    precision_scores: list[float] = []
    recall_scores: list[float] = []
    hit_scores: list[float] = []
    ndcg_scores: list[float] = []
    avg_precision_scores: list[float] = []
    base_precision: list[float] = []
    base_recall: list[float] = []
    base_hit: list[float] = []
    base_ndcg: list[float] = []
    recommended_model: set[int] = set()
    recommended_base: set[int] = set()

    for user_id, profile in test_profiles.items():
        user_test = test[test["user_id"] == user_id]
        relevant = set(
            user_test.loc[user_test["rating"] >= config.LIKE_THRESHOLD, "movie_id"].astype(int)
        )
        if not relevant:
            continue
        seen = profile.watched
        candidates = np.array([m for m in catalog_ids if m not in seen])
        if len(candidates) == 0:
            continue

        scored = model.predict_movies(profile, candidates)
        ranked = pd.Series(scored["probability"].to_numpy(), index=scored["movie_id"].to_numpy())
        ranked = ranked.sort_values(ascending=False)

        top = ranked.head(k)
        hits = len(set(top.index) & relevant)
        precision_scores.append(hits / k)
        recall_scores.append(hits / len(relevant))
        hit_scores.append(1.0 if hits else 0.0)
        ndcg_scores.append(_ndcg_at_k(top.index.tolist(), relevant, k))
        recommended_model |= set(top.index.tolist())

        # MAP@k: precision at each relevant rank, averaged over relevant items.
        running_hits = 0
        precisions: list[float] = []
        for position, movie_id in enumerate(top.index.tolist(), start=1):
            if movie_id in relevant:
                running_hits += 1
                precisions.append(running_hits / position)
        avg_precision_scores.append(sum(precisions) / min(len(relevant), k) if precisions else 0.0)

        base_ranked = popularity_rank[popularity_rank.index.isin(candidates)]
        base_top = base_ranked.head(k)
        base_hits = len(set(base_top.index) & relevant)
        base_precision.append(base_hits / k)
        base_recall.append(base_hits / len(relevant))
        base_hit.append(1.0 if base_hits else 0.0)
        base_ndcg.append(_ndcg_at_k(base_top.index.tolist(), relevant, k))
        recommended_base |= set(base_top.index.tolist())

    ranking = {
        "k": k,
        "precision_at_k": float(np.mean(precision_scores)) if precision_scores else 0.0,
        "recall_at_k": float(np.mean(recall_scores)) if recall_scores else 0.0,
        "hit_rate_at_k": float(np.mean(hit_scores)) if hit_scores else 0.0,
        "ndcg_at_k": float(np.mean(ndcg_scores)) if ndcg_scores else 0.0,
        "map_at_k": float(np.mean(avg_precision_scores)) if avg_precision_scores else 0.0,
        "coverage_at_k": len(recommended_model) / catalog_size,
        "n_users_ranked": len(precision_scores),
        "distinct_movies_recommended": len(recommended_model),
    }
    baselines["popularity"] = {
        "precision_at_k": float(np.mean(base_precision)) if base_precision else 0.0,
        "recall_at_k": float(np.mean(base_recall)) if base_recall else 0.0,
        "hit_rate_at_k": float(np.mean(base_hit)) if base_hit else 0.0,
        "ndcg_at_k": float(np.mean(base_ndcg)) if base_ndcg else 0.0,
        "coverage_at_k": len(recommended_base) / catalog_size,
    }

    metadata = {
        "split": split,
        "k": k,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_users": int(len(test_profiles)),
        "n_movies": int(catalog_size),
        "like_threshold": config.LIKE_THRESHOLD,
        "global_like_rate_train": global_stats.prior_like_rate,
        "user_prior_strength": config.USER_PRIOR_STRENGTH,
        "global_smoothing": config.GLOBAL_SMOOTHING,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "dataset": config.DATASET_NAME,
        "note": (
            "Metrics are computed on the official GroupLens u1 split. "
            "Profiles, genre statistics and movie averages are fitted on u1.base only."
        ),
    }

    result = EvaluationResult(classification, ranking, baselines, metadata)
    if save:
        write_reports(result)
    return result


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def write_reports(result: EvaluationResult, directory: Path = config.REPORTS_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.json").write_text(
        json.dumps(result.to_dict(), indent=2), encoding="utf-8"
    )
    (directory / "evaluation_report.md").write_text(result.markdown(), encoding="utf-8")


def load_metrics(path: Path = config.REPORTS_DIR / "metrics.json") -> dict[str, object] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


if __name__ == "__main__":  # pragma: no cover - manual run helper
    from src.preprocessing import build_dataset

    print("Loading data ...")
    data = build_dataset()
    print("Evaluating on the official u1 split ...")
    evaluation = run_evaluation(data)
    print(evaluation.markdown())

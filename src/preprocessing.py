"""
Cleaning and feature engineering for MovieLens 100K.

Design decisions (also documented in README.md and the project report):

* Ratings are validated to the legal 1-5 integer scale. Rows with malformed
  user/movie/rating values are dropped and counted, never silently kept.
* Exact duplicate (user_id, movie_id) pairs keep their most recent timestamp,
  because a re-rating supersedes the earlier opinion.
* Movie titles keep their ``(YYYY)`` suffix for display; the year is extracted
  into its own numeric column and movies without a year receive NaN rather
  than a fabricated value.
* Genre flags are integers in the raw file; they are converted to a list of
  genre names for display *and* kept as a binary matrix for the Bayesian model.
* ``liked`` is the binary target used by the Bayesian classifier:
  rating >= 4 is a positive preference (documented in config.LIKE_THRESHOLD).
* A Bayesian (IMDb-style) weighted average is computed for movie quality so
  that a movie with 3 ratings does not outrank a classic with 300.
* Training statistics are always computed from the training split only; the
  test split is never used to fit global or user-level parameters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src import data_loader

TITLE_YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def clean_ratings(ratings: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Validate rating records and return the cleaned frame plus a report."""
    report = {
        "rows_in": int(len(ratings)),
        "missing_values_dropped": 0,
        "invalid_scale_dropped": 0,
        "duplicates_removed": 0,
    }
    frame = ratings.copy()

    before = len(frame)
    frame = frame.dropna(subset=["user_id", "movie_id", "rating"])
    report["missing_values_dropped"] = before - len(frame)

    before = len(frame)
    frame = frame[frame["rating"].between(1, 5)]
    report["invalid_scale_dropped"] = before - len(frame)

    before = len(frame)
    if "timestamp" in frame.columns:
        frame = frame.sort_values(["user_id", "movie_id", "timestamp"])
    frame = frame.drop_duplicates(subset=["user_id", "movie_id"], keep="last")
    report["duplicates_removed"] = before - len(frame)

    frame["user_id"] = frame["user_id"].astype("int32")
    frame["movie_id"] = frame["movie_id"].astype("int32")
    frame["rating"] = frame["rating"].astype("int8")
    frame = frame.reset_index(drop=True)
    report["rows_out"] = int(len(frame))
    return frame, report


def transform_ratings(ratings: pd.DataFrame, threshold: int = config.LIKE_THRESHOLD) -> pd.DataFrame:
    """Add the binary ``liked`` target and a centred rating column."""
    frame = ratings.copy()
    frame["liked"] = (frame["rating"] >= threshold).astype("int8")
    frame["rating_centered"] = (frame["rating"] - 3.0).astype("float32")
    return frame


def clean_movies(movies: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Parse titles/year/genres and de-duplicate movie ids."""
    report = {"rows_in": int(len(movies)), "duplicates_removed": 0, "missing_year": 0}
    frame = movies.copy()

    before = len(frame)
    frame = frame.dropna(subset=["movie_id"]).drop_duplicates(subset=["movie_id"], keep="first")
    report["duplicates_removed"] = before - len(frame)

    frame["title"] = frame["title"].astype(str).str.strip()
    frame["year"] = frame["title"].apply(_extract_year)
    report["missing_year"] = int(frame["year"].isna().sum())

    genre_matrix = frame[config.GENRE_COLUMNS].astype("int8").to_numpy()
    genre_lists = [
        [genre for genre, flag in zip(config.GENRE_COLUMNS, row) if flag == 1]
        for row in genre_matrix
    ]
    frame["genres"] = genre_lists
    frame["genre_names"] = [" | ".join(genres) if genres else "Unknown" for genres in genre_lists]
    frame["n_genres"] = frame["genres"].apply(len).astype("int16")
    frame["has_known_genre"] = frame["genres"].apply(
        lambda genres: any(g != "unknown" for g in genres)
    )

    frame["movie_id"] = frame["movie_id"].astype("int32")
    frame["year"] = frame["year"].astype("float64")
    return frame.reset_index(drop=True), report


def _extract_year(title: str) -> float:
    match = TITLE_YEAR_PATTERN.search(title)
    return float(match.group(1)) if match else np.nan


def display_title(title: str) -> str:
    """Strip the trailing ``(YYYY)`` so the UI can show the year separately."""
    return TITLE_YEAR_PATTERN.sub("", str(title)).strip()


# ---------------------------------------------------------------------------
# Aggregations
# ---------------------------------------------------------------------------
def build_movie_stats(ratings: pd.DataFrame, movies: pd.DataFrame, prior_count: int = 25) -> pd.DataFrame:
    """Movie-level aggregates: mean, count, like-rate and weighted rating."""
    aggregates = (
        ratings.groupby("movie_id")
        .agg(
            avg_rating=("rating", "mean"),
            num_ratings=("rating", "size"),
            rating_std=("rating", "std"),
            like_rate=("rating", lambda s: float((s >= config.LIKE_THRESHOLD).mean())),
        )
        .reset_index()
    )
    global_mean = float(ratings["rating"].mean())
    aggregates["bayes_avg_rating"] = (
        aggregates["num_ratings"] * aggregates["avg_rating"] + prior_count * global_mean
    ) / (aggregates["num_ratings"] + prior_count)
    aggregates["avg_rating"] = aggregates["avg_rating"].round(4)
    aggregates["bayes_avg_rating"] = aggregates["bayes_avg_rating"].round(4)
    aggregates["rating_std"] = aggregates["rating_std"].fillna(0.0).round(4)

    stats = movies.merge(aggregates, on="movie_id", how="left")
    stats["num_ratings"] = stats["num_ratings"].fillna(0).astype("int32")
    stats["avg_rating"] = stats["avg_rating"].fillna(global_mean)
    stats["bayes_avg_rating"] = stats["bayes_avg_rating"].fillna(global_mean)
    stats["like_rate"] = stats["like_rate"].fillna(float(ratings["liked"].mean()) if "liked" in ratings else global_mean / 5)
    stats["rating_std"] = stats["rating_std"].fillna(0.0)
    stats["global_mean_rating"] = global_mean
    return stats


def build_user_stats(ratings: pd.DataFrame) -> pd.DataFrame:
    """User-level aggregates used for EDA and for the Bayesian prior."""
    stats = (
        ratings.groupby("user_id")
        .agg(
            num_ratings=("rating", "size"),
            avg_rating=("rating", "mean"),
            like_rate=("rating", lambda s: float((s >= config.LIKE_THRESHOLD).mean())),
            rating_std=("rating", "std"),
        )
        .reset_index()
    )
    stats["rating_std"] = stats["rating_std"].fillna(0.0)
    stats["avg_rating"] = stats["avg_rating"].round(4)
    stats["like_rate"] = stats["like_rate"].round(4)
    return stats


def build_genre_matrix(movies: pd.DataFrame) -> pd.DataFrame:
    """Binary movie x genre matrix used as the Bernoulli Naive Bayes features."""
    matrix = movies[["movie_id", *config.GENRE_COLUMNS]].copy()
    return matrix.set_index("movie_id")


def build_genre_stats(ratings: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """Per-genre statistics computed from real rating events (not movie counts)."""
    exploded = ratings.merge(movies[["movie_id", "genres"]], on="movie_id", how="left")
    exploded = exploded.explode("genres")
    exploded = exploded[exploded["genres"].notna() & (exploded["genres"] != "unknown")]

    stats = (
        exploded.groupby("genres")
        .agg(
            num_ratings=("rating", "size"),
            avg_rating=("rating", "mean"),
            like_rate=("liked", "mean"),
            unique_movies=("movie_id", "nunique"),
            unique_users=("user_id", "nunique"),
        )
        .reset_index()
        .rename(columns={"genres": "genre"})
        .sort_values("num_ratings", ascending=False)
    )
    stats["avg_rating"] = stats["avg_rating"].round(3)
    stats["like_rate"] = stats["like_rate"].round(3)
    return stats.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Dataset container
# ---------------------------------------------------------------------------
@dataclass
class Dataset:
    """Everything the application needs, built once and reused."""

    ratings: pd.DataFrame
    movies: pd.DataFrame
    users: pd.DataFrame
    movie_stats: pd.DataFrame
    user_stats: pd.DataFrame
    genre_stats: pd.DataFrame
    genre_matrix: pd.DataFrame
    global_mean_rating: float
    global_like_rate: float
    cleaning_report: dict[str, object] = field(default_factory=dict)
    source: str = config.DATASET_NAME

    @property
    def genre_columns(self) -> list[str]:
        return list(config.GENRE_COLUMNS)

    @property
    def liked_ratings(self) -> pd.DataFrame:
        return self.ratings[self.ratings["liked"] == 1]

    def movie_lookup(self) -> pd.DataFrame:
        """Indexable movie table enriched with aggregated statistics."""
        return self.movie_stats.set_index("movie_id", drop=False)


def build_dataset(raw_dir: Path | None = None) -> Dataset:
    """Run the whole pipeline: load -> clean -> transform -> aggregate."""
    raw_dir = raw_dir or data_loader.ensure_dataset()
    raw_ratings = data_loader.read_ratings(raw_dir=raw_dir)
    raw_movies = data_loader.read_movies(raw_dir=raw_dir)
    raw_users = data_loader.read_users(raw_dir=raw_dir)

    ratings, ratings_report = clean_ratings(raw_ratings)
    movies, movies_report = clean_movies(raw_movies)
    ratings = transform_ratings(ratings)

    known_movies = set(movies["movie_id"])
    orphan = ratings[~ratings["movie_id"].isin(known_movies)]
    if not orphan.empty:
        ratings = ratings[ratings["movie_id"].isin(known_movies)].reset_index(drop=True)

    movie_stats = build_movie_stats(ratings, movies)
    user_stats = build_user_stats(ratings)
    genre_stats = build_genre_stats(ratings, movies)
    genre_matrix = build_genre_matrix(movies)

    cleaning_report = {
        "ratings": ratings_report,
        "movies": movies_report,
        "orphan_ratings_dropped": int(len(orphan)),
        "users": int(len(user_stats)),
        "global_mean_rating": round(float(ratings["rating"].mean()), 4),
        "global_like_rate": round(float(ratings["liked"].mean()), 4),
    }

    return Dataset(
        ratings=ratings,
        movies=movies,
        users=raw_users,
        movie_stats=movie_stats,
        user_stats=user_stats,
        genre_stats=genre_stats,
        genre_matrix=genre_matrix,
        global_mean_rating=float(ratings["rating"].mean()),
        global_like_rate=float(ratings["liked"].mean()),
        cleaning_report=cleaning_report,
    )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
PROCESSED_FILES = {
    "ratings": "ratings_clean.parquet",
    "movies": "movies_clean.parquet",
    "movie_stats": "movie_stats.parquet",
    "user_stats": "user_stats.parquet",
    "genre_stats": "genre_stats.parquet",
}


def save_processed(dataset: Dataset, destination: Path = config.PROCESSED_DIR) -> list[Path]:
    """Persist the clean reusable datasets (parquet, CSV fallback)."""
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    tables = {
        "ratings": dataset.ratings,
        "movies": dataset.movies.drop(columns=["genres"]),
        "movie_stats": dataset.movie_stats.drop(columns=["genres"]),
        "user_stats": dataset.user_stats,
        "genre_stats": dataset.genre_stats,
    }
    for key, frame in tables.items():
        target = destination / PROCESSED_FILES[key]
        try:
            frame.to_parquet(target, index=False)
        except Exception:  # pyarrow missing or unsupported dtype
            target = target.with_suffix(".csv")
            frame.to_csv(target, index=False)
        written.append(target)
    return written


def load_split(split: str = config.EVAL_SPLIT, raw_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Load an official split and apply the shared cleaning/transform steps."""
    raw = data_loader.read_split(split, raw_dir=raw_dir)
    cleaned = {}
    for name, frame in raw.items():
        frame, _ = clean_ratings(frame)
        cleaned[name] = transform_ratings(frame)
    return cleaned

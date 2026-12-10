"""
ReelSense recommendation pipeline: Bayesian ranking + CSP selection.

Workflow
--------
1. The Bayesian preference model scores every eligible movie with a posterior
   probability P(like | user, movie).
2. The CSP receives the full catalogue as its domain and removes every movie
   that violates a hard constraint (genres, year range, rating, watched list).
3. Backtracking assigns distinct movies to the recommendation slots while
   respecting genre caps / diversity, preferring the highest probabilities.
4. The assigned slots are returned with their probability, the constraint
   status and a plain-language justification.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config
from src import csp_solver
from src.bayesian_model import (
    BayesianPreferenceModel,
    Prediction,
    UserProfile,
    sigmoid,
)
from src.csp_solver import CSPResult, MovieCSPPreferences, SearchStats
from src.preprocessing import Dataset, display_title


# ---------------------------------------------------------------------------
# Preferences
# ---------------------------------------------------------------------------
@dataclass
class RecommendationPreferences:
    """Everything the viewer can configure."""

    favorite_genres: list[str] = field(default_factory=list)
    disliked_genres: list[str] = field(default_factory=list)
    min_rating: float = 3.2
    min_year: int = 1922
    max_year: int = 1998
    n_recommendations: int = config.DEFAULT_N_RECOMMENDATIONS
    watched_movie_ids: set[int] = field(default_factory=set)
    max_per_genre: int | None = None
    min_genre_diversity: int | None = None
    min_num_ratings: int = 0
    enforce_ranking_order: bool = True

    def to_csp_preferences(self) -> MovieCSPPreferences:
        return MovieCSPPreferences(
            favorite_genres=list(self.favorite_genres),
            disliked_genres=list(self.disliked_genres),
            min_rating=float(self.min_rating),
            min_year=int(self.min_year),
            max_year=int(self.max_year),
            n_recommendations=int(self.n_recommendations),
            watched_movie_ids=set(self.watched_movie_ids),
            max_per_genre=self.max_per_genre,
            min_genre_diversity=self.min_genre_diversity,
            min_num_ratings=int(self.min_num_ratings),
            enforce_ranking_order=bool(self.enforce_ranking_order),
        )

    def validate(self, dataset: Dataset) -> tuple[list[str], list[str]]:
        """Return (errors, warnings) for the current configuration."""
        errors: list[str] = []
        warnings: list[str] = []

        unknown = [
            genre
            for genre in list(self.favorite_genres) + list(self.disliked_genres)
            if genre not in config.GENRES
        ]
        if unknown:
            errors.append(f"Unknown genre(s): {', '.join(sorted(set(unknown)))}")

        overlap = set(self.favorite_genres) & set(self.disliked_genres)
        if overlap:
            errors.append(
                f"A genre cannot be both favourite and disliked: {', '.join(sorted(overlap))}"
            )

        catalogue_min = int(np.nanmin(dataset.movies["year"]))
        catalogue_max = int(np.nanmax(dataset.movies["year"]))
        if not 1900 <= self.min_year <= 2100 or not 1900 <= self.max_year <= 2100:
            errors.append("Release years must be between 1900 and 2100.")
        if self.min_year > self.max_year:
            errors.append("Minimum release year cannot be greater than the maximum year.")
        if self.min_year < catalogue_min or self.max_year > catalogue_max:
            warnings.append(
                f"The catalogue contains movies from {catalogue_min} to {catalogue_max}."
            )

        if not 1.0 <= float(self.min_rating) <= 5.0:
            errors.append("Minimum average rating must be between 1 and 5.")
        if not config.MIN_N_RECOMMENDATIONS <= int(self.n_recommendations) <= config.MAX_N_RECOMMENDATIONS:
            errors.append(
                f"Number of recommendations must be between {config.MIN_N_RECOMMENDATIONS} "
                f"and {config.MAX_N_RECOMMENDATIONS}."
            )
        if self.max_per_genre is not None and int(self.max_per_genre) < 1:
            errors.append("The per-genre cap must be at least 1.")
        if self.min_genre_diversity is not None and int(self.min_genre_diversity) < 0:
            errors.append("Minimum genre diversity cannot be negative.")
        if (
            self.min_genre_diversity is not None
            and int(self.min_genre_diversity) > int(self.n_recommendations)
        ):
            errors.append("Minimum distinct genres cannot exceed the number of recommendations.")

        if not self.favorite_genres:
            warnings.append(
                "No favourite genre selected: the CSP will not restrict genres, so results "
                "follow the user's overall taste."
            )
        if self.min_rating >= 4.5:
            warnings.append("A minimum rating of 4.5 or more leaves very few movies eligible.")
        return errors, warnings


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass
class Recommendation:
    slot: int
    movie_id: int
    title: str
    year: float
    genres: list[str]
    avg_rating: float
    bayes_rating: float
    num_ratings: int
    probability: float
    log_odds: float
    prior_probability: float
    reason: str
    evidence: list[tuple[str, float]]
    constraint_status: str = "All hard constraints satisfied"

    @property
    def genre_text(self) -> str:
        return " · ".join(self.genres) if self.genres else "Unclassified"

    @property
    def percent(self) -> float:
        return 100 * self.probability


@dataclass
class RecommendationResult:
    recommendations: list[Recommendation]
    profile: UserProfile
    preferences: RecommendationPreferences
    csp: CSPResult
    funnel: list[csp_solver.FilterStep]
    pool_size: int
    eligible_size: int
    eliminated_by_constraint: dict[str, int]
    all_probabilities: pd.Series
    message: str = ""

    @property
    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Slot": rec.slot,
                    "movie_id": rec.movie_id,
                    "Title": rec.title,
                    "Year": None if np.isnan(rec.year) else int(rec.year),
                    "Genres": rec.genre_text,
                    "Avg rating": round(rec.avg_rating, 2),
                    "Ratings": rec.num_ratings,
                    "P(like)": rec.probability,
                    "Confidence": f"{rec.percent:.1f}%",
                    "Reason": rec.reason,
                }
                for rec in self.recommendations
            ]
        )

    @property
    def empty(self) -> bool:
        return not self.recommendations


# ---------------------------------------------------------------------------
# Recommender
# ---------------------------------------------------------------------------
class ReelSenseRecommender:
    """Connects the Bayesian model and the CSP into one recommendation flow."""

    def __init__(
        self,
        dataset: Dataset,
        training_ratings: pd.DataFrame | None = None,
        movie_stats: pd.DataFrame | None = None,
    ) -> None:
        self.dataset = dataset
        self.training_ratings = (
            dataset.ratings if training_ratings is None else training_ratings
        )
        self.movie_stats = dataset.movie_stats if movie_stats is None else movie_stats
        self.model = BayesianPreferenceModel(
            self.training_ratings, dataset.genre_matrix
        )
        self.catalog = self.movie_stats[self.movie_stats["num_ratings"] > 0].copy()
        self.catalog = self.catalog.sort_values("movie_id").reset_index(drop=True)
        self._catalog_lookup = self.catalog.set_index("movie_id", drop=False)
        self._prob_cache: dict[tuple, pd.Series] = {}

    # -- profiles ---------------------------------------------------------
    def profile_for_user(self, user_id: int) -> UserProfile:
        return self.model.profile_for_user(int(user_id))

    def profile_from_preferences(
        self,
        favorite_genres: list[str],
        disliked_genres: list[str] | None = None,
        label: str = "New viewer",
    ) -> UserProfile:
        return self.model.profile_from_preferences(
            favorite_genres, disliked_genres or [], label=label
        )

    def default_preferences(self) -> RecommendationPreferences:
        return RecommendationPreferences(
            min_year=int(np.nanmin(self.dataset.movies["year"])),
            max_year=int(np.nanmax(self.dataset.movies["year"])),
            n_recommendations=config.DEFAULT_N_RECOMMENDATIONS,
        )

    # -- probabilities ----------------------------------------------------
    def probabilities(self, profile: UserProfile) -> pd.Series:
        """Bayesian P(like) for every catalogue movie (cached per profile)."""
        key = (
            profile.label,
            profile.user_id,
            profile.n_ratings,
            round(profile.like_rate, 6),
            tuple(np.round(profile.theta_pos, 6)),
        )
        if key not in self._prob_cache:
            frame = self.model.predict_movies(profile, self.catalog["movie_id"].to_numpy())
            self._prob_cache[key] = pd.Series(
                frame["probability"].to_numpy(), index=frame["movie_id"].to_numpy()
            )
        return self._prob_cache[key]

    # -- recommendation ---------------------------------------------------
    def recommend(
        self, profile: UserProfile, preferences: RecommendationPreferences
    ) -> RecommendationResult:
        probabilities = self.probabilities(profile)
        csp_prefs = preferences.to_csp_preferences()
        csp_result = csp_solver.solve_recommendations(
            self.catalog, csp_prefs, probabilities.to_dict()
        )
        stats = csp_result.stats

        recommendations: list[Recommendation] = []
        for slot in sorted(csp_result.assignment):
            movie_id = int(csp_result.assignment[slot])
            row = self._catalog_lookup.loc[movie_id]
            prediction = self.model.predict_movie(profile, movie_id)
            recommendations.append(
                self._build_recommendation(
                    slot + 1, row, prediction, profile, preferences
                )
            )

        recommendations.sort(key=lambda rec: (-rec.probability, rec.title))
        for index, rec in enumerate(recommendations, start=1):
            rec.slot = index

        return RecommendationResult(
            recommendations=recommendations,
            profile=profile,
            preferences=preferences,
            csp=csp_result,
            funnel=stats.funnel(),
            pool_size=stats.initial_domain_size,
            eligible_size=stats.filtered_domain_size,
            eliminated_by_constraint=dict(stats.eliminated_by_constraint),
            all_probabilities=probabilities,
            message=csp_result.message,
        )

    def _build_recommendation(
        self,
        slot: int,
        row: pd.Series,
        prediction: Prediction,
        profile: UserProfile,
        preferences: RecommendationPreferences,
    ) -> Recommendation:
        genres = list(row["genres"]) if isinstance(row["genres"], list) else []
        evidence = self._evidence(prediction, profile, genres)
        reason = self._reason(row, prediction, profile, preferences, genres)
        return Recommendation(
            slot=slot,
            movie_id=int(row["movie_id"]),
            title=display_title(row["title"]),
            year=float(row["year"]) if not pd.isna(row["year"]) else float("nan"),
            genres=[g for g in genres if g != "unknown"],
            avg_rating=float(row["avg_rating"]),
            bayes_rating=float(row["bayes_avg_rating"]),
            num_ratings=int(row["num_ratings"]),
            probability=float(prediction.probability),
            log_odds=float(prediction.log_odds),
            prior_probability=float(sigmoid(prediction.prior_log_odds)),
            reason=reason,
            evidence=evidence,
        )

    # -- explanations -----------------------------------------------------
    def _evidence(
        self, prediction: Prediction, profile: UserProfile, genres: list[str]
    ) -> list[tuple[str, float]]:
        pairs: list[tuple[str, float]] = []
        for index, genre in enumerate(self.model.genres):
            if genre in genres:
                pairs.append((genre, float(prediction.genre_contributions[index])))
        pairs.sort(key=lambda item: -item[1])
        return pairs[:3]

    def _reason(
        self,
        row: pd.Series,
        prediction: Prediction,
        profile: UserProfile,
        preferences: RecommendationPreferences,
        genres: list[str],
    ) -> str:
        top = self._evidence(prediction, profile, genres)
        if top:
            genre_phrase = " and ".join(
                f"{genre} (+{value:.2f} log-odds)" for genre, value in top[:2]
            )
            evidence = f"Genres supporting this pick: {genre_phrase}."
        else:
            evidence = "The film has no catalogued genre, so the user prior dominates."

        watched_phrase = (
            "not in your watched list"
            if preferences.watched_movie_ids
            else "not excluded by your filters"
        )
        year = "unknown year" if pd.isna(row["year"]) else f"released {int(row['year'])}"
        return (
            f"{evidence} Its average rating of {row['avg_rating']:.2f} from "
            f"{int(row['num_ratings'])} viewers clears your {preferences.min_rating:.2f} minimum, "
            f"it is {year} ({preferences.min_year}-{preferences.max_year}), and it is "
            f"{watched_phrase}. Estimated P(like) = {prediction.probability:.3f}."
        )

    # -- catalogue helpers ------------------------------------------------
    def trending(self, n: int = 12, min_ratings: int = config.TRENDING_MIN_RATINGS) -> pd.DataFrame:
        pool = self.movie_stats[self.movie_stats["num_ratings"] >= min_ratings]
        return pool.sort_values(
            ["bayes_avg_rating", "num_ratings"], ascending=False
        ).head(n)

    def popular_in_genre(self, genre: str, n: int = 8, min_ratings: int = 50) -> pd.DataFrame:
        if genre not in config.GENRES:
            return self.movie_stats.head(0)
        mask = self.movie_stats["genres"].apply(lambda gs: genre in gs)
        pool = self.movie_stats[mask & (self.movie_stats["num_ratings"] >= min_ratings)]
        return pool.sort_values("bayes_avg_rating", ascending=False).head(n)

    def movie_row(self, movie_id: int) -> pd.Series:
        if movie_id in self._catalog_lookup.index:
            return self._catalog_lookup.loc[movie_id]
        return self.movie_stats.set_index("movie_id").loc[movie_id]

    def explain(self, profile: UserProfile, movie_id: int) -> dict[str, object]:
        return self.model.explain(profile, self.movie_row(movie_id))

    def profile_genre_table(self, profile: UserProfile) -> pd.DataFrame:
        return profile.genre_table()

    def user_options(self) -> list[int]:
        return self.model.available_users()


# ---------------------------------------------------------------------------
# Baseline comparisons used by the evaluation module and the UI
# ---------------------------------------------------------------------------
def popularity_baseline(dataset: Dataset, movie_stats: pd.DataFrame | None = None) -> pd.Series:
    """Rank movies by Bayesian weighted average rating (no personalisation)."""
    stats = dataset.movie_stats if movie_stats is None else movie_stats
    return stats.set_index("movie_id")["bayes_avg_rating"]

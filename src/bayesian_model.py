"""
Personalised Bayesian preference prediction for ReelSense.

Model
-----
For a user ``u`` and a movie ``m`` we want ``P(like | u, m)`` where
``like = 1`` means the user would rate the movie 4 or 5 stars.

Each movie is represented by a binary genre vector ``x = (x_1..x_G)``
(``x_g = 1`` if the movie belongs to genre ``g``). Bernoulli Naive Bayes
(conditional independence of genres given the class) gives

    P(x | like)  = prod_g  theta_{g|+}^{x_g} (1 - theta_{g|+})^{1-x_g}
    P(x | dislike)= prod_g  theta_{g|-}^{x_g} (1 - theta_{g|-})^{1-x_g}

so the posterior log-odds are

    logit P(like | x) = logit(pi_u)
                        + sum_g x_g  log(theta_{g|+}/theta_{g|-})
                        + sum_g (1-x_g) log((1-theta_{g|+})/(1-theta_{g|-}))

where ``pi_u = P(like)`` is the user's prior like-rate. The per-user
class-conditional genre probabilities ``theta_{g|+}`` and ``theta_{g|-}`` are
estimated with a Beta-Binomial (equivalent to Laplace/Bayesian) smoother that
shrinks a sparse user's counts towards the global population:

    theta_{g|y}(u) = (n_{u,g,y} + m * theta_{g|y}^{global}) / (n_{u,y} + m)

``n_{u,g,y`` is the number of movies of class ``y`` that user ``u`` rated that
carry genre ``g``, ``n_{u,y}`` is the number of movies of class ``y`` the user
rated, and ``m`` is the prior strength (pseudo-observations). Global
probabilities themselves use Laplace smoothing, so zero probabilities never
occur. The prior like-rate is smoothed the same way:

    pi_u = (n_likes + k * pi_global) / (n_u + k)

Users with no history (cold start) receive a profile built from the genres they
explicitly select: the selections are injected as pseudo rating events, which
then go through exactly the same Beta-Binomial smoothing. ``P(like)`` is always
a real posterior probability produced by this calculation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config
from src.preprocessing import Dataset

THETA_FLOOR = 1e-6  # keeps log() finite even in pathological cases
COLD_START_BASE_EVENTS = 12.0


def _clip(probability: np.ndarray | float) -> np.ndarray:
    return np.clip(probability, THETA_FLOOR, 1.0 - THETA_FLOOR)


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable logistic function (no overflow for |x| >> 0)."""
    values = np.asarray(x, dtype=float)
    positive = values >= 0
    # Only evaluate each exponential on the branch where it cannot overflow.
    result = np.empty_like(values, dtype=float)
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_x = np.exp(values[~positive])
    result[~positive] = exp_x / (1.0 + exp_x)
    return float(result) if np.ndim(result) == 0 else result


def logit(p: np.ndarray | float) -> np.ndarray | float:
    """Inverse of :func:`sigmoid`, scalar or vectorised."""
    clipped = np.clip(np.asarray(p, dtype=float), THETA_FLOOR, 1 - THETA_FLOOR)
    result = np.log(clipped / (1 - clipped))
    return float(result) if np.ndim(result) == 0 else result


# ---------------------------------------------------------------------------
# Global statistics
# ---------------------------------------------------------------------------
@dataclass
class GlobalGenreStatistics:
    """Population-level genre statistics learned from training ratings only."""

    genres: list[str]
    theta_pos: np.ndarray
    theta_neg: np.ndarray
    genre_like_rate: np.ndarray
    prior_like_rate: float
    n_events: int
    n_likes: int
    quality_mu_pos: float
    quality_mu_neg: float
    quality_sigma_pos: float
    quality_sigma_neg: float
    quality_mean: float
    reach_mu_pos: float
    reach_mu_neg: float
    reach_sigma_pos: float
    reach_sigma_neg: float
    reach_mean: float

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "genre": self.genres,
                "P(genre | like)": self.theta_pos.round(4),
                "P(genre | dislike)": self.theta_neg.round(4),
                "P(like | genre)": self.genre_like_rate.round(4),
            }
        )


QUALITY_PRIOR_COUNT = 25
QUALITY_SIGMA_FLOOR = 0.25
QUALITY_STRENGTH = 10.0
REACH_STRENGTH = 10.0
REACH_SIGMA_FLOOR = 0.20


def compute_movie_quality(training_ratings: pd.DataFrame) -> pd.Series:
    """Bayesian weighted mean rating per movie, fitted on the training data.

    A movie with a single 5-star rating should not carry the same weight as a
    classic with 300 ratings, so the mean is shrunk towards the training mean.
    """
    stats = training_ratings.groupby("movie_id")["rating"].agg(["mean", "size"])
    global_mean = float(training_ratings["rating"].mean())
    quality = (stats["size"] * stats["mean"] + QUALITY_PRIOR_COUNT * global_mean) / (
        stats["size"] + QUALITY_PRIOR_COUNT
    )
    quality.name = "quality"
    return quality


def compute_movie_reach(training_ratings: pd.DataFrame) -> pd.Series:
    """Audience reach of each movie: log(1 + number of ratings).

    Treating reach as a Gaussian feature lets the Naive Bayes posterior use the
    fact that widely rated films are, on average, more likely to be watched and
    liked. It is a likelihood estimated from data, not a hand-tuned weight.
    """
    counts = training_ratings.groupby("movie_id")["rating"].size()
    reach = np.log1p(counts.astype(float))
    reach.name = "reach"
    return reach


def compute_global_statistics(
    training_ratings: pd.DataFrame,
    genre_matrix: pd.DataFrame,
    genres: list[str] | None = None,
    smoothing: float = config.GLOBAL_SMOOTHING,
    movie_quality: pd.Series | None = None,
) -> GlobalGenreStatistics:
    """Estimate P(genre | like), P(genre | dislike), P(like | genre) and the
    class-conditional Gaussian parameters of movie quality."""
    genres = genres or list(config.GENRES)
    if training_ratings.empty:
        raise ValueError("Global statistics require a non-empty training set")

    feature_matrix = genre_matrix.loc[training_ratings["movie_id"].to_numpy(), genres].to_numpy(
        dtype=np.float64
    )
    liked = training_ratings["liked"].to_numpy(dtype=bool)

    n_pos = int(liked.sum())
    n_neg = int((~liked).sum())
    pos_counts = feature_matrix[liked].sum(axis=0)
    neg_counts = feature_matrix[~liked].sum(axis=0)

    theta_pos = (pos_counts + smoothing) / (n_pos + 2 * smoothing)
    theta_neg = (neg_counts + smoothing) / (n_neg + 2 * smoothing)

    prior_like_rate = float((n_pos + 1.0) / (len(training_ratings) + 2.0))
    genre_like_rate = np.array(
        [
            (pos_counts[i] + 20.0 * prior_like_rate) / (pos_counts[i] + neg_counts[i] + 20.0)
            for i in range(len(genres))
        ]
    )

    quality = (
        compute_movie_quality(training_ratings)
        if movie_quality is None
        else movie_quality
    )
    quality_events = quality.reindex(training_ratings["movie_id"].to_numpy()).to_numpy(
        dtype=np.float64
    )
    quality_events = np.nan_to_num(quality_events, nan=float(np.nanmean(quality_events)))
    quality_pos = quality_events[liked]
    quality_neg = quality_events[~liked]

    reach = compute_movie_reach(training_ratings)
    reach_events = reach.reindex(training_ratings["movie_id"].to_numpy()).to_numpy(
        dtype=np.float64
    )
    reach_events = np.nan_to_num(reach_events, nan=float(np.nanmean(reach_events)))
    reach_pos = reach_events[liked]
    reach_neg = reach_events[~liked]

    return GlobalGenreStatistics(
        genres=genres,
        theta_pos=_clip(theta_pos),
        theta_neg=_clip(theta_neg),
        genre_like_rate=genre_like_rate,
        prior_like_rate=prior_like_rate,
        n_events=int(len(training_ratings)),
        n_likes=n_pos,
        quality_mu_pos=float(np.mean(quality_pos)),
        quality_mu_neg=float(np.mean(quality_neg)),
        quality_sigma_pos=max(float(np.std(quality_pos)), QUALITY_SIGMA_FLOOR),
        quality_sigma_neg=max(float(np.std(quality_neg)), QUALITY_SIGMA_FLOOR),
        quality_mean=float(np.mean(quality_events)),
        reach_mu_pos=float(np.mean(reach_pos)),
        reach_mu_neg=float(np.mean(reach_neg)),
        reach_sigma_pos=max(float(np.std(reach_pos)), REACH_SIGMA_FLOOR),
        reach_sigma_neg=max(float(np.std(reach_neg)), REACH_SIGMA_FLOOR),
        reach_mean=float(np.mean(reach_events)),
    )


# ---------------------------------------------------------------------------
# User profile
# ---------------------------------------------------------------------------
@dataclass
class UserProfile:
    """Beta-Binomial genre profile for one user (real or cold start)."""

    label: str
    genres: list[str]
    n_ratings: int
    n_likes: int
    pos_counts: np.ndarray
    neg_counts: np.ndarray
    theta_pos: np.ndarray
    theta_neg: np.ndarray
    like_rate: float
    prior_log_odds: float
    genre_preference: np.ndarray
    global_genre_like_rate: np.ndarray
    genre_ratings: np.ndarray
    quality_mu_pos: float
    quality_mu_neg: float
    quality_sigma_pos: float
    quality_sigma_neg: float
    reach_mu_pos: float
    reach_mu_neg: float
    reach_sigma_pos: float
    reach_sigma_neg: float
    watched: set[int] = field(default_factory=set)
    favorite_genres: list[str] = field(default_factory=list)
    disliked_genres: list[str] = field(default_factory=list)
    user_id: int | None = None
    is_cold_start: bool = False

    def quality_log_odds(self, quality: np.ndarray | float) -> np.ndarray | float:
        """Gaussian Naive Bayes evidence from the movie's quality rating."""
        q = np.asarray(quality, dtype=float)
        pos = -0.5 * ((q - self.quality_mu_pos) / self.quality_sigma_pos) ** 2 - np.log(
            self.quality_sigma_pos
        )
        neg = -0.5 * ((q - self.quality_mu_neg) / self.quality_sigma_neg) ** 2 - np.log(
            self.quality_sigma_neg
        )
        return pos - neg

    def reach_log_odds(self, reach: np.ndarray | float) -> np.ndarray | float:
        """Gaussian Naive Bayes evidence from the movie's audience reach."""
        r = np.asarray(reach, dtype=float)
        pos = -0.5 * ((r - self.reach_mu_pos) / self.reach_sigma_pos) ** 2 - np.log(
            self.reach_sigma_pos
        )
        neg = -0.5 * ((r - self.reach_mu_neg) / self.reach_sigma_neg) ** 2 - np.log(
            self.reach_sigma_neg
        )
        return pos - neg

    # Per-movie Bernoulli NB weight vector and the constant absence term.
    @property
    def weights(self) -> np.ndarray:
        return np.log(self.theta_pos / self.theta_neg) - np.log(
            (1 - self.theta_pos) / (1 - self.theta_neg)
        )

    @property
    def absence_offset(self) -> float:
        return float(np.sum(np.log((1 - self.theta_pos) / (1 - self.theta_neg))))

    def genre_table(self) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "Genre": self.genres,
                "Movies rated": self.genre_ratings.astype(int),
                "Observed likes": self.pos_counts.astype(int),
                "Personal P(like | genre)": self.genre_preference.round(4),
                "Global P(like | genre)": self.global_genre_like_rate.round(4),
                "Lift": (self.genre_preference - self.global_genre_like_rate).round(4),
                "Naive Bayes weight": self.weights.round(4),
            }
        )
        return frame.sort_values("Naive Bayes weight", ascending=False).reset_index(drop=True)


def build_profile_from_counts(
    user_id: int | None,
    pos_counts: np.ndarray,
    neg_counts: np.ndarray,
    global_stats: GlobalGenreStatistics,
    watched: set[int] | None = None,
    prior_strength: float = config.USER_PRIOR_STRENGTH,
    label_strength: float = config.USER_PRIOR_STRENGTH_LABEL,
    label: str | None = None,
    quality_sum_pos: float = 0.0,
    quality_sum_neg: float = 0.0,
    quality_strength: float = QUALITY_STRENGTH,
    reach_sum_pos: float = 0.0,
    reach_sum_neg: float = 0.0,
    reach_strength: float = REACH_STRENGTH,
    n_pos_movies: float | None = None,
    n_neg_movies: float | None = None,
) -> UserProfile:
    """Assemble a Beta-Binomial profile from aggregated counts.

    ``pos_counts``/``neg_counts`` hold *genre presence* counts (how many
    liked/disliked movies carry each genre), while ``n_pos_movies`` and
    ``n_neg_movies`` are the number of liked/disliked movies. Keeping the two
    distinct is essential: P(genre | like) is a per-movie probability and the
    Gaussian quality means are per-movie averages.

    Single source of truth for single-user profiles and for the vectorised
    evaluation pipeline.
    """
    genres = global_stats.genres
    pos_counts = np.asarray(pos_counts, dtype=np.float64)
    neg_counts = np.asarray(neg_counts, dtype=np.float64)
    n_pos = float(n_pos_movies) if n_pos_movies is not None else float(pos_counts.sum())
    n_neg = float(n_neg_movies) if n_neg_movies is not None else float(neg_counts.sum())
    n_hist = n_pos + n_neg
    if n_hist <= 0:
        raise ValueError("A profile needs at least one like or dislike")

    theta_pos = (pos_counts + prior_strength * global_stats.theta_pos) / (n_pos + prior_strength)
    theta_neg = (neg_counts + prior_strength * global_stats.theta_neg) / (n_neg + prior_strength)
    theta_pos, theta_neg = _clip(theta_pos), _clip(theta_neg)

    like_rate = float(
        (n_pos + label_strength * global_stats.prior_like_rate) / (n_hist + label_strength)
    )
    genre_counts = pos_counts + neg_counts
    genre_preference = (pos_counts + 20.0 * global_stats.genre_like_rate) / (genre_counts + 20.0)

    favorite_genres = [
        genres[i] for i in np.argsort(-genre_preference)[:3] if genre_counts[i] >= 3
    ]

    quality_mu_pos = float(
        (quality_sum_pos + quality_strength * global_stats.quality_mu_pos)
        / (n_pos + quality_strength)
    )
    quality_mu_neg = float(
        (quality_sum_neg + quality_strength * global_stats.quality_mu_neg)
        / (n_neg + quality_strength)
    )
    reach_mu_pos = float(
        (reach_sum_pos + reach_strength * global_stats.reach_mu_pos)
        / (n_pos + reach_strength)
    )
    reach_mu_neg = float(
        (reach_sum_neg + reach_strength * global_stats.reach_mu_neg)
        / (n_neg + reach_strength)
    )

    return UserProfile(
        label=label or (f"User {user_id}" if user_id is not None else "Viewer"),
        genres=genres,
        n_ratings=int(round(n_hist)),
        n_likes=int(round(n_pos)),
        pos_counts=pos_counts,
        neg_counts=neg_counts,
        theta_pos=theta_pos,
        theta_neg=theta_neg,
        like_rate=like_rate,
        prior_log_odds=logit(like_rate),
        genre_preference=genre_preference,
        global_genre_like_rate=global_stats.genre_like_rate,
        genre_ratings=genre_counts,
        quality_mu_pos=quality_mu_pos,
        quality_mu_neg=quality_mu_neg,
        quality_sigma_pos=global_stats.quality_sigma_pos,
        quality_sigma_neg=global_stats.quality_sigma_neg,
        reach_mu_pos=reach_mu_pos,
        reach_mu_neg=reach_mu_neg,
        reach_sigma_pos=global_stats.reach_sigma_pos,
        reach_sigma_neg=global_stats.reach_sigma_neg,
        watched=set(watched or ()),
        favorite_genres=favorite_genres,
        user_id=int(user_id) if user_id is not None else None,
        is_cold_start=False,
    )


def build_user_profile(
    user_id: int,
    ratings: pd.DataFrame,
    genre_matrix: pd.DataFrame,
    global_stats: GlobalGenreStatistics,
    prior_strength: float = config.USER_PRIOR_STRENGTH,
    label_strength: float = config.USER_PRIOR_STRENGTH_LABEL,
    quality: pd.Series | None = None,
    reach: pd.Series | None = None,
) -> UserProfile:
    """Build the Beta-Binomial profile of an existing user from *training* data."""
    history = ratings[ratings["user_id"] == user_id]
    if history.empty:
        raise ValueError(f"User {user_id} has no ratings in the supplied data")

    genres = global_stats.genres
    features = genre_matrix.loc[history["movie_id"].to_numpy(), genres].to_numpy(dtype=np.float64)
    liked = history["liked"].to_numpy(dtype=bool)
    quality = compute_movie_quality(ratings) if quality is None else quality
    quality_events = quality.reindex(history["movie_id"].to_numpy()).fillna(
        global_stats.quality_mean
    ).to_numpy(dtype=np.float64)
    reach = compute_movie_reach(ratings) if reach is None else reach
    reach_events = reach.reindex(history["movie_id"].to_numpy()).fillna(
        global_stats.reach_mean
    ).to_numpy(dtype=np.float64)

    return build_profile_from_counts(
        user_id=int(user_id),
        pos_counts=features[liked].sum(axis=0),
        neg_counts=features[~liked].sum(axis=0),
        global_stats=global_stats,
        watched=set(int(m) for m in history["movie_id"]),
        prior_strength=prior_strength,
        label_strength=label_strength,
        quality_sum_pos=float(quality_events[liked].sum()),
        quality_sum_neg=float(quality_events[~liked].sum()),
        reach_sum_pos=float(reach_events[liked].sum()),
        reach_sum_neg=float(reach_events[~liked].sum()),
        n_pos_movies=float(liked.sum()),
        n_neg_movies=float((~liked).sum()),
    )


def build_profiles_from_frame(
    ratings: pd.DataFrame,
    genre_matrix: pd.DataFrame,
    global_stats: GlobalGenreStatistics,
    prior_strength: float = config.USER_PRIOR_STRENGTH,
    label_strength: float = config.USER_PRIOR_STRENGTH_LABEL,
    quality: pd.Series | None = None,
    reach: pd.Series | None = None,
) -> dict[int, UserProfile]:
    """Vectorised profile construction for every user in a ratings frame.

    Used by the evaluation pipeline so that 900+ profiles can be built without
    scanning the rating table once per user.
    """
    genres = global_stats.genres
    if ratings.empty:
        return {}
    features = genre_matrix.loc[ratings["movie_id"].to_numpy(), genres].to_numpy(dtype=np.float64)
    frame = pd.DataFrame(features, columns=genres)
    frame["user_id"] = ratings["user_id"].to_numpy()
    frame["liked"] = ratings["liked"].to_numpy()
    quality = compute_movie_quality(ratings) if quality is None else quality
    frame["quality"] = quality.reindex(ratings["movie_id"].to_numpy()).fillna(
        global_stats.quality_mean
    ).to_numpy(dtype=np.float64)
    reach = compute_movie_reach(ratings) if reach is None else reach
    frame["reach"] = reach.reindex(ratings["movie_id"].to_numpy()).fillna(
        global_stats.reach_mean
    ).to_numpy(dtype=np.float64)

    pos = frame[frame["liked"] == 1].groupby("user_id")[genres].sum()
    neg = frame[frame["liked"] == 0].groupby("user_id")[genres].sum()
    quality_pos = frame[frame["liked"] == 1].groupby("user_id")["quality"].sum()
    quality_neg = frame[frame["liked"] == 0].groupby("user_id")["quality"].sum()
    reach_pos = frame[frame["liked"] == 1].groupby("user_id")["reach"].sum()
    reach_neg = frame[frame["liked"] == 0].groupby("user_id")["reach"].sum()
    n_movies = frame.groupby(["user_id", "liked"]).size().unstack(fill_value=0)
    watched = ratings.groupby("user_id")["movie_id"].apply(lambda s: set(int(m) for m in s))

    profiles: dict[int, UserProfile] = {}
    for user_id in sorted(frame["user_id"].unique()):
        pos_counts = pos.loc[user_id].to_numpy() if user_id in pos.index else np.zeros(len(genres))
        neg_counts = neg.loc[user_id].to_numpy() if user_id in neg.index else np.zeros(len(genres))
        profiles[int(user_id)] = build_profile_from_counts(
            user_id=int(user_id),
            pos_counts=pos_counts,
            neg_counts=neg_counts,
            global_stats=global_stats,
            watched=watched.get(user_id, set()),
            prior_strength=prior_strength,
            label_strength=label_strength,
            quality_sum_pos=float(quality_pos.get(user_id, 0.0)),
            quality_sum_neg=float(quality_neg.get(user_id, 0.0)),
            reach_sum_pos=float(reach_pos.get(user_id, 0.0)),
            reach_sum_neg=float(reach_neg.get(user_id, 0.0)),
            n_pos_movies=float(n_movies.loc[user_id].get(1, 0)),
            n_neg_movies=float(n_movies.loc[user_id].get(0, 0)),
        )
    return profiles


def build_cold_start_profile(
    favorite_genres: list[str],
    disliked_genres: list[str],
    global_stats: GlobalGenreStatistics,
    strength: float = config.COLD_START_STRENGTH,
    base_events: float = COLD_START_BASE_EVENTS,
    label: str = "New viewer",
) -> UserProfile:
    """Build a profile for a user without rating history.

    Stated favourites/dislikes are injected as pseudo rating events over the
    global class-conditional genre distribution; the same Beta-Binomial
    smoother is then applied, so the resulting probabilities remain calibrated
    posterior estimates instead of hand-picked scores.
    """
    genres = global_stats.genres
    genre_index = {genre: i for i, genre in enumerate(genres)}
    favorites = [g for g in dict.fromkeys(favorite_genres) if g in genre_index]
    disliked = [g for g in dict.fromkeys(disliked_genres) if g in genre_index and g not in favorites]
    if not favorites and not disliked:
        raise ValueError("A cold-start profile needs at least one selected genre")

    pos_counts = base_events * global_stats.theta_pos.copy()
    neg_counts = base_events * global_stats.theta_neg.copy()
    n_pos = n_neg = base_events

    for genre in favorites:
        pos_counts[genre_index[genre]] += strength
        n_pos += strength
    for genre in disliked:
        neg_counts[genre_index[genre]] += strength
        n_neg += strength

    theta_pos = _clip(pos_counts / n_pos)
    theta_neg = _clip(neg_counts / n_neg)
    like_rate = n_pos / (n_pos + n_neg)
    genre_counts = pos_counts + neg_counts
    genre_preference = (pos_counts + 20.0 * global_stats.genre_like_rate) / (genre_counts + 20.0)

    return UserProfile(
        label=label,
        genres=genres,
        n_ratings=0,
        n_likes=int(round(n_pos)),
        pos_counts=pos_counts,
        neg_counts=neg_counts,
        theta_pos=theta_pos,
        theta_neg=theta_neg,
        like_rate=float(like_rate),
        prior_log_odds=logit(like_rate),
        genre_preference=genre_preference,
        global_genre_like_rate=global_stats.genre_like_rate,
        genre_ratings=genre_counts,
        quality_mu_pos=global_stats.quality_mu_pos,
        quality_mu_neg=global_stats.quality_mu_neg,
        quality_sigma_pos=global_stats.quality_sigma_pos,
        quality_sigma_neg=global_stats.quality_sigma_neg,
        reach_mu_pos=global_stats.reach_mu_pos,
        reach_mu_neg=global_stats.reach_mu_neg,
        reach_sigma_pos=global_stats.reach_sigma_pos,
        reach_sigma_neg=global_stats.reach_sigma_neg,
        watched=set(),
        favorite_genres=favorites,
        disliked_genres=disliked,
        is_cold_start=True,
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@dataclass
class Prediction:
    """One Bayesian prediction with its decomposition."""

    movie_id: int
    probability: float
    log_odds: float
    prior_log_odds: float
    absence_offset: float
    genre_contributions: np.ndarray
    genres: list[str]
    quality: float = 0.0
    quality_contribution: float = 0.0
    reach: float = 0.0
    reach_contribution: float = 0.0

    def top_contributions(self, genres: list[str], positive: bool = True, k: int = 3) -> list[tuple[str, float]]:
        order = np.argsort(-self.genre_contributions if positive else self.genre_contributions)
        return [(genres[i], float(self.genre_contributions[i])) for i in order[:k]]


class BayesianPreferenceModel:
    """Bernoulli Naive Bayes preference engine with Beta-Binomial smoothing."""

    def __init__(
        self,
        training_ratings: pd.DataFrame,
        genre_matrix: pd.DataFrame,
        genres: list[str] | None = None,
        prior_strength: float = config.USER_PRIOR_STRENGTH,
        label_strength: float = config.USER_PRIOR_STRENGTH_LABEL,
        movie_quality: pd.Series | None = None,
    ) -> None:
        self.genres = list(genres or config.GENRES)
        self.genre_matrix = genre_matrix[self.genres]
        self.prior_strength = prior_strength
        self.label_strength = label_strength
        self.training_ratings = training_ratings
        self.quality = (
            compute_movie_quality(training_ratings)
            if movie_quality is None
            else movie_quality
        )
        self.reach = compute_movie_reach(training_ratings)
        self.global_stats = compute_global_statistics(
            training_ratings,
            genre_matrix,
            genres=self.genres,
            movie_quality=self.quality,
        )
        self._profiles: dict[int, UserProfile] = {}

    # -- profiles ---------------------------------------------------------
    def profile_for_user(self, user_id: int, ratings: pd.DataFrame | None = None) -> UserProfile:
        """Return (and cache) the profile of a user of the training data."""
        if ratings is None and int(user_id) in self._profiles:
            return self._profiles[int(user_id)]
        source = self.training_ratings if ratings is None else ratings
        profile = build_user_profile(
            int(user_id),
            source,
            self.genre_matrix,
            self.global_stats,
            prior_strength=self.prior_strength,
            label_strength=self.label_strength,
            quality=self.quality,
            reach=self.reach,
        )
        if ratings is None:
            self._profiles[int(user_id)] = profile
        return profile

    def profile_from_preferences(
        self,
        favorite_genres: list[str],
        disliked_genres: list[str] | None = None,
        **kwargs,
    ) -> UserProfile:
        return build_cold_start_profile(
            favorite_genres, disliked_genres or [], self.global_stats, **kwargs
        )

    def available_users(self) -> list[int]:
        return sorted(int(u) for u in self.training_ratings["user_id"].unique())

    # -- prediction -------------------------------------------------------
    def _features(self, movie_ids: np.ndarray) -> np.ndarray:
        return self.genre_matrix.loc[movie_ids].to_numpy(dtype=np.float64)

    def predict_movie(self, profile: UserProfile, movie_id: int) -> Prediction:
        features = self._features(np.array([int(movie_id)]))[0]
        return self._build_prediction(profile, int(movie_id), features)

    def predict_movies(
        self, profile: UserProfile, movie_ids: np.ndarray | list[int] | None = None
    ) -> pd.DataFrame:
        """Vectorised probability estimates for many movies at once."""
        ids = (
            np.asarray(movie_ids, dtype=np.int64)
            if movie_ids is not None
            else self.genre_matrix.index.to_numpy()
        )
        features = self._features(ids)
        quality = self._quality_for(ids)
        quality_term = profile.quality_log_odds(quality)
        reach = self._reach_for(ids)
        reach_term = profile.reach_log_odds(reach)
        logits = (
            profile.prior_log_odds
            + profile.absence_offset
            + features @ profile.weights
            + quality_term
            + reach_term
        )
        probabilities = sigmoid(logits)
        return pd.DataFrame(
            {
                "movie_id": ids,
                "probability": probabilities,
                "log_odds": logits,
                "quality": quality,
                "quality_log_odds": quality_term,
                "reach": reach,
                "reach_log_odds": reach_term,
                "genre_log_odds": features @ profile.weights,
                "prior_probability": float(sigmoid(profile.prior_log_odds)),
            }
        )

    def _quality_for(self, movie_ids: np.ndarray) -> np.ndarray:
        values = self.quality.reindex(movie_ids).to_numpy(dtype=np.float64)
        return np.nan_to_num(values, nan=self.global_stats.quality_mean)

    def _reach_for(self, movie_ids: np.ndarray) -> np.ndarray:
        values = self.reach.reindex(movie_ids).to_numpy(dtype=np.float64)
        return np.nan_to_num(values, nan=self.global_stats.reach_mean)

    def _build_prediction(
        self, profile: UserProfile, movie_id: int, features: np.ndarray
    ) -> Prediction:
        present = np.log(profile.theta_pos / profile.theta_neg)
        absent = np.log((1 - profile.theta_pos) / (1 - profile.theta_neg))
        contributions = np.where(features > 0, present, absent)
        quality = float(self._quality_for(np.array([movie_id]))[0])
        quality_term = float(profile.quality_log_odds(quality))
        reach = float(self._reach_for(np.array([movie_id]))[0])
        reach_term = float(profile.reach_log_odds(reach))
        log_odds = float(
            profile.prior_log_odds + contributions.sum() + quality_term + reach_term
        )
        genres = [self.genres[i] for i in np.where(features > 0)[0]]
        return Prediction(
            movie_id=movie_id,
            probability=float(sigmoid(log_odds)),
            log_odds=log_odds,
            prior_log_odds=float(profile.prior_log_odds),
            absence_offset=float(absent.sum()),
            genre_contributions=contributions,
            genres=genres,
            quality=quality,
            quality_contribution=quality_term,
            reach=reach,
            reach_contribution=reach_term,
        )

    # -- explainability ---------------------------------------------------
    def explain(
        self, profile: UserProfile, movie_row: pd.Series, top_k: int = 3
    ) -> dict[str, object]:
        """Produce the full Bayesian arithmetic for one movie."""
        movie_id = int(movie_row["movie_id"]) if "movie_id" in movie_row.index else int(movie_row.name)
        features = self._features(np.array([movie_id]))[0]
        prediction = self._build_prediction(profile, movie_id, features)
        present_indices = np.where(features > 0)[0]

        # Per-genre *lift* over the absence baseline. Summing this column over
        # the present genres gives ``present_lift`` below, which is the term
        # that actually appears in the log-odds equation.
        contributions = pd.DataFrame(
            {
                "Genre": [self.genres[i] for i in present_indices],
                "P(genre | like)": profile.theta_pos[present_indices].round(4),
                "P(genre | dislike)": profile.theta_neg[present_indices].round(4),
                "Log-odds contribution": profile.weights[present_indices].round(4),
            }
        ).sort_values("Log-odds contribution", ascending=False)

        prior_probability = float(sigmoid(profile.prior_log_odds))
        positive = prediction.top_contributions(self.genres, positive=True, k=top_k)
        negative = prediction.top_contributions(self.genres, positive=False, k=top_k)
        total_genre_term = float(prediction.genre_contributions.sum())
        # Lift of the present genres over their own absence baseline. With this
        # term the decomposition is exact:
        #   logit = prior + absence_offset + present_lift + quality + reach
        present_lift = float(np.dot(features, profile.weights))

        return {
            "movie_id": movie_id,
            "title": str(movie_row.get("title", "")),
            "probability": prediction.probability,
            "percent": 100 * prediction.probability,
            "prior_probability": prior_probability,
            "prior_log_odds": prediction.prior_log_odds,
            "absence_offset": prediction.absence_offset,
            "genre_log_odds": total_genre_term,
            "present_lift": present_lift,
            "quality": prediction.quality,
            "quality_log_odds": prediction.quality_contribution,
            "quality_mu_pos": profile.quality_mu_pos,
            "quality_mu_neg": profile.quality_mu_neg,
            "reach": prediction.reach,
            "reach_log_odds": prediction.reach_contribution,
            "reach_mu_pos": profile.reach_mu_pos,
            "reach_mu_neg": profile.reach_mu_neg,
            "log_odds": prediction.log_odds,
            "genre_table": contributions,
            "positive_evidence": positive,
            "negative_evidence": negative,
            "equation": (
                f"logit P(like) = {prediction.prior_log_odds:+.3f} (user prior) "
                f"{prediction.absence_offset:+.3f} (absent-genre term) "
                f"{present_lift:+.3f} (present genres, lift over absence) "
                f"{prediction.quality_contribution:+.3f} (movie quality) "
                f"{prediction.reach_contribution:+.3f} (audience reach) "
                f"= {prediction.log_odds:+.3f}"
            ),
            "probability_equation": (
                f"P(like) = sigmoid({prediction.log_odds:+.3f}) = {prediction.probability:.4f}"
            ),
        }


def log_loss(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Binary log loss / cross-entropy with clipping."""
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1 - 1e-12)
    y = np.asarray(y_true, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier_score(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    return float(np.mean((p - y) ** 2))

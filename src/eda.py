"""
Exploratory Data Analysis for ReelSense.

Every number and every chart in this module is computed from the loaded
MovieLens data. Nothing is hard-coded or invented.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import config
from src.preprocessing import Dataset

ACCENT_SEQUENCE = ["#8B5CF6", "#3B82F6", "#F5C451", "#22D3EE", "#F472B6", "#34D399"]


def _blend(low: str, high: str, fraction: float) -> str:
    fraction = min(max(fraction, 0.0), 1.0)
    low_rgb = [int(low[i : i + 2], 16) for i in (1, 3, 5)]
    high_rgb = [int(high[i : i + 2], 16) for i in (1, 3, 5)]
    mixed = [round(a + (b - a) * fraction) for a, b in zip(low_rgb, high_rgb)]
    return "#" + "".join(f"{c:02x}" for c in mixed)


def scale_colors(
    values, low: str = "#1E3A8A", mid: str = "#8B5CF6", high: str = "#F5C451"
) -> list[str]:
    """Map numeric values to a three-stop hex palette for bar charts."""
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return []
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return [mid] * array.size
    lo, hi = float(finite.min()), float(finite.max())
    span = hi - lo or 1.0
    colors = []
    for value in array:
        fraction = (float(value) - lo) / span
        colors.append(_blend(low, mid, fraction * 2) if fraction < 0.5 else _blend(mid, high, (fraction - 0.5) * 2))
    return colors


def _style(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    """Apply the cinematic ReelSense theme to a Plotly figure."""
    fig.update_layout(**config.PLOTLY_TEMPLATE["layout"])
    fig.update_layout(height=height)
    if title:
        fig.update_layout(title={"text": title, "font": {"size": 16, "color": "#F4F4F7"}, "x": 0.01})
    fig.update_coloraxes(colorscale=[[0, "#3B82F6"], [0.5, "#8B5CF6"], [1, "#F5C451"]])
    return fig


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def rating_distribution_histogram(dataset: Dataset) -> go.Figure:
    counts = dataset.ratings["rating"].value_counts().sort_index()
    fig = go.Figure(
        go.Bar(
            x=[str(int(v)) for v in counts.index],
            y=counts.to_numpy(),
            marker_color=ACCENT_SEQUENCE[0],
            marker_line_width=0,
            text=counts.to_numpy(),
            textposition="outside",
            hovertemplate="Rating %{x}<br>%{y:,} ratings<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Star rating", yaxis_title="Number of ratings", bargap=0.45)
    return _style(fig, title="Distribution of movie ratings")


def rating_distribution_pie(dataset: Dataset) -> go.Figure:
    counts = dataset.ratings["rating"].value_counts().sort_index()
    fig = go.Figure(
        go.Pie(
            labels=[f"{int(v)} star" for v in counts.index],
            values=counts.to_numpy(),
            hole=0.62,
            marker={"colors": ["#312E81", "#4338CA", "#6D28D9", "#8B5CF6", "#F5C451"]},
            textinfo="percent",
            hovertemplate="%{label}<br>%{value:,} ratings<extra></extra>",
        )
    )
    fig.update_layout(showlegend=True, legend={"orientation": "h", "y": -0.12})
    return _style(fig, height=360, title="Positive vs. negative preference share")


def top_movies_chart(dataset: Dataset, top_n: int = 10, min_ratings: int = config.TRENDING_MIN_RATINGS) -> go.Figure:
    table = popular_movies(dataset, top_n=top_n, min_ratings=min_ratings).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=table["bayes_avg_rating"],
            y=table["label"],
            orientation="h",
            marker_color=scale_colors(table["avg_rating"]),
            text=table["num_ratings"].map(lambda n: f"{int(n)} ratings"),
            textposition="outside",
            hovertemplate="%{y}<br>Weighted rating %{x:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="Bayesian weighted average rating",
        yaxis_title="",
        xaxis_range=[3.0, 4.9],
        margin={"l": 210, "r": 40, "t": 48, "b": 40},
    )
    return _style(fig, height=440, title="Most popular movies (weighted by volume)")


def popular_movies(dataset: Dataset, top_n: int = 10, min_ratings: int = 100) -> pd.DataFrame:
    stats = dataset.movie_stats
    eligible = stats[stats["num_ratings"] >= min_ratings].copy()
    eligible = eligible.sort_values(["bayes_avg_rating", "num_ratings"], ascending=False)
    eligible = eligible.head(top_n)
    return pd.DataFrame(
        {
            "movie_id": eligible["movie_id"].to_numpy(),
            "title": eligible["title"].to_numpy(),
            "label": [
                f"{t} ({int(y)})" if not pd.isna(y) else t
                for t, y in zip(eligible["title"], eligible["year"])
            ],
            "year": eligible["year"].to_numpy(),
            "genres": eligible["genre_names"].to_numpy(),
            "avg_rating": eligible["avg_rating"].to_numpy(),
            "bayes_avg_rating": eligible["bayes_avg_rating"].to_numpy(),
            "num_ratings": eligible["num_ratings"].to_numpy(),
        }
    )


def genre_frequency_chart(dataset: Dataset) -> go.Figure:
    stats = dataset.genre_stats.sort_values("num_ratings", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=stats["num_ratings"],
            y=stats["genre"],
            orientation="h",
            marker_color=ACCENT_SEQUENCE[1],
            text=stats["num_ratings"].map(lambda n: f"{int(n):,}"),
            textposition="outside",
            hovertemplate="%{y}<br>%{x:,} rating events<br>%{customdata:.2f} avg rating<extra></extra>",
            customdata=stats["avg_rating"],
        )
    )
    fig.update_layout(
        xaxis_title="Rating events",
        yaxis_title="",
        margin={"l": 120, "r": 60, "t": 48, "b": 40},
    )
    return _style(fig, height=470, title="Genre popularity among rating events")


def genre_movie_count_chart(dataset: Dataset) -> go.Figure:
    counts = (
        dataset.movies[["genres"]]
        .explode("genres")
        .assign(genres=lambda d: d["genres"].replace("", np.nan))
        .dropna()
        .query("genres != 'unknown'")
        .groupby("genres")
        .size()
        .sort_values(ascending=False)
        .reset_index(name="movies")
    )
    fig = go.Figure(
        go.Bar(
            x=counts["genres"],
            y=counts["movies"],
            marker_color=ACCENT_SEQUENCE[2],
            hovertemplate="%{x}<br>%{y} movies<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="", yaxis_title="Movies in catalogue", bargap=0.4)
    return _style(fig, height=400, title="Genre distribution of the catalogue")


def release_year_chart(dataset: Dataset) -> go.Figure:
    years = dataset.movies["year"].dropna()
    fig = go.Figure(
        go.Histogram(
            x=years,
            nbins=35,
            marker_color=ACCENT_SEQUENCE[3],
            hovertemplate="Year %{x}<br>%{y} movies<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Release year", yaxis_title="Movies")
    return _style(fig, height=380, title="Release-year distribution")


def ratings_per_user_chart(dataset: Dataset) -> go.Figure:
    counts = dataset.user_stats["num_ratings"]
    fig = go.Figure(
        go.Histogram(
            x=counts,
            nbins=30,
            marker_color=ACCENT_SEQUENCE[4],
            hovertemplate="%{x} ratings<br>%{y} users<extra></extra>",
        )
    )
    mean_value = float(counts.mean())
    fig.add_vline(
        x=mean_value,
        line_dash="dash",
        line_color="#F5C451",
        annotation_text=f"mean {mean_value:.1f}",
        annotation_font_color="#F5C451",
    )
    fig.update_layout(xaxis_title="Ratings per user", yaxis_title="Users")
    return _style(fig, height=380, title="How active are users?")


def user_avg_rating_chart(dataset: Dataset) -> go.Figure:
    fig = go.Figure(
        go.Histogram(
            x=dataset.user_stats["avg_rating"],
            nbins=30,
            marker_color=ACCENT_SEQUENCE[5],
            hovertemplate="Avg %{x:.2f}<br>%{y} users<extra></extra>",
        )
    )
    fig.add_vline(
        x=dataset.global_mean_rating,
        line_dash="dash",
        line_color="#F5C451",
        annotation_text=f"global {dataset.global_mean_rating:.2f}",
        annotation_font_color="#F5C451",
    )
    fig.update_layout(xaxis_title="Mean rating given by user", yaxis_title="Users")
    return _style(fig, height=380, title="User rating behaviour (leniency)")


def rating_by_genre_chart(dataset: Dataset, top_n: int = 12) -> go.Figure:
    """Box plots of individual ratings per genre (top genres by volume)."""
    merged = dataset.ratings.merge(dataset.movies[["movie_id", "genres"]], on="movie_id", how="left")
    merged = merged.explode("genres")
    merged = merged[merged["genres"].notna() & (merged["genres"] != "unknown")]
    order = (
        merged.groupby("genres")["rating"].size().sort_values(ascending=False).head(top_n).index.tolist()
    )
    fig = go.Figure()
    for index, genre in enumerate(order):
        values = merged.loc[merged["genres"] == genre, "rating"]
        fig.add_trace(
            go.Box(
                y=values,
                name=genre,
                marker_color=ACCENT_SEQUENCE[index % len(ACCENT_SEQUENCE)],
                boxpoints=False,
                hovertemplate=f"{genre}<br>rating %{{y}}<extra></extra>",
            )
        )
    fig.update_layout(yaxis_title="Rating", xaxis_title="", showlegend=False)
    return _style(fig, height=440, title="Rating distribution across genres")


def genre_like_rate_chart(dataset: Dataset) -> go.Figure:
    stats = dataset.genre_stats.sort_values("like_rate", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=stats["like_rate"],
            y=stats["genre"],
            orientation="h",
            marker_color=scale_colors(stats["like_rate"], low="#312E81"),
            text=stats["like_rate"].map(lambda v: f"{v:.0%}"),
            textposition="outside",
            hovertemplate="%{y}<br>%{x:.1%} of ratings are 4-5 stars<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="Share of ratings >= 4",
        xaxis_range=[0, 1.05],
        margin={"l": 120, "r": 60, "t": 48, "b": 40},
    )
    return _style(fig, height=470, title="Which genres get the most love?")


def quality_vs_popularity_chart(dataset: Dataset) -> go.Figure:
    stats = dataset.movie_stats[dataset.movie_stats["num_ratings"] > 0]
    fig = go.Figure(
        go.Scattergl(
            x=stats["num_ratings"],
            y=stats["avg_rating"],
            mode="markers",
            marker={
                "size": 6,
                "color": stats["like_rate"],
                "colorscale": [[0, "#3B82F6"], [1, "#F5C451"]],
                "opacity": 0.65,
                "colorbar": {"title": "Like rate"},
            },
            hovertemplate="%{customdata[0]}<br>%{x} ratings<br>avg %{y:.2f}<extra></extra>",
            customdata=stats[["title"]].to_numpy(),
        )
    )
    fig.update_layout(xaxis_title="Number of ratings", yaxis_title="Average rating")
    fig.update_xaxes(type="log")
    return _style(fig, height=420, title="Quality vs. popularity")


# ---------------------------------------------------------------------------
# Statistical summaries
# ---------------------------------------------------------------------------
def rating_summary(dataset: Dataset) -> dict[str, float]:
    series = dataset.ratings["rating"].astype(float)
    return {
        "count": float(series.count()),
        "mean": float(series.mean()),
        "median": float(series.median()),
        "mode": float(series.mode().iloc[0]),
        "std": float(series.std()),
        "variance": float(series.var()),
        "min": float(series.min()),
        "max": float(series.max()),
        "q1": float(series.quantile(0.25)),
        "q3": float(series.quantile(0.75)),
        "iqr": float(series.quantile(0.75) - series.quantile(0.25)),
        "skewness": float(series.skew()),
        "kurtosis": float(series.kurt()),
        "like_rate": float(dataset.ratings["liked"].mean()),
    }


def clean_catalogue_summary(dataset: Dataset) -> dict[str, float]:
    per_user = dataset.user_stats["num_ratings"]
    per_movie = dataset.movie_stats["num_ratings"]
    return {
        "users": float(dataset.ratings["user_id"].nunique()),
        "movies_rated": float((per_movie > 0).sum()),
        "movies_total": float(len(dataset.movie_stats)),
        "ratings": float(len(dataset.ratings)),
        "mean_ratings_per_user": float(per_user.mean()),
        "median_ratings_per_user": float(per_user.median()),
        "min_ratings_per_user": float(per_user.min()),
        "max_ratings_per_user": float(per_user.max()),
        "mean_ratings_per_movie": float(per_movie.mean()),
        "median_ratings_per_movie": float(per_movie.median()),
        "movies_with_lt_10_ratings": float((per_movie < 10).sum()),
        "sparsity": float(1 - len(dataset.ratings) / (len(dataset.user_stats) * len(dataset.movie_stats))),
        "catalogue_start_year": float(dataset.movies["year"].min()),
        "catalogue_end_year": float(dataset.movies["year"].max()),
        "avg_genres_per_movie": float(dataset.movies["n_genres"].mean()),
    }


def correlation_summary(dataset: Dataset) -> dict[str, float]:
    stats = dataset.movie_stats[dataset.movie_stats["num_ratings"] > 0]
    return {
        "pearson_rating_vs_count": float(stats["avg_rating"].corr(stats["num_ratings"])),
        "spearman_rating_vs_count": float(
            stats["avg_rating"].corr(stats["num_ratings"], method="spearman")
        ),
        "pearson_like_rate_vs_count": float(stats["like_rate"].corr(stats["num_ratings"])),
        "spearman_like_rate_vs_count": float(
            stats["like_rate"].corr(stats["num_ratings"], method="spearman")
        ),
        "pearson_user_mean_vs_activity": float(
            dataset.user_stats["avg_rating"].corr(dataset.user_stats["num_ratings"])
        ),
    }


def statistical_tables(dataset: Dataset) -> dict[str, pd.DataFrame]:
    """Small tables used by the AI Insights page and the report appendix."""
    stats = dataset.movie_stats
    most_rated = (
        stats.sort_values("num_ratings", ascending=False)
        .head(10)[["title", "year", "num_ratings", "avg_rating"]]
        .rename(columns={"title": "Movie", "year": "Year", "num_ratings": "Ratings", "avg_rating": "Avg rating"})
    )
    best_rated = (
        stats[stats["num_ratings"] >= 50]
        .sort_values("bayes_avg_rating", ascending=False)
        .head(10)[["title", "year", "num_ratings", "bayes_avg_rating"]]
        .rename(
            columns={
                "title": "Movie",
                "year": "Year",
                "num_ratings": "Ratings",
                "bayes_avg_rating": "Weighted rating",
            }
        )
    )
    genre_table = dataset.genre_stats.rename(
        columns={
            "genre": "Genre",
            "num_ratings": "Ratings",
            "avg_rating": "Avg rating",
            "like_rate": "Like rate",
            "unique_movies": "Movies",
            "unique_users": "Users",
        }
    ).copy()
    genre_table["Like rate"] = genre_table["Like rate"].map(lambda v: f"{v:.1%}")
    genre_table["Avg rating"] = genre_table["Avg rating"].map(lambda v: f"{v:.2f}")
    return {
        "most_rated": most_rated.reset_index(drop=True),
        "best_rated": best_rated.reset_index(drop=True),
        "genre_stats": genre_table,
    }


def active_users_table(dataset: Dataset, top_n: int = 10) -> pd.DataFrame:
    frame = (
        dataset.user_stats.sort_values("num_ratings", ascending=False)
        .head(top_n)
        .merge(dataset.users, on="user_id", how="left")
    )
    columns = ["user_id", "num_ratings", "avg_rating", "like_rate"]
    if "age" in frame.columns:
        columns += ["age", "gender", "occupation"]
    frame = frame[columns].copy()
    for column in ("avg_rating", "like_rate"):
        frame[column] = frame[column].map(lambda v: f"{v:.2f}")
    return frame.rename(
        columns={
            "user_id": "User ID",
            "num_ratings": "Ratings",
            "avg_rating": "Avg rating",
            "like_rate": "Like rate",
            "age": "Age",
            "gender": "Gender",
            "occupation": "Occupation",
        }
    )


# ---------------------------------------------------------------------------
# Matplotlib exports for the assignment report
# ---------------------------------------------------------------------------
def save_report_figures(dataset: Dataset, destination: Path = config.FIGURES_DIR) -> list[Path]:
    """Render static PNG figures (matplotlib) for the Word report."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#0B0B12",
            "axes.facecolor": "#0B0B12",
            "axes.edgecolor": "#3A3A4D",
            "axes.labelcolor": "#E6E6F0",
            "text.color": "#E6E6F0",
            "xtick.color": "#B9B9CC",
            "ytick.color": "#B9B9CC",
            "axes.grid": True,
            "grid.color": "#242433",
            "font.size": 10,
        }
    )
    written: list[Path] = []

    def _save(fig: plt.Figure, name: str) -> None:
        path = destination / name
        fig.tight_layout()
        fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        written.append(path)

    ratings = dataset.ratings["rating"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar([str(int(i)) for i in ratings.index], ratings.to_numpy(), color="#8B5CF6")
    ax.set_xlabel("Star rating")
    ax.set_ylabel("Number of ratings")
    ax.set_title("Distribution of movie ratings")
    _save(fig, "fig_rating_distribution.png")

    fig, ax = plt.subplots(figsize=(7, 4.4))
    top = popular_movies(dataset, top_n=10).iloc[::-1]
    ax.barh(top["label"], top["bayes_avg_rating"], color="#3B82F6")
    ax.set_xlim(3.0, 4.9)
    ax.set_xlabel("Bayesian weighted average rating")
    ax.set_title("Most popular movies (weighted)")
    _save(fig, "fig_top_movies.png")

    fig, ax = plt.subplots(figsize=(7, 4.6))
    genre_stats = dataset.genre_stats.sort_values("num_ratings")
    ax.barh(genre_stats["genre"], genre_stats["num_ratings"], color="#F5C451")
    ax.set_xlabel("Rating events")
    ax.set_title("Genre popularity among rating events")
    _save(fig, "fig_genre_popularity.png")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(dataset.movies["year"].dropna(), bins=30, color="#22D3EE")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Movies")
    ax.set_title("Release-year distribution")
    _save(fig, "fig_release_years.png")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(dataset.user_stats["num_ratings"], bins=30, color="#F472B6")
    ax.set_xlabel("Ratings per user")
    ax.set_ylabel("Users")
    ax.set_title("User activity distribution")
    _save(fig, "fig_user_activity.png")

    fig, ax = plt.subplots(figsize=(7, 4.6))
    merged = dataset.ratings.merge(dataset.movies[["movie_id", "genres"]], on="movie_id", how="left")
    merged = merged.explode("genres")
    merged = merged[merged["genres"].notna() & (merged["genres"] != "unknown")]
    order = merged.groupby("genres")["rating"].size().sort_values(ascending=False).head(12).index
    data = [merged.loc[merged["genres"] == g, "rating"].to_numpy() for g in order]
    box = ax.boxplot(data, labels=list(order), patch_artist=True, showfliers=False)
    for patch, color in zip(box["boxes"], ["#8B5CF6", "#3B82F6", "#F5C451"] * 4):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_ylabel("Rating")
    ax.set_title("Rating distribution across genres")
    _save(fig, "fig_rating_by_genre.png")

    fig, ax = plt.subplots(figsize=(7, 4.0))
    sample = dataset.movie_stats[dataset.movie_stats["num_ratings"] > 0]
    ax.scatter(
        sample["num_ratings"],
        sample["avg_rating"],
        s=10,
        alpha=0.5,
        c=sample["like_rate"],
        cmap="plasma",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Number of ratings (log scale)")
    ax.set_ylabel("Average rating")
    ax.set_title("Quality vs. popularity")
    _save(fig, "fig_quality_popularity.png")

    return written

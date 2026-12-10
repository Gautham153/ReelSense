"""
Shared Streamlit interface layer for ReelSense.

Keeps the page scripts small: theme injection, session-state defaults, data
loading (cached once per session), card rendering, watchlist/feedback helpers
and the recommendation pipeline call live here.
"""

from __future__ import annotations

import html
import json
import textwrap
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

import config
from src import posters, preprocessing
from src.evaluation import load_metrics
from src.preprocessing import Dataset, display_title
from src.recommender import (
    RecommendationPreferences,
    RecommendationResult,
    ReelSenseRecommender,
)

# Streamlit's markdown parser treats lines indented by four spaces as code.
# The HTML templates in this project stay readable in source, so indentation is
# normalised for every ``unsafe_allow_html`` markdown call.
_original_markdown = st.markdown


def _markdown_dedent(body: Any, **kwargs: Any) -> Any:
    if kwargs.get("unsafe_allow_html") and isinstance(body, str):
        lines = textwrap.dedent(body).strip().splitlines()
        # No line may start with 4+ spaces, otherwise Markdown turns it into a
        # code block and the HTML is printed literally.
        body = "\n".join(line.lstrip() for line in lines)
    return _original_markdown(body, **kwargs)


st.markdown = _markdown_dedent  # type: ignore[assignment]


STATE_DEFAULTS: dict[str, Any] = {
    "rs_initialised": True,
    "mode": "new",
    "user_id": 1,
    "favorite_genres": [],
    "disliked_genres": [],
    "pref_min_rating": 3.2,
    "pref_min_year": 1922,
    "pref_max_year": 1998,
    "pref_n_recs": 10,
    "pref_max_per_genre": 0,
    "pref_min_diversity": 0,
    "watched_ids": [],
    "watchlist": {},
    "feedback": {},
    "results": None,
    "results_fingerprint": None,
    "poster_cache": {},
}


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
def inject_theme() -> None:
    try:
        css = config.CSS_PATH.read_text(encoding="utf-8")
    except OSError:
        css = ""
    st.html(f"<style>{css}</style>")
    # Keep the CSS out of Streamlit's markdown tree; st.html does not create
    # an extra empty block or expose the stylesheet as page text.


def _query_state() -> dict[str, Any]:
    """Read shared preferences from the URL so links survive a page reload."""
    params = st.query_params
    state: dict[str, Any] = {}
    try:
        if "mode" in params and params["mode"] in ("new", "existing"):
            state["mode"] = params["mode"]
        if "user" in params:
            state["user_id"] = int(params["user"])
        for key, param in (("favorite_genres", "fav"), ("disliked_genres", "dis")):
            if param in params:
                state[key] = [g for g in params[param].split("|") if g]
        for key, param, cast in (
            ("pref_min_rating", "minr", float),
            ("pref_min_year", "y0", int),
            ("pref_max_year", "y1", int),
            ("pref_n_recs", "n", int),
            ("pref_max_per_genre", "cap", int),
            ("pref_min_diversity", "div", int),
        ):
            if param in params:
                state[key] = cast(float(params[param]))
        if "watch" in params:
            state["watched_ids"] = [int(m) for m in params["watch"].split(",") if m]
    except (TypeError, ValueError):
        return {}
    return state


def persist_state() -> None:
    """Mirror the current preferences into the URL query string."""
    st.query_params.update(
        {
            "mode": str(st.session_state.mode),
            "user": str(int(st.session_state.user_id)),
            "fav": "|".join(st.session_state.favorite_genres),
            "dis": "|".join(st.session_state.disliked_genres),
            "minr": f"{float(st.session_state.pref_min_rating):.1f}",
            "y0": str(int(st.session_state.pref_min_year)),
            "y1": str(int(st.session_state.pref_max_year)),
            "n": str(int(st.session_state.pref_n_recs)),
            "cap": str(int(st.session_state.pref_max_per_genre)),
            "div": str(int(st.session_state.pref_min_diversity)),
            "watch": ",".join(str(m) for m in st.session_state.watched_ids),
        }
    )


def init_state() -> None:
    from_url = _query_state()
    for key, value in STATE_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = from_url.get(
                key, value.copy() if isinstance(value, (dict, list)) else value
            )


NAV_PAGES: list[tuple[str, str, str]] = [
    ("Home", "🏠", "pages/0_Home.py"),
    ("Discover", "🍿", "pages/1_Discover.py"),
    ("Personalize", "🎛️", "pages/2_Personalize.py"),
    ("Recommendations", "🎬", "pages/3_Recommendations.py"),
    ("AI Insights", "🧠", "pages/4_AI_Insights.py"),
    ("How It Works", "📚", "pages/5_How_It_Works.py"),
    ("About", "ℹ️", "pages/6_About.py"),
]


def go_to(path: str) -> None:
    """Client-side navigation that preserves the Streamlit session state."""
    st.switch_page(path)


def nav_button(label: str, path: str, icon: str = "", **kwargs: Any) -> None:
    path = path.replace("pages/", "pages/") if path.startswith("pages/") else path
    st.button(
        f"{icon}  {label}".strip(),
        key=f"navbtn_{label}_{abs(hash(path)) % 10_000}",
        on_click=go_to,
        args=(path,),
        width="stretch",
        **kwargs,
    )


def sidebar_brand(active: str | None = None) -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="rs-sidebar-brand">
              <div class="rs-logo">🎬</div>
              <div>
                <div class="rs-logo-text">ReelSense</div>
                <div class="rs-logo-sub">Discover what you'll love</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for label, icon, path in NAV_PAGES:
            st.button(
                f"{icon}  {label}",
                key=f"rs_nav_{label}",
                type="primary" if label == active else "secondary",
                on_click=go_to,
                args=(path,),
                width="stretch",
            )


def sidebar_footer() -> None:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="rs-sidebar-footer">
              <b>MovieLens 100K</b><br />
              {len(st.session_state.get("watchlist", {}))} in watchlist ·
              {len(st.session_state.get("feedback", {}))} rated<br /><br />
              Bayesian Reasoning + CSP<br />
              <span style="opacity:.65">AL23311 · Artificial Intelligence</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


@st.cache_resource(show_spinner=False)
def _load_resources_cached() -> tuple[Dataset, ReelSenseRecommender]:
    dataset = preprocessing.build_dataset()
    recommender = ReelSenseRecommender(dataset)
    return dataset, recommender


def bootstrap(page_title: str, icon: str = "🎬") -> tuple[Dataset | None, ReelSenseRecommender | None, str | None]:
    """Inject the theme, load resources and render the shared sidebar.

    Page configuration is owned by ``app.py`` (the ``st.navigation`` router), so
    it is intentionally not repeated here.
    """
    del icon  # kept for a readable call signature in the pages
    inject_theme()
    init_state()
    sidebar_brand(page_title)

    dataset, recommender, error = None, None, None
    try:
        with st.spinner("Preparing the ReelSense catalogue…"):
            dataset, recommender = _load_resources_cached()
    except Exception as exc:  # pragma: no cover - depends on local files/network
        error = str(exc)

    sidebar_footer()
    if error:
        error_state(
            "The dataset could not be loaded",
            error,
        )
    return dataset, recommender, error


def footer() -> None:
    # Persist preferences once the page has processed this run's widgets, so
    # navigation (and shared links) keep the same profile and filters.
    persist_state()
    st.markdown(
        """
        <div class="rs-footer">
          <div><b>ReelSense</b> — Discover what you'll love.</div>
          <div>Bayesian Reasoning · Constraint Satisfaction Problem · Streamlit</div>
          <div>Data: MovieLens 100K, GroupLens Research</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------
def preferences() -> RecommendationPreferences:
    return RecommendationPreferences(
        favorite_genres=list(st.session_state.favorite_genres),
        disliked_genres=list(st.session_state.disliked_genres),
        min_rating=float(st.session_state.pref_min_rating),
        min_year=int(st.session_state.pref_min_year),
        max_year=int(st.session_state.pref_max_year),
        n_recommendations=int(st.session_state.pref_n_recs),
        watched_movie_ids=set(st.session_state.watched_ids),
        max_per_genre=(
            int(st.session_state.pref_max_per_genre)
            if int(st.session_state.pref_max_per_genre) > 0
            else None
        ),
        min_genre_diversity=(
            int(st.session_state.pref_min_diversity)
            if int(st.session_state.pref_min_diversity) > 0
            else None
        ),
    )


def watched_ids_for(dataset: Dataset, recommender: ReelSenseRecommender) -> set[int]:
    """Watched set = the user's own history (existing user) plus manual picks."""
    manual = set(st.session_state.watched_ids)
    if st.session_state.mode == "existing":
        try:
            profile = recommender.profile_for_user(int(st.session_state.user_id))
            return manual | profile.watched
        except ValueError:
            return manual
    return manual


def profile_for(recommender: ReelSenseRecommender):
    if st.session_state.mode == "existing":
        return recommender.profile_for_user(int(st.session_state.user_id))
    favorites = list(st.session_state.favorite_genres)
    if not favorites:
        return None
    return recommender.profile_from_preferences(
        favorites, list(st.session_state.disliked_genres), label="New viewer"
    )


def fingerprint(prefs: RecommendationPreferences, profile_label: str) -> str:
    payload = {
        "profile": profile_label,
        "f": sorted(prefs.favorite_genres),
        "d": sorted(prefs.disliked_genres),
        "r": round(prefs.min_rating, 3),
        "y": (prefs.min_year, prefs.max_year),
        "n": prefs.n_recommendations,
        "w": len(prefs.watched_movie_ids),
        "cap": prefs.max_per_genre,
        "div": prefs.min_genre_diversity,
    }
    return json.dumps(payload, sort_keys=True)


def recommendation_result(
    recommender: ReelSenseRecommender, force: bool = False
) -> tuple[RecommendationResult | None, list[str], list[str]]:
    """Compute (or reuse) recommendations for the current preferences."""
    prefs = preferences()
    prefs.watched_movie_ids = watched_ids_for(
        recommender.dataset, recommender
    )
    errors, warnings = prefs.validate(recommender.dataset)

    profile = profile_for(recommender)
    if profile is None:
        return None, errors, warnings + ["Select at least one favourite genre to begin."]
    if errors:
        return None, errors, warnings

    key = fingerprint(prefs, profile.label)
    cached = st.session_state.get("results")
    if not force and cached is not None and st.session_state.get("results_fingerprint") == key:
        return cached, errors, warnings

    with st.spinner("Running Bayesian scoring and constraint search…"):
        result = recommender.recommend(profile, prefs)
    st.session_state["results"] = result
    st.session_state["results_fingerprint"] = key
    return result, errors, warnings


def metrics() -> dict | None:
    return load_metrics()


# ---------------------------------------------------------------------------
# HTML building blocks
# ---------------------------------------------------------------------------
def stars(avg_rating: float) -> str:
    full = int(round(float(avg_rating)))
    full = max(1, min(5, full))
    return "★" * full + "☆" * (5 - full)


def section_header(kicker: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f"""
        <div class="rs-section">
          <div class="kicker">{html.escape(kicker)}</div>
          <h2>{html.escape(title)}</h2>
          {f'<p>{html.escape(subtitle)}</p>' if subtitle else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero() -> None:
    st.markdown(
        """
        <div class="rs-hero rs-rise">
          <div class="rs-eyebrow">ReelSense · AI Movie Discovery</div>
          <h1>Find the film you<br />didn't know you needed.</h1>
          <p class="rs-lede">
            A recommendation engine that reasons like a statistician and decides like a
            planner. Bayesian preference modelling estimates how much you will like each
            film; a constraint solver guarantees every pick fits your mood, era and taste.
            No black boxes, no paid APIs.
          </p>
          <div class="rs-hero-badges">
            <span class="rs-badge"><b>Bayesian</b> Bernoulli Naive Bayes + Beta priors</span>
            <span class="rs-badge"><b>CSP</b> backtracking + forward checking</span>
            <span class="rs-badge"><b>100K</b> real MovieLens ratings</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def stat_tiles(items: list[tuple[str, str, str]], tone: str = "") -> None:
    tiles = "".join(
        f"""
        <div class="rs-stat {tone}">
          <div class="label">{html.escape(label)}</div>
          <div class="value">{html.escape(value)}</div>
          <div class="hint">{html.escape(hint)}</div>
        </div>
        """
        for label, value, hint in items
    )
    st.markdown(f'<div class="rs-stats">{tiles}</div>', unsafe_allow_html=True)


def panel(title: str, body_html: str) -> None:
    body_html = textwrap.dedent(body_html).strip()
    st.markdown(
        f'<div class="rs-panel"><h4>{html.escape(title)}</h4>{body_html}</div>',
        unsafe_allow_html=True,
    )


def empty_state(title: str, message: str, icon: str = "🎬") -> None:
    st.markdown(
        f"""
        <div class="rs-empty">
          <div class="icon">{icon}</div>
          <h3>{html.escape(title)}</h3>
          <p>{html.escape(message)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def error_state(title: str, message: str) -> None:
    st.markdown(
        f'<div class="rs-alert"><b>{html.escape(title)}</b><br />'
        f"{html.escape(message).replace(chr(10), '<br />')}</div>",
        unsafe_allow_html=True,
    )


def info_state(message: str) -> None:
    st.markdown(f'<div class="rs-alert info">{html.escape(message)}</div>', unsafe_allow_html=True)


def poster_for(title: str, genres: list[str], year: float | None, movie_id: int) -> str:
    cache = st.session_state.get("poster_cache", {})
    url = posters.poster_url(title, genres, year, movie_id, cache=cache)
    st.session_state["poster_cache"] = cache
    return url


# ---------------------------------------------------------------------------
# Movie cards
# ---------------------------------------------------------------------------
def card_html(
    *,
    title: str,
    year: float | None,
    genres: list[str],
    avg_rating: float,
    num_ratings: int,
    probability: float,
    reason: str,
    movie_id: int,
    rank: int | None = None,
) -> str:
    poster = poster_for(title, genres, year, movie_id)
    year_text = f"{int(year)}" if year is not None and year == year else "Year n/a"
    genre_chips = "".join(
        f'<span class="rs-chip">{html.escape(genre)}</span>' for genre in genres[:3]
    )
    rank_html = f'<div class="rs-rank">#{rank}</div>' if rank else ""
    return f"""
    <div class="rs-card rs-rise">
      <div class="rs-card-media">
        <img src="{poster}" alt="{html.escape(title)} poster" loading="lazy" />
        {rank_html}
        <div class="rs-prob-badge">{probability * 100:.1f}% match</div>
      </div>
      <div class="rs-card-body">
        <div class="rs-title">{html.escape(title)}</div>
        <div class="rs-meta">
          <span>{year_text}</span><span>·</span>
          <span class="rs-stars">{stars(avg_rating)}</span>
          <span>{avg_rating:.2f}</span>
        </div>
        <div class="rs-meta"><span>{num_ratings:,} ratings</span></div>
        <div class="rs-chips">{genre_chips}</div>
        <div class="rs-prob">
          <div class="rs-prob-head"><span>P(like)</span><span>{probability:.3f}</span></div>
          <div class="rs-prob-track"><div class="rs-prob-fill" style="width:{max(2.0, probability * 100):.1f}%"></div></div>
        </div>
        <div class="rs-reason">{html.escape(reason)}</div>
      </div>
    </div>
    """


def simple_card_html(
    title: str,
    year: float | None,
    genres: list[str],
    avg_rating: float,
    num_ratings: int,
    movie_id: int,
    footer: str | None = None,
) -> str:
    poster = poster_for(title, genres, year, movie_id)
    year_text = f"{int(year)}" if year is not None and year == year else "—"
    chips = "".join(f'<span class="rs-chip">{html.escape(g)}</span>' for g in genres[:2])
    return f"""
    <div class="rs-card rs-rise-2">
      <div class="rs-card-media">
        <img src="{poster}" alt="{html.escape(title)} poster" loading="lazy" />
      </div>
      <div class="rs-card-body">
        <div class="rs-title">{html.escape(title)}</div>
        <div class="rs-meta">
          <span>{year_text}</span><span>·</span>
          <span class="rs-stars">{stars(avg_rating)}</span><span>{avg_rating:.2f}</span>
        </div>
        <div class="rs-chips">{chips}</div>
        {f'<div class="rs-reason">{footer}</div>' if footer else ''}
      </div>
    </div>
    """


def compact_card_html(
    title: str,
    year: float | None,
    genres: list[str],
    avg_rating: float,
    num_ratings: int,
    movie_id: int,
    right: str = "",
) -> str:
    poster = poster_for(title, genres, year, movie_id)
    year_text = str(int(year)) if year is not None and year == year else "—"
    return f"""
    <div class="rs-list-card">
      <div class="rs-list-poster"><img src="{poster}" alt="" loading="lazy" /></div>
      <div class="rs-list-main">
        <div class="rs-list-title">{html.escape(title)}</div>
        <div class="rs-list-sub">{year_text} · {html.escape(', '.join(genres[:2]))} · ★ {avg_rating:.2f} ·
          {num_ratings:,} ratings</div>
      </div>
      <div class="rs-mini-prob">{right}</div>
    </div>
    """


# ---------------------------------------------------------------------------
# Watchlist & feedback
# ---------------------------------------------------------------------------
def in_watchlist(movie_id: int) -> bool:
    return str(movie_id) in st.session_state.watchlist


def toggle_watchlist(movie_id: int, title: str, year: float | None, genres: list[str]) -> None:
    key = str(movie_id)
    if key in st.session_state.watchlist:
        del st.session_state.watchlist[key]
        st.toast(f"Removed {title} from your watchlist")
    else:
        st.session_state.watchlist[key] = {
            "title": title,
            "year": None if year is None or year != year else int(year),
            "genres": list(genres),
        }
        st.toast(f"Added {title} to your watchlist")
    st.rerun()


def feedback_for(movie_id: int) -> str | None:
    return st.session_state.feedback.get(str(movie_id))


def set_feedback(movie_id: int, title: str, value: str) -> None:
    st.session_state.feedback[str(movie_id)] = value
    label = "liked" if value == "like" else "marked as not for you"
    st.toast(f"{title} {label}")
    st.rerun()


def card_actions(movie_id: int, title: str, year: float | None, genres: list[str], key_prefix: str) -> None:
    saved = in_watchlist(movie_id)
    current = feedback_for(movie_id)
    columns = st.columns([1.2, 1, 1])
    with columns[0]:
        st.button(
            "✓ In watchlist" if saved else "＋ Watchlist",
            key=f"{key_prefix}_wl_{movie_id}",
            width="stretch",
            on_click=toggle_watchlist,
            args=(movie_id, title, year, genres),
        )
    with columns[1]:
        st.button(
            "👍" if current != "like" else "👍 Liked",
            key=f"{key_prefix}_like_{movie_id}",
            width="stretch",
            on_click=set_feedback,
            args=(movie_id, title, "like"),
        )
    with columns[2]:
        st.button(
            "👎" if current != "dislike" else "👎 Not for me",
            key=f"{key_prefix}_dis_{movie_id}",
            width="stretch",
            on_click=set_feedback,
            args=(movie_id, title, "dislike"),
        )


# ---------------------------------------------------------------------------
# Shared renderers
# ---------------------------------------------------------------------------
def render_recommendations(
    result: RecommendationResult, key_prefix: str = "rec", columns: int = 3
) -> None:
    if not result.recommendations:
        empty_state(
            "No movie satisfies every constraint",
            result.message or "Relax the filters in Personalize and try again.",
            icon="🧩",
        )
        return
    for start in range(0, len(result.recommendations), columns):
        chunk = result.recommendations[start : start + columns]
        cols = st.columns(columns, gap="medium")
        for column, rec in zip(cols, chunk):
            with column:
                st.markdown(
                    card_html(
                        title=rec.title,
                        year=rec.year,
                        genres=rec.genres,
                        avg_rating=rec.avg_rating,
                        num_ratings=rec.num_ratings,
                        probability=rec.probability,
                        reason=rec.reason,
                        movie_id=rec.movie_id,
                        rank=rec.slot,
                    ),
                    unsafe_allow_html=True,
                )
                card_actions(rec.movie_id, rec.title, rec.year, rec.genres, key_prefix)


def render_compact_list(
    frame: pd.DataFrame,
    right_column: str | None = None,
    right_format: str = "",
    key_prefix: str = "list",
    max_items: int = 10,
) -> None:
    for _, row in frame.head(max_items).iterrows():
        right = ""
        if right_column and right_column in frame.columns:
            value = row[right_column]
            right = right_format.format(value=value)
        st.markdown(
            compact_card_html(
                title=display_title(row["title"]),
                year=row.get("year"),
                genres=list(row.get("genres") or []),
                avg_rating=float(row.get("avg_rating", 0)),
                num_ratings=int(row.get("num_ratings", 0)),
                movie_id=int(row["movie_id"]),
                right=right,
            ),
            unsafe_allow_html=True,
        )


def grid_of_cards(frame: pd.DataFrame, columns: int = 4, key_prefix: str = "grid") -> None:
    rows = frame.reset_index(drop=True)
    for start in range(0, len(rows), columns):
        cols = st.columns(columns, gap="medium")
        for column, (_, row) in zip(cols, rows.iloc[start : start + columns].iterrows()):
            with column:
                st.markdown(
                    simple_card_html(
                        title=display_title(row["title"]),
                        year=row.get("year"),
                        genres=list(row.get("genres") or []),
                        avg_rating=float(row.get("avg_rating", 0)),
                        num_ratings=int(row.get("num_ratings", 0)),
                        movie_id=int(row["movie_id"]),
                    ),
                    unsafe_allow_html=True,
                )


def format_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def format_num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return default if not np.isfinite(result) else result

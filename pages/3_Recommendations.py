"""ReelSense — Recommendations, watchlist and feedback."""

from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

import config
from src import ui

dataset, recommender, error = ui.bootstrap("Recommendations", icon="🎬")
if error or dataset is None or recommender is None:
    st.stop()

ui.section_header(
    "Recommendations",
    "Your cinematic shortlist",
    "Bayesian probabilities rank every eligible film; the constraint solver picks a valid, "
    "distinct set that respects all of your filters.",
)

profile = ui.profile_for(recommender)
if profile is None:
    ui.empty_state(
        "No taste profile yet",
        "Choose a few favourite genres (or sign in as an existing MovieLens viewer) so the "
        "Bayesian model has something to reason with.",
        icon="🎛️",
    )
    ui.nav_button("Open Personalize", "pages/2_Personalize.py", "🎛️")
    st.stop()

result, errors, warnings = ui.recommendation_result(recommender)

if errors:
    ui.error_state("Your preference set needs attention", "\n".join(errors))
    ui.nav_button("Fix preferences", "pages/2_Personalize.py", "🎛️")
    st.stop()

for warning in warnings:
    st.warning(warning, icon="⚠️")

if result is None:
    st.stop()

stats = result.csp.stats
ui.stat_tiles(
    [
        ("Eligible", f"{stats.filtered_domain_size:,}", f"of {stats.initial_domain_size:,} rated films"),
        ("Assigned slots", f"{len(result.recommendations)}", f"of {stats.variables} requested"),
        ("Mean P(like)", f"{(sum(r.probability for r in result.recommendations) / len(result.recommendations)):.3f}" if result.recommendations else "—", "posterior probability"),
        ("CSP search", f"{stats.nodes_expanded}", f"{stats.backtracks} backtracks"),
    ]
)

if not result.recommendations:
    ui.empty_state(
        "No valid combination exists",
        result.message or "The constraints are too tight for the catalogue. Relax a filter.",
        icon="🧩",
    )
    with st.expander("What the solver reported", expanded=True):
        for step in result.funnel:
            st.write(f"**{step.name}** — {step.before:,} → {step.after:,} (−{step.removed:,})")
        st.write(result.message)
    ui.nav_button("Relax preferences", "pages/2_Personalize.py", "🎛️")
    st.stop()

tabs = st.tabs(["🎬 Shortlist", "🎟️ Watchlist", "💬 Your feedback", "🧠 Why these picks"])

# ---------------------------------------------------------------------------
# Shortlist
# ---------------------------------------------------------------------------
with tabs[0]:
    controls = st.columns([1.2, 1.6, 1.2])
    with controls[0]:
        sort_by = st.selectbox(
            "Sort by",
            ["Best match", "Highest rating", "Most rated", "Newest", "Title A–Z"],
            key="rec_sort",
        )
    all_genres = sorted({genre for rec in result.recommendations for genre in rec.genres})
    with controls[1]:
        genre_filter = st.multiselect(
            "Filter by genre", options=all_genres, default=[], key="rec_genres"
        )
    with controls[2]:
        layout = st.radio("Layout", ["Cards", "Compact"], horizontal=True, key="rec_layout")

    shown = [
        rec
        for rec in result.recommendations
        if not genre_filter or any(genre in rec.genres for genre in genre_filter)
    ]
    if sort_by == "Highest rating":
        shown.sort(key=lambda rec: -rec.avg_rating)
    elif sort_by == "Most rated":
        shown.sort(key=lambda rec: -rec.num_ratings)
    elif sort_by == "Newest":
        shown.sort(key=lambda rec: (-(rec.year if rec.year == rec.year else 0)))
    elif sort_by == "Title A–Z":
        shown.sort(key=lambda rec: rec.title.lower())

    if not shown:
        ui.empty_state(
            "No recommendation matches that genre filter",
            "Clear the filter to see the full shortlist.",
            icon="🔍",
        )
    elif layout == "Cards":
        ui.render_recommendations(
            type(result)(**{**result.__dict__, "recommendations": shown}),
            key_prefix="rec_page",
            columns=3,
        )
    else:
        for rec in shown:
            card_col, action_col = st.columns([5, 1.1])
            with card_col:
                st.markdown(
                    ui.compact_card_html(
                        title=rec.title,
                        year=rec.year,
                        genres=rec.genres,
                        avg_rating=rec.avg_rating,
                        num_ratings=rec.num_ratings,
                        movie_id=rec.movie_id,
                        right=f"{rec.percent:.1f}%",
                    ),
                    unsafe_allow_html=True,
                )
            with action_col:
                saved = ui.in_watchlist(rec.movie_id)
                st.button(
                    "✓ Held" if saved else "＋ Save",
                    key=f"compact_wl_{rec.movie_id}",
                    width="stretch",
                    on_click=ui.toggle_watchlist,
                    args=(rec.movie_id, rec.title, rec.year, rec.genres),
                )

    with st.expander("Constraint report"):
        st.caption(
            f"Search visited {stats.nodes_expanded} nodes and backtracked {stats.backtracks} "
            f"times in {stats.elapsed_ms:.1f} ms. {stats.forward_checks:,} forward checks ran."
        )
        funnel_rows = [
            {
                "Constraint": step.name,
                "Rule": step.description,
                "Before": step.before,
                "After": step.after,
                "Removed": step.removed,
            }
            for step in result.funnel
        ]
        st.dataframe(funnel_rows, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Watchlist
# ---------------------------------------------------------------------------
with tabs[1]:
    if not st.session_state.watchlist:
        ui.empty_state(
            "Your watchlist is empty",
            "Save any film from Discover or your shortlist and it will wait for you here.",
            icon="🎟️",
        )
    else:
        st.caption(f"{len(st.session_state.watchlist)} film(s) saved in this session.")
        for key, item in list(st.session_state.watchlist.items()):
            movie_id = int(key)
            card_col, remove_col = st.columns([5, 1.1])
            with card_col:
                lookup = dataset.movie_stats.set_index("movie_id")
                avg = float(lookup.loc[movie_id, "avg_rating"]) if movie_id in lookup.index else 0.0
                count = int(lookup.loc[movie_id, "num_ratings"]) if movie_id in lookup.index else 0
                st.markdown(
                    ui.compact_card_html(
                        title=item["title"],
                        year=item.get("year"),
                        genres=item.get("genres", []),
                        avg_rating=avg,
                        num_ratings=count,
                        movie_id=movie_id,
                    ),
                    unsafe_allow_html=True,
                )
            with remove_col:
                st.button(
                    "Remove",
                    key=f"wl_remove_{movie_id}",
                    width="stretch",
                    on_click=ui.toggle_watchlist,
                    args=(movie_id, item["title"], item.get("year"), item.get("genres", [])),
                )

# ---------------------------------------------------------------------------
# Feedback
# ---------------------------------------------------------------------------
with tabs[2]:
    if not st.session_state.feedback:
        ui.empty_state(
            "No feedback yet",
            "Tap 👍 or 👎 on a recommendation — feedback is kept for this session and shown "
            "in AI Insights.",
            icon="💬",
        )
    else:
        lookup = dataset.movie_stats.set_index("movie_id")
        likes = [mid for mid, value in st.session_state.feedback.items() if value == "like"]
        dislikes = [mid for mid, value in st.session_state.feedback.items() if value == "dislike"]
        ui.stat_tiles(
            [
                ("Liked", f"{len(likes)}", "films you enjoyed"),
                ("Disliked", f"{len(dislikes)}", "films to avoid"),
                ("Total", f"{len(st.session_state.feedback)}", "signals this session"),
            ]
        )
        for movie_id, value in st.session_state.feedback.items():
            mid = int(movie_id)
            if mid not in lookup.index:
                continue
            row = lookup.loc[mid]
            st.markdown(
                ui.compact_card_html(
                    title=row["title"],
                    year=row["year"],
                    genres=list(row["genres"]),
                    avg_rating=float(row["avg_rating"]),
                    num_ratings=int(row["num_ratings"]),
                    movie_id=mid,
                    right="👍 liked" if value == "like" else "👎 not for me",
                ),
                unsafe_allow_html=True,
            )
        st.caption(
            "Session feedback is used as a live signal in AI Insights. It is not written back "
            "to the MovieLens dataset."
        )

# ---------------------------------------------------------------------------
# Why these picks
# ---------------------------------------------------------------------------
with tabs[3]:
    options = {f"{rec.title} ({int(rec.year) if rec.year == rec.year else '—'})": rec.movie_id for rec in result.recommendations}
    selection = st.selectbox("Explain a recommendation", options=list(options.keys()), key="explain_pick")
    movie_id = options[selection]
    explanation = recommender.explain(profile, movie_id)

    ui.stat_tiles(
        [
            ("P(like)", f"{explanation['probability']:.3f}", "posterior probability"),
            ("Prior", f"{explanation['prior_probability']:.3f}", "user's base like-rate"),
            ("Genre evidence", f"{explanation['present_lift']:+.2f}", "log-odds"),
            ("Quality evidence", f"{explanation['quality_log_odds']:+.2f}", "log-odds"),
        ]
    )
    st.markdown(f"```text\n{explanation['equation']}\n{explanation['probability_equation']}\n```")

    chart_col, table_col = st.columns([1, 1])
    with chart_col:
        contributions = explanation["genre_table"].set_index("Genre")["Log-odds contribution"]
        contributions = contributions.sort_values()
        figure = go.Figure(
            go.Bar(
                x=contributions.to_numpy(),
                y=contributions.index,
                orientation="h",
                marker_color=[
                    "#F5C451" if value > 0 else "#3B82F6" for value in contributions.to_numpy()
                ],
                hovertemplate="%{y}: %{x:+.3f} log-odds<extra></extra>",
            )
        )
        figure.update_layout(
            **config.PLOTLY_TEMPLATE["layout"],
            height=320,
            title={"text": "Genre evidence for this film", "x": 0.01, "font": {"size": 14}},
            xaxis_title="Log-odds contribution",
            yaxis_title="",
        )
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
    with table_col:
        st.dataframe(explanation["genre_table"], width="stretch", hide_index=True)
        st.caption(
            f"Movie quality {explanation['quality']:.2f} · reach "
            f"{explanation['reach']:.2f} · prior user like-rate "
            f"{profile.like_rate:.3f}"
        )

    with st.expander("The arithmetic, step by step"):
        st.markdown(
            f"""
            1. **Prior log-odds** — the viewer's smoothed like-rate
               `π = {profile.like_rate:.4f}` gives `logit(π) = {explanation['prior_log_odds']:+.4f}`.
            2. **Absent genres** — all genres the film does *not* carry contribute
               `{explanation['absence_offset']:+.4f}`.
            3. **Present genres** — each present genre replaces its absence term with
               `log(θ⁺/θ⁻)`, a net lift summing to `{explanation['present_lift']:+.4f}`.
            4. **Quality** — the Gaussian likelihood ratio of the film's weighted mean rating
               `{explanation['quality']:.3f}` adds `{explanation['quality_log_odds']:+.4f}`.
            5. **Audience reach** — the Gaussian likelihood ratio of `log(1 + votes)`
               `{explanation['reach']:.3f}` adds `{explanation['reach_log_odds']:+.4f}`.
            6. **Posterior** — sigmoid of the total gives
               `P(like) = {explanation['probability']:.4f}`.
            """
        )

ui.footer()

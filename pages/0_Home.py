"""ReelSense — Home."""

from __future__ import annotations

import streamlit as st

from src import eda, ui

dataset, recommender, error = ui.bootstrap("Home")
if error or dataset is None or recommender is None:
    st.stop()

ui.hero()

cta_left, cta_right, cta_spacer = st.columns([1.15, 1.15, 3.2])
with cta_left:
    ui.nav_button("Personalize my taste", "pages/2_Personalize.py", "🎛️")
with cta_right:
    ui.nav_button("Discover movies", "pages/1_Discover.py", "🍿")


ui.stat_tiles(
    [
        ("Ratings", f"{len(dataset.ratings):,}", "real user opinions"),
        ("Movies", f"{len(dataset.movies):,}", f"{int(dataset.movies['year'].min())}–{int(dataset.movies['year'].max())}"),
        ("Viewers", f"{dataset.ratings['user_id'].nunique():,}", "MovieLens 100K"),
        ("Liked share", f"{dataset.global_like_rate:.1%}", "ratings of 4★ or more"),
    ]
)

# ---------------------------------------------------------------------------
# Featured recommendations for the current profile
# ---------------------------------------------------------------------------
ui.section_header(
    "Personalised",
    "Featured for you",
    "Ranked with the user's Bayesian posterior probability and filtered by the constraint solver.",
)

profile = ui.profile_for(recommender)
if profile is None:
    ui.empty_state(
        "Tell ReelSense what you love",
        "Pick a few favourite genres in Personalize — or explore the catalogue as an existing "
        "MovieLens viewer — and this row fills with films chosen for you.",
        icon="✨",
    )
    ui.nav_button("Open Personalize", "pages/2_Personalize.py", "🎛️")
else:
    result, errors, warnings = ui.recommendation_result(recommender)
    if errors:
        ui.error_state("These preferences need attention", "\n".join(errors))
    elif result and result.recommendations:
        top = result.recommendations[:3]
        columns = st.columns(3, gap="medium")
        for column, rec in zip(columns, top):
            with column:
                st.markdown(
                    ui.card_html(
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
        ui.nav_button(
            f"See all {len(result.recommendations)} recommendations",
            "pages/3_Recommendations.py",
            "➡️",
        )
    elif result:
        ui.empty_state(
            "No movie passed every constraint",
            result.message or "Relax the filters in Personalize.",
            icon="🧩",
        )

st.divider()

# ---------------------------------------------------------------------------
# Trending + genre highlights
# ---------------------------------------------------------------------------
left, right = st.columns([1.35, 1], gap="large")

with left:
    ui.section_header(
        "Trending in the catalogue",
        "What everyone is watching",
        "Ranked by the Bayesian weighted average rating — volume matters, not just the mean.",
    )
    trending = recommender.trending(10)
    ui.render_compact_list(
        trending,
        right_column="bayes_avg_rating",
        right_format="{value:.2f} ★",
        key_prefix="home_trending",
    )

with right:
    ui.section_header(
        "Taste landscape",
        "Genres that win hearts",
        "Share of ratings at 4★ or higher for every genre in MovieLens 100K.",
    )
    st.plotly_chart(
        eda.genre_like_rate_chart(dataset),
        width="stretch",
        config={"displayModeBar": False},
    )

ui.section_header(
    "Browse the shelf",
    "Highly rated, widely loved",
    "A quick tour of the catalogue before you personalise.",
)
ui.grid_of_cards(
    recommender.trending(8, min_ratings=150).reset_index(drop=True),
    columns=4,
    key_prefix="home_grid",
)

ui.panel(
    "Why two algorithms instead of one?",
    """
    <p><b>Bayesian Reasoning</b> answers <i>how much will this viewer like this film?</i> —
    every prediction is a posterior probability built from genre likelihoods, Beta-Binomial
    smoothing and the viewer's own rating history.</p>
    <p><b>Constraint Satisfaction</b> answers <i>which combination of films is actually
    valid?</i> — selected genres, year range, rating floor, watched titles, duplicates and
    genre balance are hard constraints solved by backtracking with forward checking.</p>
    """,
)

ui.footer()

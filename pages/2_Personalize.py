"""ReelSense — Personalize preferences."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from src import ui

dataset, recommender, error = ui.bootstrap("Personalize", icon="🎛️")
if error or dataset is None or recommender is None:
    st.stop()

ui.section_header(
    "Personalize",
    "Tune the engine to your taste",
    "These settings are hard constraints for the CSP and shape the Bayesian prior. "
    "Everything is stored in your session — no account required.",
)

left, right = st.columns([1.25, 1], gap="large")

with left:
    mode = st.radio(
        "How should ReelSense learn your taste?",
        options=["new", "existing"],
        format_func=lambda value: (
            "I'm new — use the genres I pick"
            if value == "new"
            else "I'm an existing MovieLens viewer"
        ),
        horizontal=True,
        key="mode",
    )

    if mode == "existing":
        user_options = recommender.user_options()
        stats = dataset.user_stats.set_index("user_id")
        user_id = st.selectbox(
            "Choose your MovieLens user ID",
            options=user_options,
            index=user_options.index(int(st.session_state.user_id))
            if int(st.session_state.user_id) in user_options
            else 0,
            key="user_id",
            format_func=lambda uid: (
                f"User {uid} · {int(stats.loc[uid, 'num_ratings'])} ratings · "
                f"{stats.loc[uid, 'like_rate']:.0%} liked"
                if uid in stats.index
                else f"User {uid}"
            ),
        )
        try:
            profile = recommender.profile_for_user(int(user_id))
            st.caption(
                f"Learned from {profile.n_ratings} training ratings · "
                f"personal prior P(like) = {profile.like_rate:.3f} · "
                f"{len(profile.watched)} films will be treated as watched"
            )
        except ValueError:
            profile = None
    else:
        profile = None
        st.caption(
            "Pick genres below. ReelSense injects them as pseudo-observations and still "
            "applies the same Beta-Binomial smoothing, so the probabilities stay calibrated."
        )

    favourite = st.multiselect(
        "Favourite genres",
        options=config.GENRES,
        key="favorite_genres",
        placeholder="Choose one or more genres",
        help="A movie must belong to at least one of these genres to be eligible.",
    )
    disliked = st.multiselect(
        "Genres to avoid",
        options=[genre for genre in config.GENRES if genre not in favourite],
        key="disliked_genres",
        placeholder="Optional",
        help="Any movie with one of these genres is removed by the constraint solver.",
    )

    st.markdown("##### Quality and era")
    st.slider(
        "Minimum average rating",
        min_value=1.0,
        max_value=5.0,
        step=0.1,
        key="pref_min_rating",
        help="Average MovieLens rating a movie needs before it becomes eligible.",
    )
    year_bounds = (
        int(dataset.movies["year"].min()),
        int(dataset.movies["year"].max()),
    )
    years = st.slider(
        "Release-year range",
        min_value=year_bounds[0],
        max_value=year_bounds[1],
        step=1,
        key=("year_widget"),
        value=(int(st.session_state.pref_min_year), int(st.session_state.pref_max_year)),
    )
    st.session_state.pref_min_year, st.session_state.pref_max_year = int(years[0]), int(years[1])

    st.markdown("##### Recommendation mix")
    st.slider(
        "Number of recommendations",
        min_value=config.MIN_N_RECOMMENDATIONS,
        max_value=config.MAX_N_RECOMMENDATIONS,
        key="pref_n_recs",
    )
    st.slider(
        "Max films sharing a genre (0 = no cap)",
        min_value=0,
        max_value=int(config.MAX_N_RECOMMENDATIONS),
        key="pref_max_per_genre",
        help="A global cardinality constraint in the CSP. 0 disables the cap.",
    )
    st.slider(
        "Minimum distinct genres (0 = off)",
        min_value=0,
        max_value=int(config.MAX_N_RECOMMENDATIONS),
        key="pref_min_diversity",
        help="Forces the recommendation set to cover a range of genres.",
    )

    popular = dataset.movie_stats.sort_values("num_ratings", ascending=False).head(400)
    label_to_id = {
        f"{row.title} ({int(row.year)})" if row.year == row.year else row.title: int(row.movie_id)
        for row in popular.itertuples()
    }
    id_to_label = {value: key for key, value in label_to_id.items()}
    current_labels = [id_to_label[mid] for mid in st.session_state.watched_ids if mid in id_to_label]
    picked = st.multiselect(
        "Already watched (optional, 400 most-rated films)",
        options=list(label_to_id.keys()),
        default=current_labels,
        placeholder="Search the most popular films",
        help="Watched films are excluded by a hard constraint and never recommended back.",
    )
    st.session_state.watched_ids = [label_to_id[label] for label in picked]

with right:
    st.markdown("<div style='height:.2rem'></div>", unsafe_allow_html=True)
    prefs = ui.preferences()
    prefs.watched_movie_ids = ui.watched_ids_for(dataset, recommender)
    errors, warnings = prefs.validate(dataset)

    if errors:
        ui.error_state("Fix these before generating", "\n".join(errors))
    elif warnings:
        for warning in warnings:
            st.warning(warning, icon="⚠️")
    else:
        st.success("Preference set is valid.", icon="✅")

    # Quick eligibility preview (the CSP applies the same filters).
    pool = dataset.movie_stats[dataset.movie_stats["num_ratings"] > 0]
    after_year = pool[pool["year"].between(prefs.min_year, prefs.max_year)]
    after_rating = after_year[after_year["avg_rating"] >= prefs.min_rating]
    if prefs.favorite_genres:
        after_genre = after_rating[
            after_rating["genres"].apply(
                lambda gs: any(g in gs for g in prefs.favorite_genres)
            )
        ]
    else:
        after_genre = after_rating
    if prefs.disliked_genres:
        after_disliked = after_genre[
            ~after_genre["genres"].apply(
                lambda gs: any(g in gs for g in prefs.disliked_genres)
            )
        ]
    else:
        after_disliked = after_genre
    after_watched = after_disliked[~after_disliked["movie_id"].isin(prefs.watched_movie_ids)]

    ui.stat_tiles(
        [
            ("Catalogue", f"{len(pool):,}", "rated movies"),
            ("Eligible", f"{len(after_watched):,}", "after hard filters"),
            ("Slots", f"{prefs.n_recommendations}", "CSP variables"),
            ("Prior", f"{(ui.profile_for(recommender).like_rate if ui.profile_for(recommender) else dataset.global_like_rate):.3f}", "P(like)"),
        ]
    )

    with st.container(border=True):
        st.markdown("**Candidate funnel**")
        st.caption(
            f"{len(pool):,} movies → {len(after_year):,} in era → "
            f"{len(after_rating):,} meet rating floor → {len(after_genre):,} genre match → "
            f"{len(after_disliked):,} after avoiding disliked genres → "
            f"{len(after_watched):,} excluding watched"
        )
        if len(after_watched) < prefs.n_recommendations:
            st.warning(
                "Fewer eligible movies than slots. The CSP will report infeasibility — "
                "relax the rating floor or widen the years.",
                icon="🧩",
            )

    if profile is not None:
        ui.section_header("Your learned profile", "Strongest genre signals")
        table = profile.genre_table().head(8)
        chart_data = table.set_index("Genre")["Naive Bayes weight"].sort_values()
        figure = px.bar(
            x=chart_data.to_numpy(),
            y=chart_data.index,
            orientation="h",
            labels={"x": "Naive Bayes log-odds weight", "y": ""},
            color=chart_data.to_numpy(),
            color_continuous_scale=[[0, "#3B82F6"], [0.5, "#8B5CF6"], [1, "#F5C451"]],
        )
        figure.update_layout(**config.PLOTLY_TEMPLATE["layout"], height=300, showlegend=False)
        figure.update_layout(coloraxis_showscale=False)
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
        st.dataframe(
            table[["Genre", "Movies rated", "Personal P(like | genre)", "Global P(like | genre)"]],
            width="stretch",
            hide_index=True,
        )
    else:
        ui.panel(
            "Cold start? Still Bayesian.",
            """
            <p>A new viewer has no ratings, so the model starts from the global prior and
            updates it with the genres you select as pseudo-observations:</p>
            <div class="rs-formula">θ(g|like) = (n₊(g) + m·θ_global(g|like)) / (n₊ + m)
P(like | movie) = σ( logit(π_u) + Σ x_g·w_g + quality + reach )</div>
            <p>The same formula that serves a 700-rating veteran serves a first-time user;
            only the evidence differs.</p>
            """,
        )

button_left, button_right = st.columns([1, 3])
with button_left:
    if st.button("Save & build recommendations", type="primary", width="stretch"):
        st.session_state["results_fingerprint"] = None
        st.toast("Preferences saved — building your list")
with button_right:
    ui.nav_button("Go to Recommendations", "pages/3_Recommendations.py", "➡️")

ui.footer()

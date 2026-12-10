"""ReelSense — Discover the catalogue."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from src import ui

dataset, recommender, error = ui.bootstrap("Discover", icon="🍿")
if error or dataset is None or recommender is None:
    st.stop()

ui.section_header(
    "Catalogue",
    "Discover the shelf",
    f"Browse all {len(dataset.movies):,} films in MovieLens 100K, filtered the way you like.",
)

with st.container(border=True):
    row1 = st.columns([2.2, 1.2, 1.2])
    with row1[0]:
        query = st.text_input("Search by title", placeholder="e.g. Star Wars, Godfather, Toy Story")
    with row1[1]:
        genre_pick = st.multiselect(
            "Genres (any of)", options=config.GENRES, default=[], key="disc_genres"
        )
    with row1[2]:
        sort_by = st.selectbox(
            "Sort by",
            [
                "Weighted rating",
                "Average rating",
                "Popularity",
                "Newest first",
                "Oldest first",
                "Title A–Z",
            ],
            key="disc_sort",
        )

    row2 = st.columns([1.6, 1.6, 1])
    with row2[0]:
        year_range = st.slider(
            "Release years",
            min_value=int(dataset.movies["year"].min()),
            max_value=int(dataset.movies["year"].max()),
            value=(1970, int(dataset.movies["year"].max())),
            key="disc_years",
        )
    with row2[1]:
        min_rating = st.slider(
            "Minimum average rating", 1.0, 5.0, 3.0, 0.1, key="disc_min_rating"
        )
    with row2[2]:
        per_page = st.selectbox("Films per page", [12, 20, 40], index=1, key="disc_per_page")


catalogue = dataset.movie_stats.copy()
catalogue = catalogue[catalogue["num_ratings"] > 0]

if query.strip():
    catalogue = catalogue[catalogue["title"].str.contains(query.strip(), case=False, na=False)]
if genre_pick:
    catalogue = catalogue[catalogue["genres"].apply(lambda gs: any(g in gs for g in genre_pick))]
catalogue = catalogue[
    catalogue["year"].between(year_range[0], year_range[1], inclusive="both")
    & (catalogue["avg_rating"] >= min_rating)
]

sort_map = {
    "Weighted rating": ("bayes_avg_rating", False),
    "Average rating": ("avg_rating", False),
    "Popularity": ("num_ratings", False),
    "Newest first": ("year", False),
    "Oldest first": ("year", True),
    "Title A–Z": ("title", True),
}
column, ascending = sort_map[sort_by]
catalogue = catalogue.sort_values(
    [column, "num_ratings"], ascending=[ascending, False]
).reset_index(drop=True)

ui.stat_tiles(
    [
        ("Matches", f"{len(catalogue):,}", "films meet your filters"),
        ("Average", f"{catalogue['avg_rating'].mean():.2f}" if len(catalogue) else "—", "mean dataset rating"),
        ("Median votes", f"{int(catalogue['num_ratings'].median()):,}" if len(catalogue) else "—", "ratings per film"),
        ("Watchlist", f"{len(st.session_state.watchlist)}", "saved for later"),
    ]
)

if catalogue.empty:
    ui.empty_state(
        "Nothing matches those filters",
        "Widen the release-year range, lower the minimum rating, or clear the genre filter.",
        icon="🔍",
    )
    st.stop()

pages = max(1, (len(catalogue) + per_page - 1) // per_page)
page_number = st.number_input(
    f"Page (1 of {pages})", min_value=1, max_value=pages, value=1, step=1, key="disc_page"
)
start = (int(page_number) - 1) * per_page
page = catalogue.iloc[start : start + per_page]

left, right = st.columns([2.6, 1], gap="large")

with left:
    st.caption(f"Showing {start + 1}–{min(start + per_page, len(catalogue))} of {len(catalogue):,}")
    for _, movie in page.iterrows():
        card_col, action_col = st.columns([5.2, 1])
        with card_col:
            genres = list(movie["genres"]) if isinstance(movie["genres"], list) else []
            st.markdown(
                ui.compact_card_html(
                    title=movie["title"],
                    year=movie["year"],
                    genres=[g for g in genres if g != "unknown"],
                    avg_rating=float(movie["avg_rating"]),
                    num_ratings=int(movie["num_ratings"]),
                    movie_id=int(movie["movie_id"]),
                    right=f"{movie['bayes_avg_rating']:.2f} ★",
                ),
                unsafe_allow_html=True,
            )
        with action_col:
            saved = ui.in_watchlist(int(movie["movie_id"]))
            st.button(
                "✓ Saved" if saved else "＋ Save",
                key=f"disc_wl_{int(movie['movie_id'])}",
                width="stretch",
                on_click=ui.toggle_watchlist,
                args=(
                    int(movie["movie_id"]),
                    str(movie["title"]),
                    movie["year"],
                    list(movie["genres"]) if isinstance(movie["genres"], list) else [],
                ),
            )

with right:
    ui.section_header("Highlights", "Genre leaders")
    leaders = (
        dataset.genre_stats.sort_values("like_rate", ascending=False).head(6)
    )
    for _, genre_row in leaders.iterrows():
        st.markdown(
            f"""
            <div class="rs-panel" style="padding:.85rem 1rem;margin:.55rem 0;">
              <div style="display:flex;justify-content:space-between;align-items:baseline;">
                <b style="font-size:.9rem;">{genre_row['genre']}</b>
                <span style="color:#F5C451;font-size:.85rem;">{genre_row['like_rate']:.0%}</span>
              </div>
              <div class="rs-note">{int(genre_row['num_ratings']):,} ratings ·
                {int(genre_row['unique_movies']):,} films · avg {genre_row['avg_rating']:.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.session_state.watchlist:
        ui.nav_button("Open watchlist", "pages/3_Recommendations.py", "🎟️")
    ui.nav_button("Tune my preferences", "pages/2_Personalize.py", "🎛️")

ui.footer()

"""ReelSense — About the project."""

from __future__ import annotations

from importlib import metadata

import pandas as pd
import streamlit as st

import config
from src import ui

dataset, recommender, error = ui.bootstrap("About", icon="ℹ️")
if error or dataset is None:
    st.stop()

ui.section_header(
    "About",
    "ReelSense — Discover what you'll love",
    "An Artificial Intelligence mini project that pairs probabilistic reasoning with "
    "combinatorial search to recommend movies a person will actually want to watch.",
)

columns = st.columns([1.35, 1], gap="large")

with columns[0]:
    ui.panel(
        "Project objective",
        """
        <p>Most movie recommenders reduce taste to a single weighted score. ReelSense instead
        separates two questions that need different AI techniques:</p>
        <p><b>1. How probable is it that this viewer likes this film?</b> — answered with
        Bernoulli Naive Bayes over genre features, Beta-Binomial personalisation and Gaussian
        quality/reach likelihoods.</p>
        <p><b>2. Which set of films is actually valid for this viewer?</b> — answered with a
        constraint satisfaction solver (domain filtering, forward checking, backtracking) over
        recommendation slots.</p>
        <p>The result is an explainable, dependency-light application that runs on a normal
        laptop without a GPU or a paid API.</p>
        """,
    )

    ui.panel(
        "Dataset attribution",
        f"""
        <p><b>{config.DATASET_NAME}</b> ({config.DATASET_VERSION})<br />
        {config.DATASET_SOURCE} — <a href="{config.DATASET_URL}" target="_blank">grouplens.org</a></p>
        <p>100,000 ratings (1–5) from 943 users on 1,682 movies, collected between
        September 1997 and April 1998 through the MovieLens website. Each user rated at
        least 20 movies. The dataset ships with the official u1–u5/a/b train/test splits used
        for this project's evaluation.</p>
        <p>ReelSense downloads the archive automatically, or reads it from
        <code>data/raw/ml-100k</code> when already present. If you use this data in
        academic work, cite Harper &amp; Konstan (2015), <i>The MovieLens Datasets: History and
        Context</i>.</p>
        """,
    )

    ui.panel(
        "Algorithm summary",
        """
        <p><b>Bayesian Reasoning</b> — binary genre features; P(genre | like) and
        P(genre | dislike) estimated per user with a Beta prior worth m = 8 pseudo-observations
        towards global probabilities; prior like-rate smoothed with k = 12; Gaussian
        class-conditionals for the Bayesian weighted average rating and log audience reach;
        posterior computed in log-odds space and converted with the logistic function.</p>
        <p><b>Constraint Satisfaction</b> — variables are recommendation slots, domains are
        catalogue movies, constraints are selected/disliked genres, year range, average-rating
        floor, rating-volume floor, watched exclusion, all-different, genre cap, genre
        diversity and optional preference ordering. Solved with MRV selection, preference-aware
        value ordering, forward checking and chronological backtracking.</p>
        <p><b>Integration</b> — the Bayesian posterior ranks candidate values inside the CSP;
        the CSP decides feasibility. Probabilities never override a hard constraint.</p>
        """,
    )

    ui.panel(
        "Limitations",
        """
        <p>• MovieLens 100K is a 1998 snapshot: no recent releases, no language/runtime
        metadata, and a skew towards mainstream English-language cinema.</p>
        <p>• Genre flags are coarse (18 binary tags) and the Naive Bayes independence
        assumption overstates certainty when genres co-occur.</p>
        <p>• The ranking evaluation uses popularity-biased implicit relevance (test ratings ≥ 4),
        which favours mainstream titles; a pure popularity baseline still scores a slightly
        higher Precision@10, at the cost of far lower coverage (2.3% vs 17%).</p>
        <p>• Feedback and the watchlist live in Streamlit session state; there is no database,
        no accounts and no persistence between sessions.</p>
        <p>• Cold-start profiles are only as good as the genres a new viewer selects.</p>
        """,
    )

    ui.panel(
        "Future enhancements",
        """
        <p>• Item-item collaborative filtering and matrix factorisation blended with the
        Bayesian content model, evaluated on the same split.</p>
        <p>• Explicit diversity objectives (MMR) and fairness constraints on genre and era
        representation.</p>
        <p>• Persistent profiles and feedback storage, plus optional OMDb/TMDB poster support
        with a local cache.</p>
        <p>• Bayesian hyper-parameter selection (m, k, σ priors) via marginal likelihood and
        full calibration curves (reliability diagrams).</p>
        <p>• A larger catalogue (MovieLens 25M) with metadata filtering using TMDB genres,
        runtime and language.</p>
        """,
    )

with columns[1]:
    st.markdown("##### Technologies")
    packages = [
        "streamlit",
        "pandas",
        "numpy",
        "scikit-learn",
        "plotly",
        "matplotlib",
        "pytest",
        "python-docx",
    ]
    rows = []
    for package in packages:
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:  # pragma: no cover
            version = "not installed"
        rows.append({"Package": package, "Version": version})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("Python 3.11 · no GPU · no paid APIs · no database server.")

    st.markdown("##### Group project members")
    st.dataframe(
        pd.DataFrame(
            {
                "Name": ["—", "—", "—", "—"],
                "Register number": ["—", "—", "—", "—"],
                "Contribution": [
                    "Data pipeline & EDA",
                    "Bayesian model",
                    "CSP solver",
                    "UI, tests & report",
                ],
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Placeholders only — the template does not invent student names, register numbers or "
        "faculty details. Fill them in before submission."
    )

    st.markdown("##### Dataset facts")
    ui.stat_tiles(
        [
            ("Ratings", f"{len(dataset.ratings):,}", "100K release"),
            ("Movies", f"{len(dataset.movies):,}", f"{int(dataset.movies['year'].min())}–{int(dataset.movies['year'].max())}"),
            ("Users", f"{dataset.ratings['user_id'].nunique():,}", "≥ 20 ratings each"),
            ("Genres", f"{len(config.GENRES)}", "binary features"),
        ]
    )

    st.markdown("##### Reproducibility")
    st.code(
        "python -m pip install -r requirements.txt\n"
        "python -m src.evaluation      # regenerate reports/metrics.json\n"
        "python -m pytest -q           # unit tests\n"
        "python -m streamlit run app.py",
        language="powershell",
    )
    st.caption(
        "The evaluation script uses the official u1 split: 80,000 training ratings and "
        "20,000 held-out ratings."
    )

    st.markdown("##### References")
    st.markdown(
        """
        1. Harper, F. M., & Konstan, J. A. (2015). *The MovieLens Datasets: History and Context.*
           ACM TiiS 5(4).
        2. Russell, S., & Norvig, P. (2021). *Artificial Intelligence: A Modern Approach* (4th ed.).
           Chapters 12–13 (probabilistic reasoning) and 6 (CSPs).
        3. Murphy, K. P. (2022). *Probabilistic Machine Learning: An Introduction.* MIT Press.
        4. Gelman, A. et al. (2013). *Bayesian Data Analysis* (3rd ed.). CRC Press.
        5. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information
           Retrieval.* Cambridge University Press.
        6. Streamlit documentation — https://docs.streamlit.io
        7. GroupLens MovieLens 100K — https://grouplens.org/datasets/movielens/100k/
        """
    )

ui.footer()

"""ReelSense — AI Insights."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from src import eda, ui

dataset, recommender, error = ui.bootstrap("AI Insights", icon="🧠")
if error or dataset is None or recommender is None:
    st.stop()

ui.section_header(
    "AI Insights",
    "Inside the recommendation engine",
    "Every number below is computed from your session's model, the MovieLens data and the "
    "constraint search — nothing is decorative.",
)

profile = ui.profile_for(recommender)
if profile is None:
    ui.empty_state(
        "Nothing to analyse yet",
        "Pick favourite genres or choose a MovieLens viewer first; this page then explains the "
        "model's beliefs about you.",
        icon="📊",
    )
    ui.nav_button("Open Personalize", "pages/2_Personalize.py", "🎛️")
    st.stop()

result, errors, warnings = ui.recommendation_result(recommender)
if errors:
    ui.error_state("Preferences need attention", "\n".join(errors))
    st.stop()

frame = result.frame if result is not None else pd.DataFrame()

# ---------------------------------------------------------------------------
# Headline metrics
# ---------------------------------------------------------------------------
tabs = st.tabs(["🎯 Your model", "🧩 CSP trace", "📈 Evaluation", "📊 Dataset patterns"])

with tabs[0]:
    ui.stat_tiles(
        [
            ("Ratings learned", f"{profile.n_ratings:,}", "from the training set"),
            ("Personal prior", f"{profile.like_rate:.3f}", "P(like) before evidence"),
            ("Genres modelled", f"{len(profile.genres)}", "binary Bernoulli features"),
            ("Mean match", f"{frame['P(like)'].mean():.3f}" if not frame.empty else "—", "shortlist average"),
        ]
    )

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown("##### Genre preference posterior")
        table = profile.genre_table()
        top = table.head(12)
        chart = go.Figure(
            go.Bar(
                x=top["Naive Bayes weight"],
                y=top["Genre"],
                orientation="h",
                marker_color=eda.scale_colors(top["Naive Bayes weight"]),
                customdata=np.stack(
                    [top["Movies rated"], top["Personal P(like | genre)"], top["Lift"]], axis=-1
                ),
                hovertemplate=(
                    "%{y}<br>weight %{x:+.3f}<br>%{customdata[0]} films rated<br>"
                    "P(like|genre)=%{customdata[1]:.3f} · lift %{customdata[2]:+.3f}<extra></extra>"
                ),
            )
        )
        chart.update_layout(
            **config.PLOTLY_TEMPLATE["layout"],
            height=430,
            xaxis_title="Naive Bayes log-odds weight",
            yaxis_title="",
            margin={"l": 110, "r": 26, "t": 20, "b": 40},
        )
        st.plotly_chart(chart, width="stretch", config={"displayModeBar": False})

    with right:
        st.markdown("##### Beta-Binomial smoothers")
        st.markdown(
            f"""
            <div class="rs-panel">
              <p>Each genre probability is a Beta posterior mean:</p>
              <div class="rs-formula">θ(g|y) = (n_y(g) + m·θ_global(g|y)) / (n_y + m)
m = {config.USER_PRIOR_STRENGTH:.1f} pseudo-observations
π_u = (likes + k·π_global) / (n + k),  k = {config.USER_PRIOR_STRENGTH_LABEL:.1f}
π_u = {profile.like_rate:.4f}</div>
              <p>Quality and reach use Gaussian class-conditionals:
              μ₊ = {profile.quality_mu_pos:.2f}, μ₋ = {profile.quality_mu_neg:.2f},
              σ = {profile.quality_sigma_pos:.2f}/{profile.quality_sigma_neg:.2f}.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("##### Ratings you gave (session feedback)")
        if st.session_state.feedback:
            counts = pd.Series(st.session_state.feedback).value_counts()
            feedback_fig = go.Figure(
                go.Pie(
                    labels=["Liked" if key == "like" else "Not for me" for key in counts.index],
                    values=counts.to_numpy(),
                    hole=0.6,
                    marker={"colors": ["#34D399", "#F87171"]},
                )
            )
            feedback_fig.update_layout(
                **config.PLOTLY_TEMPLATE["layout"], height=220, showlegend=True
            )
            st.plotly_chart(
                feedback_fig, width="stretch", config={"displayModeBar": False}
            )
        else:
            st.caption("No feedback yet — 👍/👎 buttons on the Recommendations page feed this chart.")

    st.markdown("##### Bayesian probabilities versus the user prior")
    if result is not None and result.recommendations:
        names = [rec.title for rec in result.recommendations]
        values = [rec.probability for rec in result.recommendations]
        fig = go.Figure(
            go.Bar(
                x=names,
                y=values,
                marker_color=eda.scale_colors(values, low="#3B82F6"),
                text=[f"{value:.2f}" for value in values],
                textposition="outside",
                hovertemplate="%{x}<br>P(like) = %{y:.4f}<extra></extra>",
            )
        )
        fig.add_hline(
            y=profile.like_rate,
            line_dash="dash",
            line_color="#A78BFA",
            annotation_text=f"user prior {profile.like_rate:.3f}",
            annotation_font_color="#A78BFA",
        )
        fig.update_layout(
            **config.PLOTLY_TEMPLATE["layout"],
            height=380,
            yaxis_range=[0, 1.05],
            yaxis_title="Posterior P(like)",
            xaxis_title="",
            margin={"l": 40, "r": 20, "t": 20, "b": 110},
        )
        fig.update_xaxes(tickangle=-35)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        st.markdown("##### How each pick's log-odds are built")
        rows = []
        for rec in result.recommendations[:8]:
            explanation = recommender.explain(profile, rec.movie_id)
            rows.append(
                {
                    "Film": rec.title,
                    "Prior": explanation["prior_log_odds"],
                    "Absent genres": explanation["absence_offset"],
                    "Present genres": explanation["present_lift"],
                    "Quality": explanation["quality_log_odds"],
                    "Reach": explanation["reach_log_odds"],
                    "Total": explanation["log_odds"],
                }
            )
        components = pd.DataFrame(rows)
        breakdown = go.Figure()
        for column, colour in [
            ("Prior", "#A78BFA"),
            ("Absent genres", "#3B82F6"),
            ("Present genres", "#8B5CF6"),
            ("Quality", "#F5C451"),
            ("Reach", "#22D3EE"),
        ]:
            breakdown.add_trace(
                go.Bar(
                    x=components["Film"],
                    y=components[column],
                    name=column,
                    marker_color=colour,
                    hovertemplate="%{x}<br>" + column + ": %{y:+.3f}<extra></extra>",
                )
            )
        breakdown.update_layout(
            **config.PLOTLY_TEMPLATE["layout"],
            barmode="relative",
            height=430,
            yaxis_title="Log-odds contribution",
            xaxis_title="",
            margin={"l": 40, "r": 20, "t": 30, "b": 120},
        )
        breakdown.update_xaxes(tickangle=-35)
        st.plotly_chart(breakdown, width="stretch", config={"displayModeBar": False})

with tabs[1]:
    stats = result.csp.stats if result is not None else None
    if stats is None:
        st.stop()

    ui.stat_tiles(
        [
            ("Domain", f"{stats.initial_domain_size:,}", "movies before filtering"),
            ("Eligible", f"{stats.filtered_domain_size:,}", "after hard constraints"),
            ("Eliminated", f"{stats.total_eliminated:,}", "by domain filtering"),
            ("Search nodes", f"{stats.nodes_expanded:,}", f"{stats.backtracks} backtracks"),
        ]
    )

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown("##### Candidate funnel")
        funnel = result.funnel
        fig = go.Figure(
            go.Funnel(
                y=[step.name for step in funnel],
                x=[step.after for step in funnel],
                text=[f"{step.after:,} ({-step.removed:+,})" for step in funnel],
                textinfo="text",
                marker={"color": ["#3B82F6", "#6366F1", "#8B5CF6", "#A78BFA", "#F5C451", "#FBBF24"]},
                hovertemplate="%{y}<br>%{x:,} movies remain<extra></extra>",
            )
        )
        fig.update_layout(**config.PLOTLY_TEMPLATE["layout"], height=420, margin={"l": 140})
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown("##### Movies eliminated per constraint")
        eliminated = pd.DataFrame(
            {
                "Constraint": list(stats.eliminated_by_constraint.keys()),
                "Movies removed": list(stats.eliminated_by_constraint.values()),
            }
        )
        st.dataframe(eliminated, width="stretch", hide_index=True)
        st.markdown(
            f"""
            <div class="rs-panel">
              <p><b>Search statistics</b></p>
              <p>Variables (slots): {stats.variables}<br />
              Forward checks: {stats.forward_checks:,}<br />
              Values pruned: {stats.values_pruned:,}<br />
              Solve time: {stats.elapsed_ms:.1f} ms<br />
              Status: <b>{result.csp.status}</b></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if result.csp.is_solved:
            st.success(result.csp.message, icon="✅")
        else:
            st.error(result.csp.message, icon="🧩")

    st.markdown("##### Slots × probability")
    if result is not None and result.recommendations:
        slot_table = pd.DataFrame(
            {
                "Slot": [rec.slot for rec in result.recommendations],
                "Movie": [rec.title for rec in result.recommendations],
                "P(like)": [round(rec.probability, 4) for rec in result.recommendations],
                "Constraint status": [rec.constraint_status for rec in result.recommendations],
            }
        )
        st.dataframe(slot_table, width="stretch", hide_index=True)

    st.markdown(
        f"""
        <div class="rs-panel">
          <p><b>How the two algorithms combined.</b> The Bayesian model produced a posterior
          probability for all {stats.initial_domain_size:,} rated movies. The CSP domain filter
          removed {stats.total_eliminated:,} of them using your hard constraints, leaving
          {stats.filtered_domain_size:,}. Backtracking then assigned
          {len(result.recommendations) if result else 0} distinct slots, verifying
          {stats.forward_checks:,} forward checks. The posterior probability only ranks values
          inside the search; it cannot override a constraint.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tabs[2]:
    metrics = ui.metrics()
    if not metrics:
        ui.empty_state(
            "Evaluation artefacts not found",
            "Run `python -m src.evaluation` to regenerate reports/metrics.json, then reload.",
            icon="📈",
        )
    else:
        classification = metrics["classification"]
        ranking = metrics["ranking"]
        baselines = metrics["baselines"]
        metadata = metrics.get("metadata", {})
        st.caption(
            f"Official GroupLens split · {metadata.get('n_train', 0):,} training ratings · "
            f"{metadata.get('n_test', 0):,} held-out ratings · "
            f"{metadata.get('n_users', 0)} users with test ratings · generated "
            f"{metadata.get('generated_at', '')}"
        )
        ui.stat_tiles(
            [
                ("Accuracy", f"{classification['accuracy']:.4f}", "threshold 0.5"),
                ("ROC-AUC", f"{classification['roc_auc']:.4f}", "ranking of positives"),
                ("F1", f"{classification['f1']:.4f}", "precision/recall balance"),
                ("Precision@10", f"{ranking['precision_at_k']:.4f}", f"K = {ranking['k']}"),
                ("Coverage@10", f"{ranking['coverage_at_k']:.1%}", "catalogue reached"),
            ]
        )
        left, right = st.columns([1, 1], gap="large")
        with left:
            st.markdown("##### Classification (does the user like it?)")
            table = pd.DataFrame(
                {
                    "Metric": ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Log loss"],
                    "ReelSense": [
                        classification["accuracy"],
                        classification["precision"],
                        classification["recall"],
                        classification["f1"],
                        classification["roc_auc"],
                        classification["log_loss"],
                    ],
                    "Prior only": [
                        baselines["prior_only"]["accuracy"],
                        baselines["prior_only"]["precision"],
                        baselines["prior_only"]["recall"],
                        baselines["prior_only"]["f1"],
                        baselines["prior_only"]["roc_auc"],
                        baselines["prior_only"]["log_loss"],
                    ],
                }
            )
            st.dataframe(
                table.style.format({"ReelSense": "{:.4f}", "Prior only": "{:.4f}"}),
                width="stretch",
                hide_index=True,
            )
            st.caption("Classification metrics judge individual like/dislike predictions.")
            figure = go.Figure()
            figure.add_trace(
                go.Bar(name="ReelSense", x=table["Metric"], y=table["ReelSense"], marker_color="#8B5CF6")
            )
            figure.add_trace(
                go.Bar(name="Prior only", x=table["Metric"], y=table["Prior only"], marker_color="#3B82F6")
            )
            figure.update_layout(
                **config.PLOTLY_TEMPLATE["layout"],
                barmode="group",
                height=340,
                yaxis_title="Score",
                margin={"l": 30, "r": 20, "t": 20, "b": 40},
            )
            st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
        with right:
            st.markdown("##### Ranking (are the best films on top?)")
            ranking_table = pd.DataFrame(
                {
                    "Metric": [
                        "Precision@10",
                        "Recall@10",
                        "Hit-rate@10",
                        "nDCG@10",
                        "MAP@10",
                        "Coverage@10",
                    ],
                    "ReelSense": [
                        ranking["precision_at_k"],
                        ranking["recall_at_k"],
                        ranking["hit_rate_at_k"],
                        ranking["ndcg_at_k"],
                        ranking["map_at_k"],
                        ranking["coverage_at_k"],
                    ],
                    "Popularity": [
                        baselines["popularity"]["precision_at_k"],
                        baselines["popularity"]["recall_at_k"],
                        baselines["popularity"]["hit_rate_at_k"],
                        baselines["popularity"]["ndcg_at_k"],
                        np.nan,
                        baselines["popularity"]["coverage_at_k"],
                    ],
                }
            )
            st.dataframe(
                ranking_table.style.format({"ReelSense": "{:.4f}", "Popularity": "{:.4f}"}),
                width="stretch",
                hide_index=True,
            )
            st.caption(
                "Ranking metrics judge the order of a top-K list. The popularity baseline "
                "uses weighted average rating only."
            )
            st.markdown(
                f"""
                <div class="rs-panel">
                  <p><b>Reading the trade-off.</b> The personalised model wins on classification
                  and coverage ({ranking['coverage_at_k']:.1%} of the catalogue vs
                  {baselines['popularity']['coverage_at_k']:.1%}), while pure popularity still
                  edges it on precision@10 ({baselines['popularity']['precision_at_k']:.3f} vs
                  {ranking['precision_at_k']:.3f}) because MovieLens viewers rate mainstream hits
                  often. ReelSense deliberately trades a little top-10 precision for
                  personalisation and variety — and the CSP layer then enforces that variety.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("Metric definitions"):
                st.markdown(
                    """
                    * **Accuracy / Precision / Recall / F1** — classification of like (rating ≥ 4).
                    * **ROC-AUC** — probability that a liked film scores above a disliked one.
                    * **Log loss / Brier** — calibration of the predicted probabilities.
                    * **Precision@K** — share of the top K that the user actually liked.
                    * **Recall@K** — share of all liked films found in the top K.
                    * **nDCG@K** — position-weighted gain, discounted logarithmically.
                    * **Coverage** — unique recommended films ÷ catalogue size.
                    """
                )

with tabs[3]:
    st.markdown("##### Dataset patterns behind the model")
    stats_summary = eda.rating_summary(dataset)
    catalogue = eda.clean_catalogue_summary(dataset)
    ui.stat_tiles(
        [
            ("Mean rating", f"{stats_summary['mean']:.3f}", f"median {stats_summary['median']:.0f}"),
            ("Std deviation", f"{stats_summary['std']:.3f}", f"skew {stats_summary['skewness']:+.2f}"),
            ("Sparsity", f"{catalogue['sparsity']:.1%}", "unobserved user–movie pairs"),
            ("Liked share", f"{stats_summary['like_rate']:.1%}", "ratings ≥ 4"),
        ]
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.plotly_chart(
            eda.rating_distribution_histogram(dataset),
            width="stretch",
            config={"displayModeBar": False},
        )
        st.plotly_chart(
            eda.top_movies_chart(dataset, top_n=8),
            width="stretch",
            config={"displayModeBar": False},
        )
    with right:
        st.plotly_chart(
            eda.genre_frequency_chart(dataset),
            width="stretch",
            config={"displayModeBar": False},
        )
        st.plotly_chart(
            eda.quality_vs_popularity_chart(dataset),
            width="stretch",
            config={"displayModeBar": False},
        )
    with st.expander("Statistical summaries (computed, not assumed)"):
        st.json(
            {
                "ratings": {key: round(value, 4) for key, value in stats_summary.items()},
                "catalogue": {key: round(value, 4) for key, value in catalogue.items()},
                "correlations": {
                    key: round(value, 4) for key, value in eda.correlation_summary(dataset).items()
                },
                "cleaning": dataset.cleaning_report,
            }
        )

ui.footer()

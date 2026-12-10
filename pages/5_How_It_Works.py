"""ReelSense — How it works (faculty-facing explanation)."""

from __future__ import annotations

import streamlit as st

import config
from src import ui

dataset, recommender, error = ui.bootstrap("How It Works", icon="📚")
if error or dataset is None or recommender is None:
    st.stop()

ui.section_header(
    "How it works",
    "Two AI techniques, one recommendation",
    "A plain-language and formula-level walkthrough you can use during the faculty evaluation.",
)

tabs = st.tabs(["🎲 Bayesian Reasoning", "🧩 Constraint Satisfaction", "🔗 Combined workflow", "🧮 Worked example"])

# ---------------------------------------------------------------------------
with tabs[0]:
    st.markdown(
        """
        ### The question
        *Given what this viewer has liked before, how probable is it that they will like
        this particular film?* ReelSense answers with a probability, not a score out of ten.

        ### Bayes' theorem

        <div class="rs-formula">P(like | evidence) = P(evidence | like) · P(like) / P(evidence)</div>

        The left side is what we want. The right side is built from quantities we can
        estimate from the MovieLens ratings: how common a like is (the prior) and how
        typical the film's features are among liked versus disliked films (the likelihood).

        ### Naive Bayes with binary genre features

        Each film is a binary vector **x** over 18 genres. Assuming genres are independent
        given the class (the "naive" assumption), the posterior log-odds become additive:

        <div class="rs-formula">logit P(like | x) = logit(πᵤ)
        + Σ_g x_g · log(θ⁺_g / θ⁻_g)
        + Σ_g (1 − x_g) · log((1 − θ⁺_g) / (1 − θ⁻_g))</div>

        * `θ⁺_g = P(genre g present | user likes the film)`
        * `θ⁻_g = P(genre g present | user dislikes the film)`
        * The second sum matters: a film *missing* a genre you love is evidence against it.

        ### Personalisation with Beta-Binomial smoothing

        A viewer with 20 ratings cannot estimate 18 genre probabilities reliably. Each
        estimate is shrunk towards the global population with a Beta prior worth *m*
        pseudo-observations:

        <div class="rs-formula">θ(g|y, u) = (n<sub>u,g,y</sub> + m · θ(g|y, global)) / (n<sub>u,y</sub> + m)</div>

        The same idea smooths the prior like-rate:

        <div class="rs-formula">π<sub>u</sub> = (likes<sub>u</sub> + k · π_global) / (n<sub>u</sub> + k),   k = __K__</div>

        This is what keeps predictions sensible for sparse users, and it is why a brand-new
        viewer can still get calibrated recommendations.

        ### Two more likelihoods

        Film quality (Bayesian weighted mean rating) and audience reach
        (`log(1 + number of ratings)`) are modelled as Gaussian class-conditionals, so the
        posterior also uses the evidence "well-rated, widely seen films tend to be liked",
        estimated from data rather than hand-tuned.

        <div class="rs-formula">logit P(like) = prior + genre terms + quality term + reach term
P(like) = σ(logit) = 1 / (1 + e^(−logit))</div>

        ### Cold start

        A new viewer selects favourite and disliked genres. ReelSense injects them as
        pseudo rating events over the global genre distribution and applies exactly the same
        smoother — no separate heuristic is used.
        """.replace("__K__", f"{config.USER_PRIOR_STRENGTH_LABEL:.1f}"),
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
with tabs[1]:
    st.markdown(
        """
        ### The problem
        Choosing N films is not just "take the N highest probabilities": the selection must
        also obey the viewer's rules and stay internally consistent. That is a Constraint
        Satisfaction Problem.

        ### Formal model

        | Element | In ReelSense |
        |---|---|
        | **Variables** | Slot 1 … Slot N (one per recommendation) |
        | **Domains** | The catalogue movies that survive domain filtering |
        | **Unary constraints** | selected genres, disliked genres, release-year range, minimum average rating, minimum rating volume, watched-movie exclusion |
        | **Binary / global constraints** | all-different (no duplicates), per-genre cap, minimum genre diversity, optional preference ordering |
        | **Solution** | an assignment of a distinct movie to every slot satisfying every constraint |

        ### Domain filtering

        Every unary constraint is applied to the domain before search. The number of movies
        removed by each rule is recorded and shown on the AI Insights page. If any domain
        becomes empty, the solver returns *infeasible* with the specific constraint that
        emptied it — the app never silently returns a partial answer as if it were valid.

        ### Backtracking with forward checking

        ```
        function BACKTRACK(assignment):
            if all variables assigned and consistent: return assignment
            var ← unassigned variable with the smallest domain      # MRV heuristic
            for value in domain(var) ordered by Bayesian probability:
                if consistent(assignment + (var=value)):
                    prune neighbour domains that this assignment breaks   # forward checking
                    result ← BACKTRACK(assignment + (var=value))
                    if result succeeds: return result
                    restore pruned values                                  # backtrack
            return failure
        ```

        * **MRV (minimum remaining values)** picks the most constrained slot first.
        * **Forward checking** removes values that can no longer participate in any solution,
          so failures are detected early instead of at the leaves.
        * **Value ordering** tries the highest posterior probability first, so the first
          complete solution is also the best-scoring valid one.
        * **Symmetry breaking** (optional) enforces non-increasing probability between slots.

        ### Why a real CSP instead of pandas filtering

        A chain of pandas filters cannot express "no duplicate movies", "at most 2 films
        sharing a genre", or "cover at least 4 distinct genres". These are combinatorial
        constraints over a *set* of picks. The solver searches combinations and proves
        infeasibility when none exists; the filters only shrink the domain.
        """
    )

# ---------------------------------------------------------------------------
with tabs[2]:
    st.markdown(
        """
        ### The combined pipeline

        <div class="rs-steps">
          <div class="rs-step"><div class="num">1</div><div>
            <h4>Load and clean</h4>
            <p>MovieLens 100K ratings, movies and demographics are validated, de-duplicated
            and enriched with release year, genre lists and Bayesian weighted averages.</p>
          </div></div>
          <div class="rs-step"><div class="num">2</div><div>
            <h4>Build the viewer profile</h4>
            <p>Existing viewers get Beta-Binomial genre posteriors from their ratings; new
            viewers get pseudo-observations from their stated genres. Both produce θ⁺, θ⁻ and πᵤ.</p>
          </div></div>
          <div class="rs-step"><div class="num">3</div><div>
            <h4>Score every eligible film</h4>
            <p>The Bernoulli Naive Bayes posterior plus Gaussian quality/reach likelihoods
            yields P(like) for all 1,682 films — vectorised with NumPy.</p>
          </div></div>
          <div class="rs-step"><div class="num">4</div><div>
            <h4>Constraint filtering</h4>
            <p>The CSP domain is reduced by selected genres, year range, rating floor,
            disliked genres and watched films. The candidate funnel is recorded.</p>
          </div></div>
          <div class="rs-step"><div class="num">5</div><div>
            <h4>Search for a valid set</h4>
            <p>Backtracking with forward checking assigns distinct films to slots while
            respecting genre caps and diversity. Bayesian probability orders the values.</p>
          </div></div>
          <div class="rs-step"><div class="num">6</div><div>
            <h4>Explain and present</h4>
            <p>Each pick arrives with its probability, the constraint status and a
            plain-language justification built from its own log-odds decomposition.</p>
          </div></div>
        </div>

        ### Separation of concerns

        The Bayesian model **ranks**, the CSP **decides what is allowed**. Neither could do the
        other's job: probabilities cannot express hard constraints, and a constraint solver
        has no notion of taste. Keeping them in separate modules (``src/bayesian_model.py`` and
        ``src/csp_solver.py``) is what makes the system explainable.

        ### Evaluation protocol

        The official GroupLens ``u1`` split is used: 80,000 training ratings and 20,000
        held-out ratings, with profiles and global statistics computed from training data
        only. Classification metrics test like/dislike prediction; Precision@K, Recall@K,
        nDCG@K and coverage test the ranking. See **AI Insights → Evaluation** for the
        measured values.
        """
    )

# ---------------------------------------------------------------------------
with tabs[3]:
    st.markdown("### A real calculation from this session")
    profile = ui.profile_for(recommender)
    if profile is None:
        ui.empty_state(
            "Choose a profile first",
            "Set favourite genres or pick a MovieLens viewer, then come back for a live worked example.",
            icon="🧮",
        )
    else:
        result, errors, _ = ui.recommendation_result(recommender)
        if errors or result is None or not result.recommendations:
            ui.error_state("No recommendations to explain", "\n".join(errors) or "Relax a filter.")
        else:
            options = {
                f"{rec.title} ({int(rec.year) if rec.year == rec.year else '—'})": rec.movie_id
                for rec in result.recommendations
            }
            choice = st.selectbox("Pick one of your recommendations", list(options), key="how_pick")
            explanation = recommender.explain(profile, options[choice])

            st.markdown(
                f"""
                <div class="rs-panel">
                  <h4>{explanation['title']}</h4>
                  <p><b>User prior:</b> π = {profile.like_rate:.4f} →
                  logit = {explanation['prior_log_odds']:+.4f}<br />
                  <b>Absent-genre term:</b> {explanation['absence_offset']:+.4f}<br />
                  <b>Present-genre term:</b> {explanation['present_lift']:+.4f}<br />
                  <b>Quality rating:</b> {explanation['quality']:.3f} →
                  {explanation['quality_log_odds']:+.4f}<br />
                  <b>Audience reach:</b> {explanation['reach']:.3f} →
                  {explanation['reach_log_odds']:+.4f}<br />
                  <b>Total log-odds:</b> {explanation['log_odds']:+.4f}<br />
                  <b>Posterior:</b> P(like) = {explanation['probability']:.4f}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(f"```text\n{explanation['equation']}\n{explanation['probability_equation']}\n```")
            st.markdown("##### Genre-level likelihood ratios")
            st.dataframe(explanation["genre_table"], width="stretch", hide_index=True)
            st.caption(
                "A positive log-odds contribution means the genre is more likely among liked "
                "films for this viewer; a negative one pushes the prediction down."
            )

            st.markdown("##### Then the CSP verifies the selection")
            st.code(
                "\n".join(
                    [
                        f"domain      : {result.csp.stats.initial_domain_size:,} movies",
                        f"after filter: {result.csp.stats.filtered_domain_size:,} movies",
                        f"slots       : {result.csp.stats.variables}",
                        f"assigned    : {len(result.recommendations)}",
                        f"search      : {result.csp.stats.nodes_expanded} nodes, "
                        f"{result.csp.stats.backtracks} backtracks, "
                        f"{result.csp.stats.elapsed_ms:.1f} ms",
                        f"status      : {result.csp.status}",
                        f"message     : {result.csp.message}",
                    ]
                ),
                language="text",
            )

ui.footer()

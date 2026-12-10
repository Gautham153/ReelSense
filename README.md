# ReelSense

**A movie recommender that reasons like a statistician and decides like a planner.**

ReelSense combines **Bayesian preference modelling** (Bernoulli Naive Bayes with Beta-Binomial
smoothing) with a real **Constraint Satisfaction Problem (CSP)** solver. The Bayesian model estimates
`P(like | user, movie)` for every film in the catalogue; the CSP then chooses a set of films that is
provably consistent with the viewer's hard requirements — genre, era, minimum rating, already-watched
exclusions, a per-genre cap and a minimum genre diversity.

Everything runs offline against the real MovieLens 100K dataset. No paid API is required.

---

## Table of contents

1. [The problem](#1-the-problem)
2. [What ReelSense does](#2-what-reelsense-does)
3. [The two AI techniques](#3-the-two-ai-techniques)
4. [Dataset](#4-dataset)
5. [Results (measured, not claimed)](#5-results-measured-not-claimed)
6. [Installation](#6-installation)
7. [Running the app](#7-running-the-app)
8. [Running the tests](#8-running-the-tests)
9. [Regenerating data and reports](#9-regenerating-data-and-reports)
10. [Project structure](#10-project-structure)
11. [The seven pages](#11-the-seven-pages)
12. [Limitations](#12-limitations)
13. [Future work](#13-future-work)
14. [References](#14-references)

---

## 1. The problem

A viewer faces 1,682 films and has no efficient way to find the handful they will actually enjoy.
Popularity lists ("top rated") ignore personal taste and recommend the same twenty films to everyone.
Pure collaborative filtering needs dense rating overlap and cannot respect a hard constraint such as
"nothing before 1980", "no horror", or "at most two films per genre".

ReelSense treats the task as **two clearly separated sub-problems**:

1. **Estimation** — how much will *this* viewer like *this* film? → a probability.
2. **Selection** — which *set* of films satisfies every stated requirement at once? → a CSP.

Keeping them separate means the recommendation quality can be evaluated honestly (per-rating
classification and top-K ranking) separately from the constraint-satisfaction behaviour.

---

## 2. What ReelSense does

| Feature | Detail |
|---|---|
| Personalised probability | A calibrated `P(like)` for every one of the 1,682 films |
| Constraint-guaranteed shortlist | Genre preference, disliked genres, year range, minimum average rating, minimum rating volume, watched exclusion, per-genre cap, minimum genre diversity |
| Cold start | A new viewer states favourite genres; those are converted into pseudo-observations through the *same* Bayesian smoother (no hand-tuned scores) |
| Full explainability | The exact log-odds decomposition for any pick: prior + absent-genre term + present-genre lift + quality evidence + reach evidence |
| CSP transparency | The full candidate funnel (how many films each constraint removed), search statistics and the reason for any infeasibility |
| Honest evaluation | Held-out metrics on the official GroupLens `u1` split, plus two baselines |
| Session watchlist & feedback | Saved films and 👍/👎 signals for the current session |
| Optional TMDB posters | If `TMDB_API_KEY` is set; otherwise deterministic generated poster art is used |

---

## 3. The two AI techniques

### 3.1 Bayesian preference model — `src/bayesian_model.py`

Each movie is a binary genre vector `x = (x₁ … x₁₈)`. **Bernoulli Naive Bayes** gives the posterior
log-odds of a "like" (rating ≥ 4):

```
logit P(like | x) = logit(π_u)
                  + Σ_g (1 − x_g) · log((1 − θ⁺_g) / (1 − θ⁻_g))     ← absent-genre term
                  + Σ_g  x_g      · log(θ⁺_g / θ⁻_g)                   ← present-genre term
                  + Gaussian quality evidence
                  + Gaussian audience-reach evidence
```

where `θ⁺_g = P(genre g | like)` and `θ⁻_g = P(genre g | dislike)` for the current viewer.

**Smoothing is the key statistical decision.** A user with 20 ratings has almost no evidence for most
genres, so the per-user estimates are shrunk towards the population with a Beta-Binomial
(pseudo-count) prior:

```
θ_g(u, y) = (n_{u,g,y} + m · θ_g^global) / (n_{u,y} + m)         m = 8 pseudo-observations
π_u       = (n_likes + k · π_global) / (n_u + k)                  k = 12 pseudo-observations
```

Global probabilities themselves use Laplace smoothing (`α = 1`), so a zero probability never occurs and
log-odds stay finite. Two Gaussian likelihood terms add evidence from the film's Bayesian weighted
average rating and from `log(1 + number of ratings)` (audience reach).

### 3.2 Constraint Satisfaction — `src/csp_solver.py`

The selection step is a genuine CSP, implemented from scratch (no library):

| CSP element | ReelSense |
|---|---|
| **Variables** | the recommendation slots `1 … N` |
| **Domains** | catalogue movies surviving unary filtering |
| **Constraints** | genre requirement, genre exclusion, year range, min rating, min rating volume, watched exclusion, all-different, per-genre cap, minimum diversity, optional ranking order |
| **Search** | backtracking with forward checking, MRV variable ordering and preference-aware value ordering |

The solver also reports the *candidate funnel*: how many movies each constraint eliminated, how many
search nodes were expanded, and — when the problem is unsatisfiable — exactly which filter emptied the
domain, instead of a generic failure.

---

## 4. Dataset

**MovieLens 100K** — GroupLens Research, University of Minnesota.
<https://grouplens.org/datasets/movielens/100k/>

| Property | Value |
|---|---|
| Ratings | 100,000 |
| Users | 943 |
| Movies | 1,682 |
| Rating scale | 1–5 (integers) |
| Release years | 1922 – 1998 |
| Sparsity | 93.7 % |
| Global mean rating | 3.5299 |
| Like rate (rating ≥ 4) | 55.4 % |
| Mean ratings per user | 106.0 (median 65, min 20, max 737) |
| Mean ratings per movie | 59.5 (median 27) |
| Movies with fewer than 10 ratings | 530 |

**Cleaning performed** (`src/preprocessing.py`, reported live in the app):

* 0 missing values, 0 duplicates, 0 orphan ratings, 0 out-of-scale ratings;
* 2 movies have no `(YYYY)` in the title → `year` is `NaN`, never fabricated;
* duplicates (had there been any) keep the most recent timestamp;
* the year is parsed into its own column and stripped from the display title;
* `liked = 1` when `rating ≥ 4` (documented in `config.LIKE_THRESHOLD`).

**Attribution.** F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and
Context.* ACM Transactions on Interactive Intelligent Systems 5(4):19. The dataset is used here for
academic coursework only.

---

## 5. Results (measured, not claimed)

Produced by `python -m src.evaluation` on the **official GroupLens `u1` split** — 80,000 training
ratings, 20,000 held-out test ratings, 459 users with test ratings. Global statistics, every user
profile and every movie average are fitted on `u1.base` **only**. Saved to `reports/metrics.json`.

### 5.1 Classification — can the model tell whether this user will like this movie?

| Metric | ReelSense | Prior-only baseline | Constant baseline |
|---|---|---|---|
| Accuracy | **0.7013** | 0.6392 | 0.5617 |
| Precision | **0.7197** | 0.6523 | 0.5617 |
| Recall | **0.7671** | 0.7661 | 1.0000 |
| F1 | **0.7426** | 0.7047 | 0.7194 |
| ROC-AUC | **0.7590** | 0.6795 | n/a |
| Log loss | **0.6210** | 0.6311 | 0.6857 |
| Brier score | **0.2049** | 0.2209 | 0.2463 |

The model beats both baselines on every proper scoring rule (log loss, Brier) and on ROC-AUC. On a
held-out set with 56.2 % positives, accuracy of 0.7013 is a genuine **+6.2 point** improvement over
predicting the user's prior alone.

### 5.2 Ranking @K = 10 — are good movies placed at the top?

| Metric | ReelSense | Popularity baseline |
|---|---|---|
| Precision@10 | 0.1197 | **0.1511** |
| Recall@10 | 0.0528 | **0.0593** |
| Hit-rate@10 | 0.5285 | **0.5768** |
| nDCG@10 | 0.1330 | **0.1482** |
| MAP@10 | 0.0663 | n/a |
| **Catalogue coverage@10** | **0.1700** (286 distinct films) | 0.0232 (39 distinct films) |

### 5.3 Honest reading of the numbers

* **ReelSense beats popularity where personalisation matters.** It recommends 286 distinct films
  across 456 users, versus 39 for the popularity baseline — a **7.3× wider catalogue coverage**
  (17.0 % vs 2.3 %). Popularity recommends the same small set to everybody.
* **Pure popularity edges ReelSense on top-10 precision** (0.1511 vs 0.1197). This is expected and is
  reported rather than hidden: MovieLens test relevance is popularity-biased — widely rated films are
  far more likely to appear in a user's held-out set, so a global "most rated" list is a strong
  baseline on this particular metric. Optimising for it would mean abandoning personalisation.
* **On the task the model is actually built for** — predicting whether a *given* (user, movie) pair
  becomes a like — ReelSense is clearly better than both baselines on calibration and discrimination.

---

## 6. Installation

Requires **Python 3.11+**. Tested with Python 3.11.3 on Windows 11.

```powershell
# from the folder that contains this README
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate           # macOS / Linux

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Pinned versions: Streamlit 1.68.0, pandas 3.0.2, NumPy 2.4.4, scikit-learn 1.9.1, Plotly 7.2.0,
Matplotlib 3.10.8, Seaborn 0.13.2, python-docx 1.2.0, pyarrow 26.0.1, pytest 9.2.0.

### The dataset

`data/raw/ml-100k/` is expected to hold the canonical files (`u.data`, `u.item`, `u.user`,
`u1.base`, `u1.test`, …). If it is missing, `src/data_loader.py` downloads it automatically:

1. the official GroupLens zip → extracted and validated;
2. if GroupLens is unreachable, a mirror of the *same canonical files*;
3. otherwise a clear, actionable error message.

To place the files manually, download
<https://files.grouplens.org/datasets/movielens/ml-100k.zip> and extract it so that
`data/raw/ml-100k/u.data` exists.

---

## 7. Running the app

```powershell
python -m streamlit run app.py
```

Streamlit prints a local URL (default <http://localhost:8501>). The first launch builds the cleaned
dataset (about 2 seconds) and caches it for the session.

**A 60-second tour**

1. **Personalize** → choose *I'm a new viewer*, pick 2–3 favourite genres, set a minimum rating of
   3.5, and press **Generate recommendations**.
2. **Recommendations** → the shortlist appears as cards with a `P(like)` badge and a written reason.
   Open the **Why these picks?** tab to see the full Bayesian arithmetic for any film.
3. **AI Insights** → *CSP trace* shows how many films each constraint removed; *Evaluation* shows the
   measured numbers from section 5.
4. **Personalize** → set the minimum rating to 4.9 and choose 25 recommendations to see the CSP report
   a clean infeasibility instead of an empty page.

### Optional: real movie posters

```powershell
$env:TMDB_API_KEY = "your-key-here"
```

or put it in `.streamlit/secrets.toml`. Without a key, ReelSense renders deterministic generated poster
art — the app is fully functional offline and the key is never required.

---

## 8. Running the tests

```powershell
python -m pytest              # full suite
python -m pytest -q           # quiet
python -m pytest -m "not slow"  # skip the full-split evaluation test
```

Current status: **99 passed**.

| Test file | What it covers |
|---|---|
| `tests/test_preprocessing.py` | cleaning rules, duplicate policy, year extraction, like flag, aggregation correctness, parquet round-trip, `u1` split disjointness, real-dataset integrity |
| `tests/test_bayesian.py` | probabilities in [0, 1], Beta-Binomial shrinkage, genre-weight sign, cold start, watched sets, exact log-odds decomposition |
| `tests/test_csp.py` | all-different, genre cap, diversity, year/rating filters, watched exclusion, empty domain → readable message, genuine backtracking, MRV ordering |
| `tests/test_recommender.py` | result count, distinct movies, every constraint satisfied, explanations present, infeasibility path, no train/test leakage |
| `tests/test_evaluation.py` | nDCG and ranking maths on hand-computable cases, report persistence, committed metric ranges, honest-baseline regression guards |

Two real bugs were found and fixed by the suite:

1. the `explain()` decomposition double-counted the absent-genre term, so the displayed arithmetic did
   not sum to the reported log-odds;
2. `sigmoid()` overflowed for `|x| > ~710`, producing `nan` for extreme log-odds.

---

## 9. Regenerating data and reports

```powershell
# Rebuild and cache the cleaned dataset
python -c "from src.preprocessing import build_dataset, save_processed; save_processed(build_dataset())"

# Re-run the held-out evaluation (writes reports/metrics.json + evaluation_report.md)
python -m src.evaluation

# Re-render the report figures (writes reports/figures/*.png)
python -c "import config; from src.preprocessing import build_dataset; from src import eda; eda.save_report_figures(build_dataset(), config.FIGURES_DIR)"

# Rebuild the Word report (writes reports/ReelSense_Assignment_Report.docx)
python scripts/build_report.py
```

---

## 10. Project structure

```
ReelSense/
├─ app.py                        # st.navigation router registering the 7 pages
├─ config.py                     # paths, dataset constants, thresholds, theme, TMDB config
├─ requirements.txt
├─ pytest.ini
├─ assets/css/style.css          # cinematic design system (dark, gold/violet accents)
├─ data/
│  ├─ raw/ml-100k/               # canonical MovieLens files (auto-downloaded if absent)
│  └─ processed/                 # cleaned parquet caches
├─ pages/
│  ├─ 0_Home.py                  # hero, stat tiles, featured picks, genre chart, grid
│  ├─ 1_Discover.py              # catalogue browser: search, genre/year/rating filters, paging
│  ├─ 2_Personalize.py           # new/existing user, genre pickers, all CSP parameters
│  ├─ 3_Recommendations.py       # cards / compact list, watchlist, feedback, explain-a-pick
│  ├─ 4_AI_Insights.py           # model internals, CSP trace, evaluation, dataset patterns
│  ├─ 5_How_It_Works.py          # theory + live worked example
│  └─ 6_About.py                 # objective, attribution, limitations, future work
├─ src/
│  ├─ data_loader.py             # download → mirror → cache; typed, validated parsing
│  ├─ preprocessing.py           # cleaning, features, aggregates, parquet caches, split loader
│  ├─ eda.py                     # Plotly charts, statistical summaries, matplotlib report figures
│  ├─ bayesian_model.py          # Bernoulli NB + Beta-Binomial smoothing + explainability
│  ├─ csp_solver.py              # generic CSP engine + movie constraint set
│  ├─ recommender.py             # preference validation + Bayesian → CSP integration
│  ├─ evaluation.py              # u1-split evaluation, metrics JSON/Markdown
│  ├─ posters.py                 # deterministic SVG posters + optional TMDB
│  └─ ui.py                      # theme, session state, cards, watchlist/feedback
├─ tests/                        # 99 pytest tests
├─ reports/
│  ├─ metrics.json               # measured evaluation metrics
│  ├─ evaluation_report.md
│  ├─ eda_summary.json           # measured EDA numbers used in the report
│  ├─ figures/*.png              # 7 report figures @ 150 DPI
│  └─ ReelSense_Assignment_Report.docx
└─ scripts/
   ├─ build_report.py            # generates the Word report from the template
   └─ patch_links.py             # one-off helper
```

---

## 11. The seven pages

| Page | Purpose |
|---|---|
| **Home** | Product framing, headline statistics, featured recommendations from a sample profile, genre chart and a browsing grid |
| **Discover** | Browse all 1,682 films with search, genre / year / rating filters, sorting and paging; save to watchlist |
| **Personalize** | The control room: new vs. existing viewer, favourite and disliked genres, minimum rating, year range, number of picks, per-genre cap, minimum diversity, watched-movie picker |
| **Recommendations** | The shortlist as cards or a compact list, with sorting, filtering, watchlist actions, 👍/👎 feedback, the **explain-a-pick** Bayesian breakdown, and a constraint report |
| **AI Insights** | Four tabs: learned model (genre posteriors, probability comparison, log-odds breakdown), CSP trace (funnel, eliminations, search statistics), measured evaluation, and dataset patterns |
| **How It Works** | The Bayesian derivation, the CSP formulation, the combined pipeline, and a live worked example computed from your own profile |
| **About** | Objective, dataset attribution, algorithm summary, live technology versions, limitations, future work, references |

---

## 12. Limitations

Being explicit about what this system does *not* do:

* **The watchlist and 👍/👎 feedback are session-scoped.** They live in `st.session_state` and are
  cleared when the session ends. Nothing is written back to the dataset or to a database.
* **Top-10 precision is below the popularity baseline** (0.1197 vs 0.1511). This is measured, reported
  and explained in section 5.3 — it is a property of the popularity-biased MovieLens test split, not
  a bug, but it does mean ReelSense is not the right tool if raw top-10 precision is the only goal.
* **The model is Bernoulli Naive Bayes over genre flags only.** It deliberately ignores user
  demographics, cast, director, language, runtime and plot — features the dataset does not contain.
  The conditional-independence assumption across genres is a simplification.
* **The catalogue ends in 1998.** This is a property of MovieLens 100K; no film after 1998 can be
  recommended.
* **There are no real movie posters without a TMDB key.** The generated posters are intentionally
  abstract; they are not real artwork.
* **No content-based or collaborative-filtering hybrid.** User-user or item-item similarity was not
  implemented, so a viewer whose taste cannot be expressed as genre preferences is poorly served.
* **Evaluation uses a single split (`u1`).** Results were not averaged over all five official splits.
* **Single-machine, single-session by design.** There is no authentication, no persistence and no
  multi-user deployment story.

---

## 13. Future work

1. **Hybrid scoring** — blend the Bayesian posterior with item-item collaborative filtering to recover
   top-10 precision while keeping the constrainable structure.
2. **Cross-validated evaluation** — average metrics over `u1`–`u5` and report confidence intervals.
3. **Richer constraints** — runtime, language, release-decade quotas, "at most one film per director",
   and a soft penalty (weighted CSP) instead of only hard constraints.
4. **Persistence** — a real database for watchlists, feedback and saved profiles, with user accounts.
5. **Learning from feedback** — feed 👍/👎 back into the Beta-Binomial counts so the profile updates
   within a session.
6. **Richer item features** — cast, director, keywords and plot embeddings from a newer dataset.
7. **Implicit feedback** — treat watch duration or skip behaviour as a weak signal.
8. **Group recommendations** — aggregate several profiles into one CSP that satisfies everyone
   (fairness-constrained selection).

---

## 14. References

1. Harper, F. M., & Konstan, J. A. (2015). *The MovieLens Datasets: History and Context.* ACM
   Transactions on Interactive Intelligent Systems, 5(4), 19. <https://doi.org/10.1145/2827872>
2. Russell, S., & Norvig, P. (2021). *Artificial Intelligence: A Modern Approach* (4th ed.).
   Pearson. — Chapters 12–13 (probabilistic reasoning) and 6 (constraint satisfaction problems).
3. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval.*
   Cambridge University Press. — Chapter 13 (text classification and Naive Bayes).
4. Ricci, F., Rokach, L., & Shapira, B. (2022). *Recommender Systems Handbook* (3rd ed.). Springer.
5. Koren, Y., Bell, R., & Volinsky, C. (2009). *Matrix Factorization Techniques for Recommender
   Systems.* IEEE Computer, 42(8), 30–37.
6. Järvelin, K., & Kekäläinen, J. (2002). *Cumulated gain-based evaluation of IR techniques.* ACM
   Transactions on Information Systems, 20(4), 422–446. — nDCG.
7. Dechter, R. (2003). *Constraint Processing.* Morgan Kaufmann. — backtracking and forward checking.
8. Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* (3rd ed.).
   O'Reilly.
9. Streamlit documentation. <https://docs.streamlit.io>
10. Scikit-learn user guide — *Probability calibration and scoring rules*.
    <https://scikit-learn.org/stable/modules/calibration.html>

---

## Course information

Mini project for **AL23311 — Artificial Intelligence**, Semester III,
Department of Artificial Intelligence and Data Science,
Rajalakshmi Institute of Technology (Autonomous, affiliated to Anna University).

"""
ReelSense - central configuration.

All tunable project settings live here so that the data pipeline, the AI
modules and the Streamlit interface stay in sync.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw" / "ml-100k"
EXTRACT_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ASSETS_DIR = BASE_DIR / "assets"
CSS_PATH = ASSETS_DIR / "css" / "style.css"

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
DATASET_NAME = "MovieLens 100K"
DATASET_VERSION = "ml-100k (October 1998 release)"
DATASET_SOURCE = "GroupLens Research, University of Minnesota"
DATASET_URL = "https://grouplens.org/datasets/movielens/100k/"

# Primary source (downloaded and extracted automatically when reachable).
DATASET_ZIP_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

# Fallback mirror of the *same canonical ML-100K files*. Used only when the
# GroupLens host is unreachable from the machine running ReelSense.
DATASET_MIRROR_BASE = (
    "https://huggingface.co/datasets/includeno/movielens-100k/resolve/main/"
)
MIRROR_FILES = (
    "u.data",
    "u.item",
    "u.user",
    "u.genre",
    "u.occupation",
    "u.info",
    "u1.base",
    "u1.test",
    "ua.base",
    "ua.test",
)

# The 19 genre columns of u.item, in the order the file stores them.
GENRE_COLUMNS = [
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]

# The 18 meaningful genres shown in the UI ("unknown" is a marker, not a genre).
GENRES = [g for g in GENRE_COLUMNS if g != "unknown"]

# ---------------------------------------------------------------------------
# Modelling constants
# ---------------------------------------------------------------------------
LIKE_THRESHOLD = 4  # rating >= 4 is treated as a positive preference
LIKE_THRESHOLD_INCLUSIVE = True

# Alpha for the global Laplace/Beta(1, 1) smoothing of class-conditional
# genre probabilities.
GLOBAL_SMOOTHING = 1.0

# Equivalent number of pseudo-observations that the global user population
# contributes to a single user's genre preference estimates (Beta prior mass).
USER_PRIOR_STRENGTH = 8.0

# Equivalent number of pseudo-observations for the user's like-rate prior.
USER_PRIOR_STRENGTH_LABEL = 12.0

# Equivalent number of pseudo-observations for a manually built (cold start)
# profile. A new user explicitly states preferences, so we trust them less
# than evidence from real ratings.
COLD_START_STRENGTH = 10.0

# Minimum number of ratings a movie needs to be treated as "trending".
TRENDING_MIN_RATINGS = 100

# Default recommendation size / limits enforced by the CSP.
DEFAULT_N_RECOMMENDATIONS = 10
MIN_N_RECOMMENDATIONS = 3
MAX_N_RECOMMENDATIONS = 25
MIN_RATINGS_FOR_CSP = 0
MAX_GENRE_PER_SLOT = 4

# Evaluation
EVAL_K = 10
EVAL_SPLIT = "u1"  # official GroupLens split used for held-out evaluation

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
PAGE_TITLE = "ReelSense"
PAGE_ICON = "🎬"
TAGLINE = "Discover what you'll love."

COLORS = {
    "bg": "#08080C",
    "surface": "#101018",
    "surface_alt": "#15151F",
    "violet": "#8B5CF6",
    "blue": "#3B82F6",
    "gold": "#F5C451",
    "text": "#F4F4F7",
    "muted": "#9A9AAE",
    "border": "#242433",
}

PLOTLY_TEMPLATE = {
    "layout": {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"color": "#D9D9E6", "family": "Inter, Segoe UI, sans-serif", "size": 13},
        "colorway": [
            "#8B5CF6",
            "#3B82F6",
            "#F5C451",
            "#22D3EE",
            "#F472B6",
            "#34D399",
            "#FB923C",
            "#A78BFA",
        ],
        "xaxis": {"gridcolor": "rgba(255,255,255,0.06)", "zerolinecolor": "rgba(255,255,255,0.10)"},
        "yaxis": {"gridcolor": "rgba(255,255,255,0.06)", "zerolinecolor": "rgba(255,255,255,0.10)"},
        "margin": {"l": 44, "r": 20, "t": 48, "b": 40},
        "hoverlabel": {"bgcolor": "#15151F", "bordercolor": "#8B5CF6", "font_color": "#F4F4F7"},
        "legend": {"bgcolor": "rgba(0,0,0,0)"},
    }
}

# ---------------------------------------------------------------------------
# Optional poster enrichment (never required)
# ---------------------------------------------------------------------------
# Provide TMDB_API_KEY through the environment or .streamlit/secrets.toml to
# fetch real posters. Without it ReelSense renders generated poster art.
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
TMDB_TIMEOUT = 4.0
POSTER_CACHE_PATH = DATA_DIR / "processed" / "poster_cache.json"

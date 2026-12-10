"""
Poster artwork for ReelSense.

MovieLens 100K ships without images, and the app must never depend on a paid
API. Two layers are provided:

1. ``generated_poster_uri`` renders a deterministic, genre-themed SVG poster
   locally (no network, no missing-image breakage).
2. ``tmdb_poster_url`` optionally looks up a real poster when the user supplies
   a free TMDB API key through ``TMDB_API_KEY`` or ``.streamlit/secrets.toml``.
   Every failure returns ``None`` and the generated artwork is used instead.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import textwrap
import urllib.parse
import urllib.request

import config

# Genre -> two-stop gradient plus an accent.
GENRE_PALETTES: dict[str, tuple[str, str, str]] = {
    "Action": ("#3B0D20", "#B91C1C", "#FCA5A5"),
    "Adventure": ("#0C2A2E", "#0E7490", "#67E8F9"),
    "Animation": ("#2A1040", "#C026D3", "#F5D0FE"),
    "Children": ("#10263F", "#2563EB", "#BFDBFE"),
    "Comedy": ("#2B2107", "#CA8A04", "#FDE68A"),
    "Crime": ("#12121C", "#4B5563", "#D1D5DB"),
    "Documentary": ("#0F2419", "#15803D", "#BBF7D0"),
    "Drama": ("#1B0F2E", "#6D28D9", "#DDD6FE"),
    "Fantasy": ("#1D0B33", "#7C3AED", "#E9D5FF"),
    "Film-Noir": ("#0A0A0C", "#3F3F46", "#E5E7EB"),
    "Horror": ("#1A0505", "#7F1D1D", "#FECACA"),
    "Musical": ("#2D0B24", "#DB2777", "#FBCFE8"),
    "Mystery": ("#071A2B", "#1D4ED8", "#C7D2FE"),
    "Romance": ("#2B0A1C", "#E11D48", "#FECDD3"),
    "Sci-Fi": ("#071B2E", "#0284C7", "#A5F3FC"),
    "Thriller": ("#10121C", "#4338CA", "#C7D2FE"),
    "War": ("#1C1A12", "#78716C", "#E7E5E4"),
    "Western": ("#2A1A0A", "#B45309", "#FDE68A"),
    "Unknown": ("#141420", "#4C1D95", "#C4B5FD"),
}


def _palette(genres: list[str], movie_id: int) -> tuple[str, str, str]:
    for genre in genres:
        if genre in GENRE_PALETTES:
            return GENRE_PALETTES[genre]
    keys = list(GENRE_PALETTES)
    return GENRE_PALETTES[keys[movie_id % len(keys)]]


def _wrap(title: str, width: int = 16, max_lines: int = 4) -> list[str]:
    lines = textwrap.wrap(title, width=width) or [title]
    return lines[:max_lines]


def generated_poster_uri(
    title: str,
    genres: list[str] | None = None,
    year: float | int | None = None,
    movie_id: int = 0,
) -> str:
    """Return a local SVG poster as a data URI (deterministic per movie)."""
    genres = [g for g in (genres or []) if g and g != "unknown"]
    start, end, accent = _palette(genres, movie_id)
    seed = int(hashlib.md5(f"{title}{movie_id}".encode()).hexdigest()[:8], 16)

    title_lines = _wrap(html.escape(title).upper(), width=17, max_lines=4)
    line_height = 30
    start_y = 232 - (len(title_lines) - 1) * line_height / 2
    title_svg = "".join(
        f'<text x="150" y="{start_y + index * line_height:.0f}" text-anchor="middle" '
        f'font-family="Georgia, \'Times New Roman\', serif" font-size="24" '
        f'letter-spacing="1.4" fill="#FFFFFF">{line}</text>'
        for index, line in enumerate(title_lines)
    )

    genre_label = html.escape(" / ".join(genres[:2]).upper() or "REELSENSE")
    year_label = "" if year is None or year != year else str(int(year))
    circle_x = 60 + seed % 180
    circle_y = 90 + (seed >> 4) % 60
    ring_r = 60 + (seed >> 8) % 40

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="300" height="450" viewBox="0 0 300 450">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="{start}"/>
      <stop offset="100%" stop-color="{end}"/>
    </linearGradient>
    <radialGradient id="glow" cx="50%" cy="22%" r="60%">
      <stop offset="0%" stop-color="{accent}" stop-opacity="0.55"/>
      <stop offset="100%" stop-color="{accent}" stop-opacity="0"/>
    </radialGradient>
    <pattern id="grain" width="6" height="6" patternUnits="userSpaceOnUse">
      <path d="M0 6L6 0" stroke="#ffffff" stroke-opacity="0.05" stroke-width="1"/>
    </pattern>
    <clipPath id="frame"><rect width="300" height="450" rx="0"/></clipPath>
  </defs>
  <g clip-path="url(#frame)">
    <rect width="300" height="450" fill="url(#bg)"/>
    <rect width="300" height="450" fill="url(#glow)"/>
    <circle cx="{circle_x}" cy="{circle_y}" r="{ring_r}" fill="none"
            stroke="{accent}" stroke-opacity="0.35" stroke-width="1.4"/>
    <circle cx="{circle_x + 40}" cy="{circle_y + 30}" r="{ring_r - 28}" fill="none"
            stroke="{accent}" stroke-opacity="0.22" stroke-width="1"/>
    <rect x="0" y="0" width="300" height="450" fill="url(#grain)"/>
    <rect x="0" y="356" width="300" height="94" fill="#05050A" fill-opacity="0.45"/>
    <text x="150" y="56" text-anchor="middle" font-family="Inter, Segoe UI, sans-serif"
          font-size="11" letter-spacing="4" fill="{accent}">{genre_label}</text>
    {title_svg}
    <text x="150" y="392" text-anchor="middle" font-family="Inter, Segoe UI, sans-serif"
          font-size="13" letter-spacing="3" fill="#EDEDF5">{year_label}</text>
    <text x="150" y="420" text-anchor="middle" font-family="Inter, Segoe UI, sans-serif"
          font-size="8.5" letter-spacing="3.2" fill="#B9B9CC">REELSENSE</text>
    <rect x="24" y="24" width="252" height="402" fill="none"
          stroke="#ffffff" stroke-opacity="0.07" stroke-width="1"/>
  </g>
</svg>"""
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


# ---------------------------------------------------------------------------
# Optional TMDB enrichment
# ---------------------------------------------------------------------------
def _api_key() -> str | None:
    key = os.environ.get("TMDB_API_KEY")
    if key:
        return key.strip()
    try:  # pragma: no cover - depends on a local secrets file
        import streamlit as st

        secret = st.secrets.get("TMDB_API_KEY")  # type: ignore[attr-defined]
        if secret:
            return str(secret).strip()
    except Exception:
        return None
    return None


def _load_cache(path=config.POSTER_CACHE_PATH) -> dict[str, str | None]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cache(cache: dict[str, str | None], path=config.POSTER_CACHE_PATH) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, indent=0), encoding="utf-8")
    except Exception:
        pass


def tmdb_poster_url(title: str, year: float | int | None, cache: dict | None = None) -> str | None:
    """Look up a poster on TMDB, or return None when unavailable."""
    key = _api_key()
    if not key:
        return None
    cache = _load_cache() if cache is None else cache
    cache_key = f"{title}|{int(year) if year == year and year else ''}"
    if cache_key in cache:
        return cache[cache_key]

    params = {"api_key": key, "query": title, "include_adult": "false"}
    if year == year and year:
        params["year"] = str(int(year))
    url = f"{config.TMDB_SEARCH_URL}?{urllib.parse.urlencode(params)}"
    try:
        with urllib.request.urlopen(url, timeout=config.TMDB_TIMEOUT) as response:  # noqa: S310
            payload = json.loads(response.read().decode("utf-8"))
        results = payload.get("results") or []
        poster_path = results[0].get("poster_path") if results else None
        poster = f"{config.TMDB_IMAGE_BASE}{poster_path}" if poster_path else None
    except Exception:
        poster = None
    cache[cache_key] = poster
    _save_cache(cache)
    return poster


def poster_url(
    title: str,
    genres: list[str] | None,
    year: float | int | None,
    movie_id: int,
    allow_tmdb: bool = True,
    cache: dict | None = None,
) -> str:
    """Poster URL with guaranteed local fallback."""
    if allow_tmdb:
        url = tmdb_poster_url(title, year, cache=cache)
        if url:
            return url
    return generated_poster_uri(title, genres, year, movie_id)

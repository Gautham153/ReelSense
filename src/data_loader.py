"""
Robust data acquisition for the MovieLens 100K dataset.

The loader tries, in order:
1. local raw files that already exist (``data/raw/ml-100k``),
2. a local zip archive that can be extracted,
3. the official GroupLens download,
4. a mirror of the *same canonical files* (used only when GroupLens is
   unreachable from the current network).

Every path returns the same well-typed DataFrames, and every failure raises a
single, readable :class:`DataLoadError`.
"""

from __future__ import annotations

import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

import config

RATING_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]
USER_COLUMNS = ["user_id", "age", "gender", "occupation", "zip_code"]
SPLIT_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]

REQUIRED_FILES = ("u.data", "u.item")


class DataLoadError(RuntimeError):
    """Raised when the MovieLens files cannot be obtained or parsed."""


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------
def _download(url: str, destination: Path, timeout: int = 60) -> None:
    """Download ``url`` to ``destination`` with a helpful error message."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "ReelSense/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        destination.write_bytes(response.read())


def _files_present(directory: Path) -> bool:
    return all((directory / name).is_file() for name in REQUIRED_FILES)


def extract_zip(zip_path: Path, extract_to: Path | None = None) -> Path:
    """Extract ``zip_path`` and return the folder that contains ``u.data``."""
    extract_to = extract_to or config.EXTRACT_DIR
    extract_to.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(extract_to)
    except zipfile.BadZipFile as exc:  # pragma: no cover - corrupt download
        raise DataLoadError(f"Downloaded archive is not a valid zip file: {zip_path}") from exc
    return find_raw_directory(extract_to)


def find_raw_directory(root: Path = config.EXTRACT_DIR) -> Path:
    """Locate the folder holding ``u.data``/``u.item`` below ``root``."""
    if _files_present(root):
        return root
    for candidate in sorted(root.glob("**/u.data")):
        folder = candidate.parent
        if _files_present(folder):
            return folder
    raise DataLoadError(f"No MovieLens files (u.data, u.item) found under {root}")


def _download_from_mirror(destination: Path) -> None:
    """Download the canonical ML-100K files one by one from the mirror."""
    destination.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for name in config.MIRROR_FILES:
        target = destination / name
        if target.is_file() and target.stat().st_size > 0:
            continue
        try:
            _download(config.DATASET_MIRROR_BASE + name, target, timeout=90)
            if not target.is_file() or target.stat().st_size == 0:
                raise DataLoadError(f"empty file received for {name}")
        except (urllib.error.URLError, OSError, DataLoadError) as exc:
            errors.append(f"{name}: {exc}")
    if errors or not _files_present(destination):
        raise DataLoadError(
            "Could not obtain the MovieLens 100K files from the mirror.\n"
            + "\n".join(errors[:4])
        )


def ensure_dataset(force: bool = False) -> Path:
    """Make sure the raw MovieLens files are available and return the folder."""
    raw_dir = config.RAW_DIR
    if not force and _files_present(raw_dir):
        return raw_dir

    cached_zips = sorted(config.EXTRACT_DIR.glob("ml-100k.zip")) + sorted(
        config.DATA_DIR.glob("*.zip")
    )
    for archive in cached_zips:
        if archive.is_file() and archive.stat().st_size > 0:
            try:
                return extract_zip(archive)
            except DataLoadError:
                continue

    config.EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    zip_target = config.EXTRACT_DIR / "ml-100k.zip"
    official_error = ""
    try:
        _download(config.DATASET_ZIP_URL, zip_target, timeout=90)
        if zip_target.stat().st_size > 0:
            return extract_zip(zip_target)
    except (urllib.error.URLError, OSError) as exc:
        official_error = str(exc)

    try:
        _download_from_mirror(raw_dir)
        return raw_dir
    except DataLoadError as exc:
        message = [
            "ReelSense could not download the MovieLens 100K dataset.",
            f"Official source: {config.DATASET_ZIP_URL} ({official_error or 'failed'})",
            str(exc),
            "",
            "Manual fallback:",
            f"1. Download ml-100k.zip from {config.DATASET_URL}",
            f"2. Extract it so that {raw_dir / 'u.data'} exists",
            "3. Re-run the application.",
        ]
        raise DataLoadError("\n".join(message)) from exc


# ---------------------------------------------------------------------------
# Parsers, typed and validated
# ---------------------------------------------------------------------------
def read_ratings(path: Path | None = None, raw_dir: Path | None = None) -> pd.DataFrame:
    """Read ``u.data`` (tab separated user/movie/rating/timestamp)."""
    raw_dir = raw_dir or ensure_dataset()
    path = path or raw_dir / "u.data"
    if not path.is_file():
        raise DataLoadError(f"Ratings file not found: {path}")
    frame = pd.read_csv(path, sep="\t", names=RATING_COLUMNS, encoding="latin-1")
    return _coerce_ratings(frame, str(path))


def read_movies(raw_dir: Path | None = None) -> pd.DataFrame:
    """Read ``u.item`` and return id, title, release date, URL and genre flags."""
    raw_dir = raw_dir or ensure_dataset()
    path = raw_dir / "u.item"
    if not path.is_file():
        raise DataLoadError(f"Movie file not found: {path}")

    columns = ["movie_id", "title", "release_date", "video_release_date", "imdb_url"]
    columns += config.GENRE_COLUMNS
    frame = pd.read_csv(
        path, sep="|", header=None, names=columns, encoding="latin-1"
    )
    frame["movie_id"] = pd.to_numeric(frame["movie_id"], errors="coerce")
    if frame["movie_id"].isna().any():
        raise DataLoadError("u.item contains movie ids that are not numeric")

    for genre in config.GENRE_COLUMNS:
        frame[genre] = pd.to_numeric(frame[genre], errors="coerce").fillna(0).astype("int8")
    return frame


def read_users(raw_dir: Path | None = None) -> pd.DataFrame:
    """Read ``u.user`` demographic data (optional for recommendations)."""
    raw_dir = raw_dir or ensure_dataset()
    path = raw_dir / "u.user"
    if not path.is_file():
        return pd.DataFrame(columns=USER_COLUMNS)
    frame = pd.read_csv(path, sep="|", header=None, names=USER_COLUMNS, encoding="latin-1")
    frame["age"] = pd.to_numeric(frame["age"], errors="coerce")
    return frame


def read_split(split: str = "u1", raw_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Read an official GroupLens train/test split (``u1``..``u5``, ``ua``, ``ub``)."""
    raw_dir = raw_dir or ensure_dataset()
    base = raw_dir / f"{split}.base"
    test = raw_dir / f"{split}.test"
    if not base.is_file() or not test.is_file():
        raise DataLoadError(f"Official split '{split}' not found under {raw_dir}")
    return {
        "train": _coerce_ratings(
            pd.read_csv(base, sep="\t", names=SPLIT_COLUMNS, encoding="latin-1"),
            str(base),
        ),
        "test": _coerce_ratings(
            pd.read_csv(test, sep="\t", names=SPLIT_COLUMNS, encoding="latin-1"),
            str(test),
        ),
    }


def _coerce_ratings(frame: pd.DataFrame, origin: str) -> pd.DataFrame:
    """Fix dtypes and reject structurally invalid rating rows."""
    frame = frame.copy()
    for column in ("user_id", "movie_id"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["rating"] = pd.to_numeric(frame["rating"], errors="coerce")
    frame["timestamp"] = pd.to_numeric(frame["timestamp"], errors="coerce")

    invalid = frame[["user_id", "movie_id", "rating"]].isna().any(axis=1)
    if invalid.any():
        raise DataLoadError(
            f"{origin}: {int(invalid.sum())} rows have non-numeric user/movie/rating values"
        )
    frame = frame[(frame["rating"] >= 1) & (frame["rating"] <= 5)]
    if frame.empty:
        raise DataLoadError(f"{origin}: no valid ratings after type validation")

    frame["user_id"] = frame["user_id"].astype("int32")
    frame["movie_id"] = frame["movie_id"].astype("int32")
    frame["rating"] = frame["rating"].astype("int8")
    frame["timestamp"] = frame["timestamp"].astype("int64", errors="ignore")
    if "timestamp" in frame and frame["timestamp"].dtype != "int64":
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="s", errors="coerce")
    return frame


def dataset_summary(raw_dir: Path | None = None) -> dict[str, object]:
    """Small integrity report used by the UI and by ``tests/``."""
    raw_dir = raw_dir or ensure_dataset()
    ratings = read_ratings(raw_dir=raw_dir)
    movies = read_movies(raw_dir=raw_dir)
    users = read_users(raw_dir=raw_dir)
    return {
        "source": config.DATASET_SOURCE,
        "raw_dir": str(raw_dir),
        "n_ratings": int(len(ratings)),
        "n_movies": int(movies["movie_id"].nunique()),
        "n_users": int(ratings["user_id"].nunique()),
        "n_user_demographics": int(len(users)),
        "n_genres": len(config.GENRES),
        "rating_min": int(ratings["rating"].min()),
        "rating_max": int(ratings["rating"].max()),
        "sparsity": float(
            1
            - len(ratings)
            / (ratings["user_id"].nunique() * movies["movie_id"].nunique())
        ),
    }


def copy_dataset(source: Path, destination: Path) -> None:
    """Copy a raw MovieLens folder (used by tests with small fixtures)."""
    destination.mkdir(parents=True, exist_ok=True)
    for file in source.glob("*"):
        if file.is_file():
            shutil.copy2(file, destination / file.name)

"""
Constraint Satisfaction Problem engine for ReelSense.

The recommendation task is modelled as a CSP:

* Variables   : the recommendation slots (Slot 1 ... Slot N).
* Domains     : catalogue movies that survive unary constraint filtering.
* Constraints : selected genres, disliked genres, release-year bounds, minimum
  average rating, minimum rating volume, watched-movie exclusion, all-different,
  an optional per-genre cap and an optional minimum genre diversity.

The generic engine below is a real CSP solver: domain filtering, forward
checking, MRV variable ordering, preference-aware value ordering and
chronological backtracking with a complete search. ``build_movie_csp``
composes the movie-specific constraint set and ``solve_recommendations``
returns the assignment together with the statistics the UI reports.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import pandas as pd

# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MovieRecord:
    """The only movie attributes the CSP is allowed to look at."""

    movie_id: int
    title: str
    year: float
    genres: frozenset[str]
    avg_rating: float
    bayes_rating: float
    num_ratings: int


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------
class Constraint(ABC):
    """A constraint over a set of variables (recommendation slots).

    ``is_satisfied`` is the full check for the constraint scope.
    ``partial_is_satisfied`` must be *sound*: it may only return False when the
    partial assignment can never be extended to a satisfying one, which is what
    makes forward checking safe.
    """

    kind = "global"

    def __init__(self, name: str, description: str, scope: Sequence[int]) -> None:
        self.name = name
        self.description = description
        self.scope = tuple(scope)

    def involves(self, variable: int) -> bool:
        return variable in self.scope

    @abstractmethod
    def is_satisfied(self, assignment: Mapping[int, int]) -> bool:
        """Full consistency check for the constraint scope."""

    def partial_is_satisfied(self, assignment: Mapping[int, int]) -> bool:
        if all(variable in assignment for variable in self.scope):
            return self.is_satisfied(assignment)
        return True

    def is_unary(self) -> bool:
        return False

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<{type(self).__name__} {self.name}>"


class UnaryConstraint(Constraint):
    """A constraint on a single value, applied to every slot's domain."""

    kind = "unary"

    def __init__(
        self,
        name: str,
        description: str,
        variables: Sequence[int],
        movies: Mapping[int, MovieRecord],
    ) -> None:
        super().__init__(name, description, tuple(variables))
        self.movies = movies

    def is_unary(self) -> bool:
        return True

    @abstractmethod
    def allows(self, movie: MovieRecord) -> bool:
        """True when the movie value satisfies this constraint."""

    @abstractmethod
    def violation_reason(self) -> str:
        """Human-readable reason shown when this constraint removes movies."""

    def allows_value(self, movie_id: int) -> bool:
        movie = self.movies.get(int(movie_id))
        return False if movie is None else self.allows(movie)

    def is_satisfied(self, assignment: Mapping[int, int]) -> bool:
        return True  # enforced during domain construction


class AllDifferentConstraint(Constraint):
    kind = "binary"

    def __init__(self, scope: Sequence[int]) -> None:
        super().__init__("Distinct movies", "No movie may appear in more than one slot", scope)

    def is_satisfied(self, assignment: Mapping[int, int]) -> bool:
        values = [assignment[v] for v in self.scope if v in assignment]
        return len(values) == len(set(values))

    def partial_is_satisfied(self, assignment: Mapping[int, int]) -> bool:
        return self.is_satisfied(assignment)


class MaxGenreCountConstraint(Constraint):
    kind = "global"

    def __init__(
        self, max_count: int, movie_genres: Mapping[int, frozenset[str]], scope: Sequence[int]
    ) -> None:
        super().__init__(
            "Genre cap",
            f"At most {max_count} recommendation(s) may share any single genre",
            scope,
        )
        self.max_count = int(max_count)
        self.movie_genres = movie_genres

    def is_satisfied(self, assignment: Mapping[int, int]) -> bool:
        counts: dict[str, int] = {}
        for variable in self.scope:
            if variable not in assignment:
                continue
            for genre in self.movie_genres.get(assignment[variable], ()):
                counts[genre] = counts.get(genre, 0) + 1
                if counts[genre] > self.max_count:
                    return False
        return True

    def partial_is_satisfied(self, assignment: Mapping[int, int]) -> bool:
        return self.is_satisfied(assignment)


class MinGenreDiversityConstraint(Constraint):
    kind = "global"

    def __init__(
        self, min_distinct: int, movie_genres: Mapping[int, frozenset[str]], scope: Sequence[int]
    ) -> None:
        super().__init__(
            "Genre diversity",
            f"Recommendations must cover at least {min_distinct} distinct genres",
            scope,
        )
        self.min_distinct = int(min_distinct)
        self.movie_genres = movie_genres

    def is_satisfied(self, assignment: Mapping[int, int]) -> bool:
        if not all(v in assignment for v in self.scope):
            return False
        distinct: set[str] = set()
        for variable in self.scope:
            distinct |= self.movie_genres.get(assignment[variable], frozenset())
        return len(distinct) >= self.min_distinct

    def partial_is_satisfied(self, assignment: Mapping[int, int]) -> bool:
        distinct: set[str] = set()
        unassigned = 0
        for variable in self.scope:
            if variable in assignment:
                distinct |= self.movie_genres.get(assignment[variable], frozenset())
            else:
                unassigned += 1
        return len(distinct) + unassigned >= self.min_distinct


class PreferenceOrderConstraint(Constraint):
    """Optional: slot i must not be worse than slot i+1 (removes permutations)."""

    kind = "binary"

    def __init__(self, scores: Mapping[int, float], scope: Sequence[int]) -> None:
        super().__init__(
            "Preference order",
            "Slots are ordered by decreasing Bayesian probability",
            scope,
        )
        self.scores = scores

    def is_satisfied(self, assignment: Mapping[int, int]) -> bool:
        values = sorted((v for v in self.scope if v in assignment))
        for left, right in zip(values, values[1:]):
            if self.scores.get(assignment[left], 0.0) < self.scores.get(assignment[right], 0.0):
                return False
        return True

    def partial_is_satisfied(self, assignment: Mapping[int, int]) -> bool:
        return self.is_satisfied(assignment)


# ---------------------------------------------------------------------------
# Movie-specific unary constraints
# ---------------------------------------------------------------------------
class GenreRequirementConstraint(UnaryConstraint):
    def __init__(
        self, required: Sequence[str], variables: Sequence[int], movies: Mapping[int, MovieRecord]
    ) -> None:
        super().__init__(
            "Selected genres",
            f"Movie must belong to at least one selected genre ({', '.join(sorted(required))})",
            variables,
            movies,
        )
        self.required = frozenset(required)

    def allows(self, movie: MovieRecord) -> bool:
        return bool(movie.genres & self.required)

    def violation_reason(self) -> str:
        return "does not match any selected genre"


class GenreExclusionConstraint(UnaryConstraint):
    def __init__(
        self, disliked: Sequence[str], variables: Sequence[int], movies: Mapping[int, MovieRecord]
    ) -> None:
        super().__init__(
            "Disliked genres",
            f"Movie must not contain any disliked genre ({', '.join(sorted(disliked))})",
            variables,
            movies,
        )
        self.disliked = frozenset(disliked)

    def allows(self, movie: MovieRecord) -> bool:
        return not (movie.genres & self.disliked)

    def violation_reason(self) -> str:
        return "belongs to a disliked genre"


class YearRangeConstraint(UnaryConstraint):
    def __init__(
        self, min_year: int, max_year: int, variables: Sequence[int], movies: Mapping[int, MovieRecord]
    ) -> None:
        super().__init__(
            "Release year",
            f"Release year must be between {min_year} and {max_year}",
            variables,
            movies,
        )
        self.min_year = int(min_year)
        self.max_year = int(max_year)

    def allows(self, movie: MovieRecord) -> bool:
        return self.min_year <= movie.year <= self.max_year

    def violation_reason(self) -> str:
        return f"released outside {self.min_year}-{self.max_year}"


class MinAverageRatingConstraint(UnaryConstraint):
    def __init__(
        self, min_rating: float, variables: Sequence[int], movies: Mapping[int, MovieRecord]
    ) -> None:
        super().__init__(
            "Minimum rating",
            f"Average dataset rating must be at least {min_rating:.2f}",
            variables,
            movies,
        )
        self.min_rating = float(min_rating)

    def allows(self, movie: MovieRecord) -> bool:
        return movie.avg_rating >= self.min_rating

    def violation_reason(self) -> str:
        return f"average rating below {self.min_rating:.2f}"


class MinimumRatingsConstraint(UnaryConstraint):
    def __init__(
        self, min_ratings: int, variables: Sequence[int], movies: Mapping[int, MovieRecord]
    ) -> None:
        super().__init__(
            "Rating volume",
            f"Movie must have at least {min_ratings} ratings",
            variables,
            movies,
        )
        self.min_ratings = int(min_ratings)

    def allows(self, movie: MovieRecord) -> bool:
        return movie.num_ratings >= self.min_ratings

    def violation_reason(self) -> str:
        return f"fewer than {self.min_ratings} ratings"


class WatchedExclusionConstraint(UnaryConstraint):
    def __init__(
        self, watched: Sequence[int], variables: Sequence[int], movies: Mapping[int, MovieRecord]
    ) -> None:
        super().__init__(
            "Already watched",
            "Movies the viewer has already seen are excluded",
            variables,
            movies,
        )
        self.watched = frozenset(int(m) for m in watched)

    def allows(self, movie: MovieRecord) -> bool:
        return movie.movie_id not in self.watched

    def violation_reason(self) -> str:
        return "already watched"


# ---------------------------------------------------------------------------
# Search bookkeeping
# ---------------------------------------------------------------------------
@dataclass
class FilterStep:
    """One domain-filtering step, used for the candidate funnel in the UI."""

    name: str
    description: str
    before: int
    after: int

    @property
    def removed(self) -> int:
        return self.before - self.after


@dataclass
class SearchStats:
    variables: int
    initial_domain_size: int
    filtered_domain_size: int = 0
    nodes_expanded: int = 0
    backtracks: int = 0
    forward_checks: int = 0
    values_pruned: int = 0
    elapsed_ms: float = 0.0
    filter_steps: list[FilterStep] = field(default_factory=list)
    eliminated_by_constraint: dict[str, int] = field(default_factory=dict)
    trace: list[str] = field(default_factory=list)

    @property
    def total_eliminated(self) -> int:
        return self.initial_domain_size - self.filtered_domain_size

    def funnel(self) -> list[FilterStep]:
        return list(self.filter_steps)


@dataclass
class CSPResult:
    status: str  # "solved" | "infeasible"
    assignment: dict[int, int]
    stats: SearchStats
    message: str = ""

    @property
    def is_solved(self) -> bool:
        return self.status == "solved"

    def ordered_movie_ids(self) -> list[int]:
        return [self.assignment[slot] for slot in sorted(self.assignment)]


# ---------------------------------------------------------------------------
# Generic solver
# ---------------------------------------------------------------------------
class SearchLimitError(RuntimeError):
    """Raised when the search tree exceeds the configured node limit."""


class CSPSolver:
    """Backtracking CSP solver with domain filtering and forward checking."""

    def __init__(
        self,
        variables: Sequence[int],
        domains: Mapping[int, Sequence[int]],
        constraints: Sequence[Constraint],
        value_priority: Mapping[int, Mapping[int, float]] | None = None,
        max_nodes: int = 100_000,
    ) -> None:
        self.variables = list(variables)
        self.domains: dict[int, list[int]] = {v: list(domains[v]) for v in self.variables}
        self.constraints = list(constraints)
        self.value_priority = value_priority or {}
        self.max_nodes = max_nodes
        initial = len(self.domains[self.variables[0]]) if self.variables else 0
        self.stats = SearchStats(
            variables=len(self.variables), initial_domain_size=initial
        )
        self.assignment: dict[int, int] = {}
        self._base_domains: dict[int, list[int]] = {}
        self._neighbours: dict[int, list[Constraint]] = {v: [] for v in self.variables}
        for constraint in self.constraints:
            for variable in constraint.scope:
                self._neighbours.setdefault(variable, []).append(constraint)

    # -- domain filtering -------------------------------------------------
    def filter_domains(self) -> None:
        """Apply unary constraints slot by slot and log the candidate funnel."""
        unary = [c for c in self.constraints if c.is_unary()]
        for constraint in unary:
            before = len(self.domains[self.variables[0]]) if self.variables else 0
            for variable in self.variables:
                self.domains[variable] = [
                    movie_id
                    for movie_id in self.domains[variable]
                    if constraint.allows_value(movie_id)
                ]
            after = len(self.domains[self.variables[0]]) if self.variables else 0
            step = FilterStep(constraint.name, constraint.description, before, after)
            self.stats.filter_steps.append(step)
            self.stats.eliminated_by_constraint[constraint.name] = step.removed

        self.stats.filtered_domain_size = (
            len(self.domains[self.variables[0]]) if self.variables else 0
        )
        self._base_domains = {v: list(d) for v, d in self.domains.items()}

    # -- consistency ------------------------------------------------------
    def _consistent(self, assignment: Mapping[int, int]) -> bool:
        return all(
            constraint.partial_is_satisfied(assignment)
            for constraint in self.constraints
            if not constraint.is_unary()
        )

    def _forward_check(self, variable: int, value: int) -> tuple[bool, dict[int, list[int]]]:
        removed: dict[int, list[int]] = {}
        trial = dict(self.assignment)
        trial[variable] = value
        for constraint in self._neighbours.get(variable, []):
            if constraint.is_unary():
                continue
            for neighbour in constraint.scope:
                if neighbour == variable or neighbour in self.assignment:
                    continue
                self.stats.forward_checks += 1
                kept: list[int] = []
                for candidate in self.domains[neighbour]:
                    check = dict(trial)
                    check[neighbour] = candidate
                    if constraint.partial_is_satisfied(check):
                        kept.append(candidate)
                    else:
                        removed.setdefault(neighbour, []).append(candidate)
                self.domains[neighbour] = kept
                if not kept:
                    return False, removed
        return True, removed

    def _restore(self, removed: Mapping[int, list[int]]) -> None:
        for variable, values in removed.items():
            base_order = {value: index for index, value in enumerate(self._base_domains[variable])}
            merged = set(self.domains[variable]) | set(values)
            self.domains[variable] = sorted(merged, key=base_order.get)
            self.stats.values_pruned += len(values)

    # -- search -----------------------------------------------------------
    def _select_variable(self) -> int | None:
        unassigned = [v for v in self.variables if v not in self.assignment]
        if not unassigned:
            return None
        return min(unassigned, key=lambda v: (len(self.domains[v]), v))

    def _ordered_values(self, variable: int) -> list[int]:
        """Preference-aware value ordering (Bayesian probability, best first)."""
        values = list(self.domains[variable])
        priority = self.value_priority.get(variable)
        if not priority:
            return values
        return sorted(values, key=lambda movie_id: -float(priority.get(movie_id, 0.0)))

    def solve(self) -> CSPResult:
        started = time.perf_counter()
        self.filter_domains()
        empty = [v for v in self.variables if not self.domains[v]]
        if empty:
            self.stats.elapsed_ms = (time.perf_counter() - started) * 1000
            message = self._empty_domain_message()
            self.stats.trace.append(message)
            return CSPResult("infeasible", {}, self.stats, message)

        try:
            solved = self._backtrack()
        except SearchLimitError:
            self.stats.elapsed_ms = (time.perf_counter() - started) * 1000
            message = (
                "The constraint search hit its safety limit before proving a result. "
                "Relax the genre cap, diversity or rating filters and try again."
            )
            self.stats.trace.append(message)
            return CSPResult("infeasible", {}, self.stats, message)

        self.stats.elapsed_ms = (time.perf_counter() - started) * 1000
        if not solved:
            message = (
                "No assignment satisfies all constraints at the same time. "
                "Relax a filter or reduce the number of slots."
            )
            self.stats.trace.append(message)
            return CSPResult("infeasible", {}, self.stats, message)

        return CSPResult(
            "solved",
            dict(self.assignment),
            self.stats,
            f"All {len(self.assignment)} slots assigned; every constraint satisfied.",
        )

    def _empty_domain_message(self) -> str:
        failing = [step for step in self.stats.filter_steps if step.after == 0]
        if failing:
            step = failing[-1]
            return (
                f"The domain became empty after '{step.name}' "
                f"({step.description}): {step.before} movies before, 0 after. "
                "Relax this filter to continue."
            )
        return "A constraint left an empty domain before search started."

    def _backtrack(self) -> bool:
        if len(self.assignment) == len(self.variables):
            return self._consistent(self.assignment)

        variable = self._select_variable()
        if variable is None:  # pragma: no cover - guarded above
            return False
        self.stats.nodes_expanded += 1
        if self.stats.nodes_expanded > self.max_nodes:  # pragma: no cover - safety valve
            raise SearchLimitError("CSP search exceeded the node limit")

        for value in self._ordered_values(variable):
            self.assignment[variable] = value
            if self._consistent(self.assignment):
                feasible, removed = self._forward_check(variable, value)
                if feasible and self._backtrack():
                    return True
                self._restore(removed)
            else:
                self.stats.values_pruned += 1
            del self.assignment[variable]
            self.stats.backtracks += 1

        return False


# ---------------------------------------------------------------------------
# Movie CSP
# ---------------------------------------------------------------------------
@dataclass
class MovieCSPPreferences:
    """Hard constraints selected by the viewer."""

    favorite_genres: list[str]
    disliked_genres: list[str]
    min_rating: float
    min_year: int
    max_year: int
    n_recommendations: int
    watched_movie_ids: set[int] = field(default_factory=set)
    max_per_genre: int | None = None
    min_genre_diversity: int | None = None
    min_num_ratings: int = 0
    enforce_ranking_order: bool = False


def _records_from_candidates(candidates: pd.DataFrame) -> dict[int, MovieRecord]:
    records: dict[int, MovieRecord] = {}
    for row in candidates.itertuples(index=False):
        genres = row.genres if isinstance(row.genres, (list, tuple, set, frozenset)) else ()
        year = float(row.year) if not pd.isna(row.year) else float("nan")
        records[int(row.movie_id)] = MovieRecord(
            movie_id=int(row.movie_id),
            title=str(row.title),
            year=year,
            genres=frozenset(genres),
            avg_rating=float(row.avg_rating),
            bayes_rating=float(row.bayes_avg_rating),
            num_ratings=int(row.num_ratings),
        )
    return records


def build_movie_csp(
    candidates: pd.DataFrame,
    preferences: MovieCSPPreferences,
    probabilities: Mapping[int, float] | None = None,
) -> CSPSolver:
    """Compose the recommendation CSP: slots x eligible movies."""
    records = _records_from_candidates(candidates)
    slots = list(range(int(preferences.n_recommendations)))
    domains = {slot: list(records.keys()) for slot in slots}

    constraints: list[Constraint] = []
    if preferences.favorite_genres:
        constraints.append(
            GenreRequirementConstraint(preferences.favorite_genres, slots, records)
        )
    if preferences.disliked_genres:
        constraints.append(
            GenreExclusionConstraint(preferences.disliked_genres, slots, records)
        )
    constraints.append(
        YearRangeConstraint(preferences.min_year, preferences.max_year, slots, records)
    )
    constraints.append(
        MinAverageRatingConstraint(preferences.min_rating, slots, records)
    )
    if preferences.min_num_ratings > 0:
        constraints.append(
            MinimumRatingsConstraint(preferences.min_num_ratings, slots, records)
        )
    if preferences.watched_movie_ids:
        constraints.append(
            WatchedExclusionConstraint(
                sorted(preferences.watched_movie_ids), slots, records
            )
        )

    constraints.append(AllDifferentConstraint(slots))

    genre_map = {movie_id: record.genres for movie_id, record in records.items()}
    if preferences.max_per_genre and int(preferences.max_per_genre) > 0:
        constraints.append(
            MaxGenreCountConstraint(int(preferences.max_per_genre), genre_map, slots)
        )
    if preferences.min_genre_diversity and int(preferences.min_genre_diversity) > 0:
        constraints.append(
            MinGenreDiversityConstraint(int(preferences.min_genre_diversity), genre_map, slots)
        )
    if preferences.enforce_ranking_order and probabilities:
        for index in range(len(slots) - 1):
            constraints.append(
                PreferenceOrderConstraint(probabilities, (slots[index], slots[index + 1]))
            )

    value_priority = (
        {slot: probabilities for slot in slots} if probabilities else None
    )
    return CSPSolver(slots, domains, constraints, value_priority=value_priority)


def solve_recommendations(
    candidates: pd.DataFrame,
    preferences: MovieCSPPreferences,
    probabilities: Mapping[int, float],
) -> CSPResult:
    """Run the CSP over the candidate pool and return a complete assignment."""
    if candidates.empty:
        stats = SearchStats(
            variables=int(preferences.n_recommendations),
            initial_domain_size=0,
            filtered_domain_size=0,
        )
        stats.trace.append("No candidate movies were supplied to the CSP.")
        return CSPResult(
            "infeasible", {}, stats, "No candidates available before constraint filtering."
        )
    solver = build_movie_csp(candidates, preferences, probabilities)
    return solver.solve()

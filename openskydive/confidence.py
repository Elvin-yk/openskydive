"""Per-output-length calibration for response-level confidence.

OpenSkydive protocol v2 models emit one scalar confidence in ``[0, 100]`` for a
complete response: either one action or an MTP chunk of ``n_actions`` actions
(``1..MAX_ACTIONS``).  A chunk is less likely to succeed end-to-end than a
single action, so one global threshold is not sufficient.  This module keeps
an independent reliability table per output length and calibrates a raw model
confidence into the probability that the complete response succeeds.

The implementation is pure Python and deterministic: isotonic regression is
fit with the Pool Adjacent Violators Algorithm (PAVA), interpolation is
piecewise linear, and serialization uses JSON without any numeric dependency.

Calibration boundaries
----------------------
A fitted table contains only the observed raw-confidence points and their
isotonic probabilities.  Values below the smallest observed confidence clamp
to the first fitted probability and values above the largest observed
confidence clamp to the last fitted one.  Endpoints ``(0, 0)`` and
``(100, 1)`` are deliberately not added because sparse data does not justify
overriding the observed boundary behavior.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

MAX_ACTIONS = 8
DEFAULT_MAX_ACTIONS = 3
DEFAULT_TARGET_SUCCESS = 0.9
SERIALIZATION_VERSION = 1
ECE_BINS = 10

Route = Literal["L1", "L2"]


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _validate_confidence(raw_confidence: Any) -> float:
    value = _finite_number(raw_confidence, "raw_confidence")
    if not 0.0 <= value <= 100.0:
        raise ValueError(f"raw_confidence must be in [0, 100], got {raw_confidence!r}")
    return value


def _validate_n_actions(n_actions: Any) -> int:
    if isinstance(n_actions, bool) or not isinstance(n_actions, int):
        raise ValueError(f"n_actions must be an integer in 1..{MAX_ACTIONS}, got {n_actions!r}")
    if not 1 <= n_actions <= MAX_ACTIONS:
        raise ValueError(f"n_actions must be in 1..{MAX_ACTIONS}, got {n_actions!r}")
    return n_actions


def _validate_positive_actions(n_actions: Any) -> int:
    if isinstance(n_actions, bool) or not isinstance(n_actions, int):
        raise ValueError(f"n_actions must be an integer >= 1, got {n_actions!r}")
    if n_actions < 1:
        raise ValueError(f"n_actions must be >= 1, got {n_actions!r}")
    return n_actions


def _validate_target(target_success: Any) -> float:
    return _finite_number(target_success, "target_success")


def joint_success_from_per_step(per_step: float, n_actions: int) -> float:
    """Return the joint success probability of ``n_actions`` independent steps.

    ``per_step`` is clamped to ``[0, 1]`` before exponentiation.  ``n_actions``
    must be an integer greater than or equal to one.
    """

    probability = _finite_number(per_step, "per_step")
    probability = min(1.0, max(0.0, probability))
    count = _validate_positive_actions(n_actions)
    return probability ** count


@dataclass(frozen=True)
class CalibrationSample:
    """One labeled inference outcome for length-aware calibration."""

    raw_confidence: float
    n_actions: int
    success: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_confidence", _validate_confidence(self.raw_confidence))
        object.__setattr__(self, "n_actions", _validate_n_actions(self.n_actions))
        if not isinstance(self.success, bool):
            raise ValueError(f"success must be a bool, got {self.success!r}")


def _coerce_sample(sample: Any) -> CalibrationSample:
    if isinstance(sample, CalibrationSample):
        return sample
    if isinstance(sample, (tuple, list)):
        if len(sample) != 3:
            raise ValueError("sample tuples must be (raw_confidence, n_actions, success)")
        return CalibrationSample(sample[0], sample[1], sample[2])
    raise ValueError(
        "samples must contain CalibrationSample instances or "
        "(raw_confidence, n_actions, success) tuples"
    )


def _materialize_samples(
    samples: Iterable[CalibrationSample | tuple[float, int, bool]],
) -> list[CalibrationSample]:
    try:
        iterator = iter(samples)
    except TypeError as exc:
        raise ValueError("samples must be an iterable of calibration samples") from exc
    return [_coerce_sample(item) for item in iterator]


def _isotonic_breakpoints(samples: Sequence[CalibrationSample]) -> list[tuple[float, float]]:
    """Fit a non-decreasing reliability table with weighted PAVA.

    Duplicate raw-confidence values are first aggregated by averaging their
    binary outcomes with sample-count weights.  The returned breakpoints keep
    every observed raw domain point, including flat steps produced by PAVA.
    """

    grouped: dict[float, list[int]] = {}
    for sample in samples:
        bucket = grouped.setdefault(sample.raw_confidence, [0, 0])
        bucket[0] += 1
        bucket[1] += 1 if sample.success else 0

    raw_values = sorted(grouped)
    # Each block is (start_index, end_index, weight, weighted_outcome_sum).
    blocks: list[tuple[int, int, float, float]] = []
    for index, raw in enumerate(raw_values):
        count, successes = grouped[raw]
        blocks.append((index, index, float(count), float(successes)))
        while len(blocks) >= 2:
            prev = blocks[-2]
            curr = blocks[-1]
            if prev[3] / prev[2] <= curr[3] / curr[2]:
                break
            blocks.pop()
            blocks[-1] = (
                prev[0],
                curr[1],
                prev[2] + curr[2],
                prev[3] + curr[3],
            )

    fitted = [0.0] * len(raw_values)
    for start, end, weight, outcome_sum in blocks:
        probability = min(1.0, max(0.0, outcome_sum / weight))
        for index in range(start, end + 1):
            fitted[index] = probability
    return [(raw, fitted[index]) for index, raw in enumerate(raw_values)]


def _interpolate(breakpoints: Sequence[tuple[float, float]], raw_confidence: float) -> float:
    """Piecewise-linear interpolation with boundary clamping."""

    first_x, first_p = breakpoints[0]
    if raw_confidence <= first_x:
        return first_p
    last_x, last_p = breakpoints[-1]
    if raw_confidence >= last_x:
        return last_p

    lo = 0
    hi = len(breakpoints) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if breakpoints[mid][0] <= raw_confidence:
            lo = mid
        else:
            hi = mid
    x0, p0 = breakpoints[lo]
    x1, p1 = breakpoints[hi]
    if x1 == x0:
        return p1
    fraction = (raw_confidence - x0) / (x1 - x0)
    value = p0 + (p1 - p0) * fraction
    return min(1.0, max(0.0, value))


def _threshold_for_breakpoints(
    breakpoints: Sequence[tuple[float, float]], target_success: float
) -> float:
    if breakpoints[0][1] >= target_success:
        return 0.0
    for (x0, p0), (x1, p1) in zip(breakpoints, breakpoints[1:]):
        if p1 >= target_success:
            if p1 <= p0:
                return x1
            fraction = (target_success - p0) / (p1 - p0)
            return x0 + fraction * (x1 - x0)
    return 100.0


def _fallback_threshold(n_actions: int, target_success: float) -> float:
    if target_success <= 0.0:
        return 0.0
    if target_success >= 1.0:
        return 100.0
    root = target_success if n_actions == 1 else target_success ** (1.0 / n_actions)
    return min(100.0, max(0.0, 100.0 * root))


def _expected_calibration_error(
    probabilities: Sequence[float],
    outcomes: Sequence[float],
    bins: int = ECE_BINS,
) -> float:
    if not probabilities:
        return 0.0
    counts = [0] * bins
    probability_sums = [0.0] * bins
    outcome_sums = [0.0] * bins
    for probability, outcome in zip(probabilities, outcomes):
        clamped = min(1.0, max(0.0, probability))
        index = min(bins - 1, max(0, int(math.floor(clamped * bins))))
        counts[index] += 1
        probability_sums[index] += clamped
        outcome_sums[index] += outcome
    total = len(probabilities)
    error = 0.0
    for count, probability_sum, outcome_sum in zip(counts, probability_sums, outcome_sums):
        if count:
            mean_probability = probability_sum / count
            mean_outcome = outcome_sum / count
            error += (count / total) * abs(mean_probability - mean_outcome)
    return error


class LengthCalibrator:
    """Independent isotonic reliability tables keyed by response length."""

    def __init__(self) -> None:
        self.tables: dict[int, list[tuple[float, float]]] = {}
        self.counts: dict[int, int] = {}

    def fit(
        self,
        samples: Iterable[CalibrationSample | tuple[float, int, bool]],
    ) -> LengthCalibrator:
        """Fit per-length reliability tables, replacing any previous fit.

        Every sample is validated before any state is changed.  An empty input
        or an invalid sample raises ``ValueError``.
        """

        materialized = _materialize_samples(samples)
        if not materialized:
            raise ValueError("at least one calibration sample is required")

        grouped: dict[int, list[CalibrationSample]] = {}
        for sample in materialized:
            grouped.setdefault(sample.n_actions, []).append(sample)

        tables: dict[int, list[tuple[float, float]]] = {}
        counts: dict[int, int] = {}
        for n_actions in sorted(grouped):
            group = grouped[n_actions]
            tables[n_actions] = _isotonic_breakpoints(group)
            counts[n_actions] = len(group)

        self.tables = tables
        self.counts = counts
        return self

    def calibrate(self, raw_confidence: float, n_actions: int = 1) -> float:
        """Calibrate confidence into joint success probability for a response.

        The result is the estimated probability in ``[0, 1]`` that the complete
        response (all ``n_actions`` actions) succeeds.

        If a table exists for ``n_actions`` it is used directly.  Otherwise, if
        a single-action table exists, its calibrated probability ``p_single`` is
        raised to ``n_actions``.  This is an independence approximation: it
        assumes each action in the chunk succeeds conditionally independently
        with probability ``p_single`` given the response-level confidence.
        With no fitted single-action table, ``(raw_confidence / 100) **
        n_actions`` is used.
        """

        raw = _validate_confidence(raw_confidence)
        count = _validate_n_actions(n_actions)

        points = self.tables.get(count)
        if points:
            return _interpolate(points, raw)

        if count != 1:
            single_points = self.tables.get(1)
            if single_points:
                p_single = _interpolate(single_points, raw)
                return joint_success_from_per_step(p_single, count)

        return joint_success_from_per_step(raw / 100.0, count)

    def calibrate_per_step(self, raw_confidence: float, n_actions: int = 1) -> float:
        """Return the per-step geometric-mean success probability.

        If a table exists for ``n_actions``, the joint calibrated probability
        is converted with ``joint ** (1 / n_actions)``, which is the per-step
        geometric mean implied by that joint table.  Otherwise this falls back
        to the length-1 table or, if absent, ``raw_confidence / 100``.
        """

        raw = _validate_confidence(raw_confidence)
        count = _validate_n_actions(n_actions)

        if self.tables.get(count):
            joint = self.calibrate(raw, count)
            return min(1.0, max(0.0, joint)) ** (1.0 / count)
        if self.tables.get(1):
            return self.calibrate(raw, 1)
        return raw / 100.0

    def threshold_for_length(
        self,
        n_actions: int,
        target_success: float = DEFAULT_TARGET_SUCCESS,
    ) -> float:
        """Return the raw confidence needed to reach ``target_success``.

        The result is the smallest raw confidence in ``[0, 100]`` for which
        ``calibrate(raw, n_actions) >= target_success`` (computed from the
        piecewise-linear breakpoints or the exact fallback formula).  It
        returns ``0.0`` when ``target_success <= 0`` and ``100.0`` when the
        target is impossible.  Because ``100.0`` is also a legitimate feasible
        threshold, escalation should compare calibrated probability or use
        :meth:`should_escalate` when the target may be impossible.
        """

        count = _validate_n_actions(n_actions)
        target = _validate_target(target_success)
        if target <= 0.0:
            return 0.0
        if target > 1.0:
            return 100.0
        if self.calibrate(0.0, count) >= target:
            return 0.0
        if self.calibrate(100.0, count) < target:
            return 100.0

        points = self.tables.get(count)
        if points:
            candidate = _threshold_for_breakpoints(points, target)
        elif count != 1 and self.tables.get(1):
            candidate = self.threshold_for_length(1, target ** (1.0 / count))
        else:
            candidate = _fallback_threshold(count, target)

        candidate = min(100.0, max(0.0, candidate))
        if self.calibrate(candidate, count) >= target:
            return candidate

        # Guard against floating-point rounding just below the target.
        lo, hi = candidate, 100.0
        if self.calibrate(hi, count) < target:
            return 100.0
        for _ in range(64):
            mid = (lo + hi) / 2.0
            if self.calibrate(mid, count) >= target:
                hi = mid
            else:
                lo = mid
        return hi

    def should_escalate(
        self,
        raw_confidence: float,
        n_actions: int,
        target_success: float = DEFAULT_TARGET_SUCCESS,
    ) -> bool:
        """Return ``True`` when calibrated joint success is below target.

        This is the L1 -> L2 escalation decision.  For reachable targets it is
        equivalent to ``raw_confidence < threshold_for_length(...)``.  When the
        target is unreachable, ``threshold_for_length`` returns the ``100.0``
        sentinel while this method still escalates at raw confidence ``100``
        because the calibrated probability remains below target.
        """

        raw = _validate_confidence(raw_confidence)
        count = _validate_n_actions(n_actions)
        target = _validate_target(target_success)
        return self.calibrate(raw, count) < target

    def route_tier(
        self,
        raw_confidence: float,
        n_actions: int,
        target_success: float = DEFAULT_TARGET_SUCCESS,
    ) -> Route:
        """Return ``"L1"`` when the response meets target, else ``"L2"``."""

        return "L2" if self.should_escalate(raw_confidence, n_actions, target_success) else "L1"

    def length_thresholds(
        self,
        target_success: float = DEFAULT_TARGET_SUCCESS,
        lengths: Iterable[int] = range(1, MAX_ACTIONS + 1),
    ) -> dict[int, float]:
        """Return ``{n_actions: raw_threshold}`` for each requested length."""

        target = _validate_target(target_success)
        try:
            iterator = iter(lengths)
        except TypeError as exc:
            raise ValueError("lengths must be an iterable of n_actions values") from exc
        thresholds: dict[int, float] = {}
        for length in iterator:
            count = _validate_n_actions(length)
            thresholds[count] = self.threshold_for_length(count, target)
        return thresholds

    def evaluate(
        self,
        samples: Iterable[CalibrationSample | tuple[float, int, bool]],
    ) -> dict[int, dict[str, Any]]:
        """Evaluate raw and calibrated confidence per output length.

        The returned mapping is keyed by ``n_actions``.  Each entry contains:

        * ``n``: sample count for that length
        * ``mean_brier``: mean squared error of ``raw_confidence / 100`` against
          the whole-response success label
        * ``calibrated_brier``: mean squared error of :meth:`calibrate` against
          the whole-response success label
        * ``mean_raw``: mean raw confidence on the ``0..100`` scale
        * ``mean_success``: observed success rate
        * ``ece``: expected calibration error of calibrated probabilities using
          ``ECE_BINS`` fixed equal-width bins over ``[0, 1]``
        * ``raw_ece``: the same ECE using uncalibrated ``raw_confidence / 100``
        """

        materialized = _materialize_samples(samples)
        if not materialized:
            raise ValueError("at least one calibration sample is required to evaluate")

        grouped: dict[int, list[CalibrationSample]] = {}
        for sample in materialized:
            grouped.setdefault(sample.n_actions, []).append(sample)

        report: dict[int, dict[str, Any]] = {}
        for n_actions in sorted(grouped):
            group = grouped[n_actions]
            outcomes = [1.0 if sample.success else 0.0 for sample in group]
            raw_probabilities = [sample.raw_confidence / 100.0 for sample in group]
            calibrated_probabilities = [
                self.calibrate(sample.raw_confidence, n_actions) for sample in group
            ]
            count = len(group)
            report[n_actions] = {
                "n": count,
                "mean_brier": sum(
                    (probability - outcome) ** 2
                    for probability, outcome in zip(raw_probabilities, outcomes)
                )
                / count,
                "calibrated_brier": sum(
                    (probability - outcome) ** 2
                    for probability, outcome in zip(calibrated_probabilities, outcomes)
                )
                / count,
                "mean_raw": sum(sample.raw_confidence for sample in group) / count,
                "mean_success": sum(outcomes) / count,
                "ece": _expected_calibration_error(calibrated_probabilities, outcomes),
                "raw_ece": _expected_calibration_error(raw_probabilities, outcomes),
            }
        return report

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this calibrator."""

        lengths = sorted(self.tables)
        return {
            "version": SERIALIZATION_VERSION,
            "max_actions": MAX_ACTIONS,
            "counts": {str(n): int(self.counts[n]) for n in lengths},
            "breakpoints": {
                str(n): [[float(x), float(p)] for x, p in self.tables[n]]
                for n in lengths
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LengthCalibrator:
        """Restore a calibrator from :meth:`to_dict` output."""

        if not isinstance(data, Mapping):
            raise ValueError("calibrator data must be a JSON object")
        version = data.get("version")
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version != SERIALIZATION_VERSION
        ):
            raise ValueError(
                f"unsupported calibration version {version!r}; expected {SERIALIZATION_VERSION}"
            )
        if "max_actions" in data:
            max_actions = data["max_actions"]
            if (
                isinstance(max_actions, bool)
                or not isinstance(max_actions, int)
                or max_actions != MAX_ACTIONS
            ):
                raise ValueError(
                    f"unsupported max_actions {max_actions!r}; expected {MAX_ACTIONS}"
                )

        raw_counts = data.get("counts")
        raw_breakpoints = data.get("breakpoints")
        if not isinstance(raw_counts, Mapping) or not isinstance(raw_breakpoints, Mapping):
            raise ValueError("calibration data must include 'counts' and 'breakpoints' mappings")

        counts: dict[int, int] = {}
        for raw_key, raw_count in raw_counts.items():
            n_actions = _parse_length_key(raw_key)
            if n_actions in counts:
                raise ValueError(f"duplicate count entry for n_actions={n_actions}")
            if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count <= 0:
                raise ValueError(f"count for n_actions={n_actions} must be a positive integer")
            counts[n_actions] = raw_count

        tables: dict[int, list[tuple[float, float]]] = {}
        for raw_key, raw_points in raw_breakpoints.items():
            n_actions = _parse_length_key(raw_key)
            if n_actions in tables:
                raise ValueError(f"duplicate breakpoint entry for n_actions={n_actions}")
            if (
                not isinstance(raw_points, Sequence)
                or isinstance(raw_points, (str, bytes))
                or not raw_points
            ):
                raise ValueError(f"breakpoints for n_actions={n_actions} must be a non-empty list")
            points: list[tuple[float, float]] = []
            for raw_point in raw_points:
                if not isinstance(raw_point, (list, tuple)) or len(raw_point) != 2:
                    raise ValueError(
                        f"breakpoint for n_actions={n_actions} must be [raw, probability]"
                    )
                x = _validate_confidence(raw_point[0])
                probability = _finite_number(raw_point[1], "calibrated probability")
                if not 0.0 <= probability <= 1.0:
                    raise ValueError(
                        f"calibrated probability for n_actions={n_actions} must be in [0, 1]"
                    )
                if points and x <= points[-1][0]:
                    raise ValueError(
                        f"breakpoints for n_actions={n_actions} must have strictly increasing raw values"
                    )
                if points and probability < points[-1][1]:
                    raise ValueError(
                        f"breakpoints for n_actions={n_actions} must be non-decreasing"
                    )
                points.append((x, probability))
            tables[n_actions] = points

        if set(counts) != set(tables):
            raise ValueError("counts and breakpoints must describe the same n_actions values")
        for n_actions, points in tables.items():
            if counts[n_actions] < len(points):
                raise ValueError(
                    f"count for n_actions={n_actions} cannot be smaller than its breakpoint count"
                )

        calibrator = cls()
        calibrator.tables = {n: tables[n] for n in sorted(tables)}
        calibrator.counts = {n: counts[n] for n in sorted(counts)}
        return calibrator

    def save(self, path: str | Path) -> None:
        """Write the calibrator to a UTF-8 JSON file."""

        target = Path(path)
        with open(target, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(
                self.to_dict(),
                handle,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            handle.write("\n")

    @classmethod
    def load(cls, path: str | Path) -> LengthCalibrator:
        """Load a calibrator from a JSON file written by :meth:`save`."""

        with open(Path(path), "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, Mapping):
            raise ValueError("calibrator file must contain a JSON object")
        return cls.from_dict(data)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LengthCalibrator):
            return NotImplemented
        return self.tables == other.tables and self.counts == other.counts


def _parse_length_key(key: Any) -> int:
    if isinstance(key, bool):
        raise ValueError(f"invalid n_actions key {key!r}")
    if isinstance(key, int):
        return _validate_n_actions(key)
    if isinstance(key, str) and key.isascii() and key.isdigit():
        return _validate_n_actions(int(key))
    raise ValueError(f"invalid n_actions key {key!r}")


@dataclass(frozen=True)
class ConfidenceDecision:
    """Routing decision derived from one response-level confidence scalar."""

    raw: float
    n_actions: int
    calibrated_success: float
    target: float
    threshold: float
    route: Route
    reason: str = ""


def decide_route(
    calibrator: LengthCalibrator | None,
    raw_confidence: float,
    n_actions: int,
    target_success: float = DEFAULT_TARGET_SUCCESS,
) -> ConfidenceDecision:
    """Decide whether a response stays on L1 or escalates to L2.

    When ``calibrator`` is supplied its per-length table and fallback hierarchy
    are used.  When it is ``None``, the raw scalar is treated as a per-step
    probability under the independence assumption.  The route is ``"L2"``
    whenever calibrated joint success is strictly below ``target_success``.
    """

    raw = _validate_confidence(raw_confidence)
    count = _validate_n_actions(n_actions)
    target = _validate_target(target_success)

    if calibrator is None:
        calibrated = joint_success_from_per_step(raw / 100.0, count)
        threshold = LengthCalibrator().threshold_for_length(count, target)
        source = "raw independence fallback"
    else:
        if not isinstance(calibrator, LengthCalibrator):
            raise ValueError("calibrator must be a LengthCalibrator or None")
        calibrated = calibrator.calibrate(raw, count)
        threshold = calibrator.threshold_for_length(count, target)
        source = "length calibration"

    calibrated = min(1.0, max(0.0, calibrated))
    escalate = calibrated < target
    route: Route = "L2" if escalate else "L1"
    comparator = "<" if escalate else ">="
    reason = (
        f"{source}: calibrated joint success {calibrated:.6f} {comparator} "
        f"target {target:.6f}"
    )
    return ConfidenceDecision(
        raw=raw,
        n_actions=count,
        calibrated_success=calibrated,
        target=target,
        threshold=threshold,
        route=route,
        reason=reason,
    )

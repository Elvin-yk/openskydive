"""Per-output-length calibration for response-level confidence.

OpenSkydive protocol v2 models emit **one scalar confidence in [0, 100] per
inference**, describing the **complete response** (one action or an MTP chunk
of ``n_actions`` actions).  The default interpretation (``raw_semantics =
"joint"``) is therefore the model's estimate of the whole-response success
probability -- it is already a joint probability and MUST NOT be raised to the
``n``-th power again during a fallback.

Why calibration is still independent per output length
-------------------------------------------------------
A single calibration curve/threshold can be miscalibrated differently for
1-action and 3-action chunks, so we fit an independent isotonic reliability
table per ``n_actions``.  Routing, however, compares the **equivalent per-step
success rate** with a shared per-step target (or an explicit per-length joint
target)::

    target_joint(n) = target_per_step ** n
    calibrated_per_step(raw, n) = calibrated_joint(raw, n) ** (1 / n)

For example, 95% per-step success is 0.95 joint for a 1-action response and
0.95**3 = 0.857375 joint for a 3-action chunk; with ``target_per_step = 0.90``
both responses stay on L1 (per-step 0.95 >= 0.90).  Comparing raw/calibrated
**joint** values against one fixed 0.90 threshold would wrongly escalate the
3-action chunk.

Fallback semantics
------------------
* ``raw_semantics="joint"`` (default, protocol v2): no table -> calibrated
  joint = ``raw / 100`` (no exponent).  If only a length-1 table exists it is
  applied to the joint probability without an extra power.
* ``raw_semantics="per_step"`` (legacy per-step confidence): implied joint
  input is ``(raw / 100) ** n``; no table -> calibrated joint = that value;
  per-step = ``raw / 100``.

With no table and ``target_per_step=0.90`` the raw thresholds are therefore:
* joint semantics: 90.0, 81.0, 72.9 for n=1, 2, 3 (same per-step quality);
* per_step semantics: 90.0, 90.0, 90.0 for n=1, 2, 3.
The old 1/2/3 thresholds 90 / 94.87 / 96.55 came from applying a joint target
to a per-step raw scalar and are intentionally gone.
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
DEFAULT_TARGET_PER_STEP = 0.90
# Backwards-compatible alias; now interpreted as the per-step routing target.
DEFAULT_TARGET_SUCCESS = DEFAULT_TARGET_PER_STEP
SERIALIZATION_VERSION = 2
ECE_BINS = 10
RAW_SEMANTICS = ("joint", "per_step")

Route = Literal["L1", "L2"]
RawSemantics = Literal["joint", "per_step"]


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


def _validate_raw_semantics(value: Any) -> RawSemantics:
    if value not in RAW_SEMANTICS:
        raise ValueError(f"raw_semantics must be one of {list(RAW_SEMANTICS)}, got {value!r}")
    return value  # type: ignore[return-value]


def _validate_target_per_step(value: Any) -> float:
    # Negative targets are allowed and mean "always pass" (threshold 0.0).
    return _finite_number(value, "target_per_step")


def _validate_target_joint(value: Any) -> float:
    return _finite_number(value, "target_joint_success")


def _target_arg(target_per_step: float | None, target_success: float | None) -> float | None:
    """Resolve the deprecated ``target_success`` alias for the per-step target."""
    if target_success is not None:
        if target_per_step is not None:
            raise ValueError("pass either target_per_step or target_success, not both")
        return target_success
    return target_per_step


def _validate_target_by_length(value: Any) -> dict[int, float]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("target_by_length must be a mapping of n_actions -> target joint success")
    out: dict[int, float] = {}
    for key, target in value.items():
        n = _validate_n_actions(_parse_length_key(key))
        out[n] = _validate_target_joint(target)
    return out


def joint_success_from_per_step(per_step: float, n_actions: int) -> float:
    """Return the joint success probability of ``n_actions`` independent steps."""

    probability = _finite_number(per_step, "per_step")
    probability = min(1.0, max(0.0, probability))
    count = _validate_positive_actions(n_actions)
    return probability ** count


def per_step_from_joint(joint_success: float, n_actions: int) -> float:
    """Return the geometric-mean per-step success implied by a joint probability."""

    joint = _finite_number(joint_success, "joint_success")
    joint = min(1.0, max(0.0, joint))
    count = _validate_positive_actions(n_actions)
    return joint ** (1.0 / count)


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
    """Fit a non-decreasing reliability table with weighted PAVA."""

    grouped: dict[float, list[int]] = {}
    for sample in samples:
        bucket = grouped.setdefault(sample.raw_confidence, [0, 0])
        bucket[0] += 1
        bucket[1] += 1 if sample.success else 0

    raw_values = sorted(grouped)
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


def _interpolate(breakpoints: Sequence[tuple[float, float]], x: float) -> float:
    """Piecewise-linear interpolation with boundary clamping."""

    first_x, first_p = breakpoints[0]
    if x <= first_x:
        return first_p
    last_x, last_p = breakpoints[-1]
    if x >= last_x:
        return last_p

    lo = 0
    hi = len(breakpoints) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if breakpoints[mid][0] <= x:
            lo = mid
        else:
            hi = mid
    x0, p0 = breakpoints[lo]
    x1, p1 = breakpoints[hi]
    if x1 == x0:
        return p1
    fraction = (x - x0) / (x1 - x0)
    value = p0 + (p1 - p0) * fraction
    return min(1.0, max(0.0, value))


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

    def __init__(self, *, raw_semantics: RawSemantics = "joint") -> None:
        self.raw_semantics: RawSemantics = _validate_raw_semantics(raw_semantics)
        self.tables: dict[int, list[tuple[float, float]]] = {}
        self.counts: dict[int, int] = {}

    def _joint_input(self, raw_confidence: float, n_actions: int) -> float:
        """Convert raw confidence to the joint-success 0..100 calibration domain.

        Under protocol v2's default ``joint`` semantics the raw scalar already
        estimates complete-response success; under ``per_step`` semantics it is
        raised to ``n_actions`` exactly once.
        """
        if self.raw_semantics == "joint":
            return raw_confidence
        return 100.0 * joint_success_from_per_step(raw_confidence / 100.0, n_actions)

    @staticmethod
    def _resolve_joint_target(
        n_actions: int,
        target_per_step: float | None,
        target_by_length: Mapping[int, float] | None,
    ) -> tuple[float, float]:
        """Return ``(target_joint, effective_target_per_step)`` for a length."""
        count = _validate_n_actions(n_actions)
        by_length = _validate_target_by_length(target_by_length)
        if count in by_length:
            target_joint = by_length[count]
            return target_joint, per_step_from_joint(min(1.0, target_joint), count)
        tps = _validate_target_per_step(DEFAULT_TARGET_PER_STEP if target_per_step is None else target_per_step)
        target_joint = tps ** count
        return target_joint, tps

    def fit(
        self,
        samples: Iterable[CalibrationSample | tuple[float, int, bool]],
    ) -> LengthCalibrator:
        """Fit per-length reliability tables, replacing any previous fit."""

        materialized = _materialize_samples(samples)
        if not materialized:
            raise ValueError("at least one calibration sample is required")

        grouped: dict[int, list[CalibrationSample]] = {}
        for sample in materialized:
            n = sample.n_actions
            x = self._joint_input(sample.raw_confidence, n)
            grouped.setdefault(n, []).append(CalibrationSample(x, n, sample.success))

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

        Returns ``P(complete response succeeds)`` in ``[0, 1]``.  The raw
        confidence is interpreted according to ``raw_semantics`` (default
        ``joint``: no additional exponentiation).  A length-specific table wins;
        otherwise the length-1 table (if present) is applied on the same joint
        probability scale; otherwise the raw joint probability is returned.
        """

        raw = _validate_confidence(raw_confidence)
        count = _validate_n_actions(n_actions)
        x = self._joint_input(raw, count)

        points = self.tables.get(count)
        if points:
            return _interpolate(points, x)
        single_points = self.tables.get(1)
        if count != 1 and single_points:
            return _interpolate(single_points, x)
        return min(1.0, max(0.0, x / 100.0))

    def calibrate_per_step(self, raw_confidence: float, n_actions: int = 1) -> float:
        """Return the geometric-mean per-step success probability."""

        raw = _validate_confidence(raw_confidence)
        count = _validate_n_actions(n_actions)
        return per_step_from_joint(self.calibrate(raw, count), count)

    def threshold_for_length(
        self,
        n_actions: int,
        target_per_step: float | None = None,
        *,
        target_by_length: Mapping[int, float] | None = None,
        target_success: float | None = None,
    ) -> float:
        """Return the raw confidence needed to meet the routing target.

        The default target is ``target_per_step ** n_actions`` joint success, so
        the threshold corresponds to the same per-step quality for every length.
        ``target_by_length`` may explicitly override the target **joint**
        success for individual lengths.  Returns ``0.0`` when any confidence
        passes and ``100.0`` when the target is unreachable at raw 100.
        """

        target_per_step = _target_arg(target_per_step, target_success)
        count = _validate_n_actions(n_actions)
        target_joint, _ = self._resolve_joint_target(count, target_per_step, target_by_length)
        if target_joint <= 0.0:
            return 0.0
        if target_joint > 1.0:
            return 100.0
        if self.calibrate(0.0, count) >= target_joint:
            return 0.0
        if self.calibrate(100.0, count) < target_joint:
            return 100.0

        lo, hi = 0.0, 100.0
        for _ in range(80):
            mid = (lo + hi) / 2.0
            if self.calibrate(mid, count) >= target_joint:
                hi = mid
            else:
                lo = mid
        return hi

    def should_escalate(
        self,
        raw_confidence: float,
        n_actions: int = 1,
        target_per_step: float | None = None,
        *,
        target_by_length: Mapping[int, float] | None = None,
        target_success: float | None = None,
    ) -> bool:
        """Return True when equivalent per-step quality misses the target.

        Compares calibrated joint success against ``target_per_step ** n`` (or
        an explicit per-length joint target); this keeps 1-action and 3-action
        outputs with equal per-step quality on the same L1/L2 side.
        """

        target_per_step = _target_arg(target_per_step, target_success)
        raw = _validate_confidence(raw_confidence)
        count = _validate_n_actions(n_actions)
        target_joint, _ = self._resolve_joint_target(count, target_per_step, target_by_length)
        return self.calibrate(raw, count) < target_joint

    def route_tier(
        self,
        raw_confidence: float,
        n_actions: int = 1,
        target_per_step: float | None = None,
        *,
        target_by_length: Mapping[int, float] | None = None,
        target_success: float | None = None,
    ) -> Route:
        """Return ``"L1"`` when the response meets target, else ``"L2"``."""

        return "L2" if self.should_escalate(
            raw_confidence, n_actions, target_per_step,
            target_by_length=target_by_length, target_success=target_success,
        ) else "L1"

    def length_thresholds(
        self,
        target_per_step: float | None = None,
        lengths: Iterable[int] = range(1, MAX_ACTIONS + 1),
        *,
        target_by_length: Mapping[int, float] | None = None,
        target_success: float | None = None,
    ) -> dict[int, float]:
        """Return ``{n_actions: raw_threshold}`` for each requested length."""

        target_per_step = _target_arg(target_per_step, target_success)
        _validate_target_per_step(DEFAULT_TARGET_PER_STEP if target_per_step is None else target_per_step)
        by_length = _validate_target_by_length(target_by_length)
        try:
            iterator = iter(lengths)
        except TypeError as exc:
            raise ValueError("lengths must be an iterable of n_actions values") from exc
        thresholds: dict[int, float] = {}
        for length in iterator:
            count = _validate_n_actions(length)
            thresholds[count] = self.threshold_for_length(
                count, target_per_step, target_by_length=by_length
            )
        return thresholds

    def evaluate(
        self,
        samples: Iterable[CalibrationSample | tuple[float, int, bool]],
    ) -> dict[int, dict[str, Any]]:
        """Evaluate raw and calibrated confidence per output length."""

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
            raw_probabilities = [
                self._joint_input(sample.raw_confidence, n_actions) / 100.0 for sample in group
            ]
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
            "raw_semantics": self.raw_semantics,
            "max_actions": MAX_ACTIONS,
            "counts": {str(n): int(self.counts[n]) for n in lengths},
            "breakpoints": {
                str(n): [[float(x), float(p)] for x, p in self.tables[n]]
                for n in lengths
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LengthCalibrator:
        """Restore a calibrator from :meth:`to_dict` output (v1/v2)."""

        if not isinstance(data, Mapping):
            raise ValueError("calibrator data must be a JSON object")
        version = data.get("version")
        if isinstance(version, bool) or not isinstance(version, int) or version not in (1, 2):
            raise ValueError(
                f"unsupported calibration version {version!r}; expected 1 or {SERIALIZATION_VERSION}"
            )
        semantics = data.get("raw_semantics", "joint")
        semantics = _validate_raw_semantics(semantics)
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

        calibrator = cls(raw_semantics=semantics)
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
        return (
            self.tables == other.tables
            and self.counts == other.counts
            and self.raw_semantics == other.raw_semantics
        )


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
    calibrated_joint_success: float
    calibrated_per_step_success: float
    target_per_step: float
    target_joint_success: float
    threshold: float
    route: Route
    raw_semantics: str = "joint"
    reason: str = ""

    @property
    def calibrated_success(self) -> float:
        """Backwards-compatible alias for the calibrated joint success."""
        return self.calibrated_joint_success

    @property
    def target(self) -> float:
        """Backwards-compatible alias for the effective joint target."""
        return self.target_joint_success

    @property
    def upgrade_to_l2(self) -> bool:
        return self.route == "L2"


def decide_route(
    calibrator: LengthCalibrator | None,
    raw_confidence: float,
    n_actions: int,
    target_per_step: float | None = None,
    *,
    target_by_length: Mapping[int, float] | None = None,
    target_success: float | None = None,
) -> ConfidenceDecision:
    """Decide whether a response stays on L1 or escalates to L2.

    ``raw_confidence`` is one response-level scalar.  With ``calibrator=None``
    the protocol v2 default applies: it is a joint success estimate in 0..100
    (no extra exponentiation).  Routing compares equivalent per-step success
    with ``target_per_step`` (default 0.90) unless ``target_by_length`` supplies
    an explicit joint target for this length.
    """

    target_per_step = _target_arg(target_per_step, target_success)
    raw = _validate_confidence(raw_confidence)
    count = _validate_n_actions(n_actions)
    if calibrator is not None and not isinstance(calibrator, LengthCalibrator):
        raise ValueError("calibrator must be a LengthCalibrator or None")
    active = calibrator if calibrator is not None else LengthCalibrator(raw_semantics="joint")
    source = "length calibration" if calibrator is not None else "raw joint fallback (protocol v2)"
    target_joint, effective_target = active._resolve_joint_target(count, target_per_step, target_by_length)
    calibrated_joint = active.calibrate(raw, count)
    calibrated_per_step = per_step_from_joint(calibrated_joint, count)
    threshold = active.threshold_for_length(count, target_per_step, target_by_length=target_by_length)
    route: Route = "L2" if calibrated_joint < target_joint else "L1"
    comparator = "<" if route == "L2" else ">="
    reason = (
        f"{source} (raw_semantics={active.raw_semantics}): "
        f"calibrated joint {calibrated_joint:.6f} (per-step {calibrated_per_step:.6f}) "
        f"{comparator} target joint {target_joint:.6f} (per-step target {effective_target:.6f})"
    )
    return ConfidenceDecision(
        raw=raw,
        n_actions=count,
        calibrated_joint_success=calibrated_joint,
        calibrated_per_step_success=calibrated_per_step,
        target_per_step=effective_target,
        target_joint_success=target_joint,
        threshold=threshold,
        route=route,
        raw_semantics=active.raw_semantics,
        reason=reason,
    )

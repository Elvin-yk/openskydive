import copy
import json

import pytest

from openskydive.confidence import (
    DEFAULT_MAX_ACTIONS,
    DEFAULT_TARGET_SUCCESS,
    ECE_BINS,
    MAX_ACTIONS,
    SERIALIZATION_VERSION,
    CalibrationSample,
    ConfidenceDecision,
    LengthCalibrator,
    decide_route,
    joint_success_from_per_step,
)


def _samples_at(raw_confidence, actual_success, n_actions, count=10):
    successes = min(count, max(0, round(actual_success * count)))
    return [
        CalibrationSample(raw_confidence, n_actions, index < successes)
        for index in range(count)
    ]


def _length_one_samples():
    samples = []
    for raw, actual, count in (
        (50, 0.2, 10),
        (70, 0.5, 10),
        (80, 0.6, 10),
        (90, 0.7, 10),
        (95, 0.85, 20),
        (100, 0.95, 20),
    ):
        samples.extend(_samples_at(raw, actual, 1, count))
    return samples


def _length_three_samples():
    samples = []
    for raw, actual, count in (
        (50, 0.05, 20),
        (70, 0.2, 10),
        (80, 0.3, 10),
        (90, 0.4, 10),
        (100, 0.95, 20),
    ):
        samples.extend(_samples_at(raw, actual, 3, count))
    return samples


def _synthetic_calibrator():
    return LengthCalibrator().fit(_length_one_samples() + _length_three_samples())


def test_constants_and_joint_success_helper():
    assert MAX_ACTIONS == 8
    assert DEFAULT_MAX_ACTIONS == 3
    assert DEFAULT_TARGET_SUCCESS == 0.9
    assert joint_success_from_per_step(0.95, 3) == pytest.approx(0.857375)
    assert joint_success_from_per_step(0.95, 1) == pytest.approx(0.95)
    assert joint_success_from_per_step(-0.5, 2) == 0.0
    assert joint_success_from_per_step(1.5, 2) == 1.0
    for bad_n in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            joint_success_from_per_step(0.9, bad_n)
    for bad_probability in (float("nan"), float("inf"), "0.9", None):
        with pytest.raises(ValueError):
            joint_success_from_per_step(bad_probability, 1)


def test_fallback_thresholds_and_escalation():
    calibrator = LengthCalibrator()
    n1 = calibrator.threshold_for_length(1)
    n2 = calibrator.threshold_for_length(2)
    n3 = calibrator.threshold_for_length(3)

    assert n1 == pytest.approx(90.0, abs=0.1)
    assert n2 == pytest.approx(94.87, abs=0.1)
    assert n3 == pytest.approx(96.55, abs=0.1)
    assert n1 < n2 < n3

    assert calibrator.should_escalate(92, 3, 0.9) is True
    assert calibrator.should_escalate(92, 1, 0.9) is False
    assert calibrator.route_tier(92, 3, 0.9) == "L2"
    assert calibrator.route_tier(92, 1, 0.9) == "L1"

    for n_actions in (1, 2, 3, 5, 8):
        threshold = calibrator.threshold_for_length(n_actions, 0.9)
        expected = 100.0 * 0.9 ** (1.0 / n_actions)
        assert threshold == pytest.approx(expected, abs=1e-9)
        assert calibrator.should_escalate(threshold, n_actions, 0.9) is False

    assert calibrator.threshold_for_length(3, 0.0) == 0.0
    assert calibrator.threshold_for_length(3, -0.5) == 0.0
    assert calibrator.threshold_for_length(3, 1.0) == pytest.approx(100.0)
    assert calibrator.threshold_for_length(3, 1.5) == 100.0
    assert calibrator.should_escalate(100, 3, 1.5) is True

    assert calibrator.calibrate(95, 3) == pytest.approx(0.857375)
    assert calibrator.calibrate(95, 3) == pytest.approx(0.95**3)
    assert calibrator.calibrate_per_step(95, 3) == pytest.approx(0.95)


def test_fit_synthetic_per_length_calibration_and_monotonicity():
    calibrator = _synthetic_calibrator()

    assert calibrator.counts == {1: 80, 3: 70}
    assert set(calibrator.tables) == {1, 3}

    # Overconfident raw 90 maps to the fitted reliability for each length.
    assert calibrator.calibrate(90, 1) == pytest.approx(0.7)
    assert calibrator.calibrate(90, 3) == pytest.approx(0.4)

    # Only observed points are stored; boundaries clamp to observed values.
    assert calibrator.tables[1][0] == pytest.approx((50.0, 0.2))
    assert calibrator.tables[1][-1] == pytest.approx((100.0, 0.95))
    assert calibrator.calibrate(0, 1) == pytest.approx(0.2)
    assert calibrator.calibrate(35, 1) == pytest.approx(0.2)
    assert calibrator.calibrate(100, 1) == pytest.approx(0.95)
    assert calibrator.calibrate(0, 3) == pytest.approx(0.05)
    assert calibrator.calibrate(100, 3) == pytest.approx(0.95)

    # Piecewise-linear interpolation between breakpoints.
    assert calibrator.calibrate(85, 1) == pytest.approx(0.65)
    assert calibrator.calibrate(95, 3) == pytest.approx(0.675)

    for n_actions in (1, 2, 3, 5, 8):
        values = [calibrator.calibrate(raw, n_actions) for raw in range(101)]
        assert all(0.0 <= value <= 1.0 for value in values)
        assert all(later >= earlier - 1e-12 for earlier, later in zip(values, values[1:]))

    threshold1 = calibrator.threshold_for_length(1, 0.9)
    threshold3 = calibrator.threshold_for_length(3, 0.9)
    assert threshold1 == pytest.approx(97.5, rel=1e-9)
    assert threshold3 == pytest.approx(90.0 + (0.9 - 0.4) / (0.95 - 0.4) * 10.0, rel=1e-9)
    assert threshold1 < threshold3 < 100.0
    assert calibrator.calibrate(threshold1, 1) >= 0.9
    assert calibrator.calibrate(threshold3, 3) >= 0.9
    assert calibrator.should_escalate(threshold1 - 0.1, 1, 0.9) is True
    assert calibrator.should_escalate(threshold1 + 0.1, 1, 0.9) is False
    assert calibrator.should_escalate(threshold3 - 0.1, 3, 0.9) is True
    assert calibrator.should_escalate(threshold3 + 0.1, 3, 0.9) is False

    thresholds = [
        calibrator.threshold_for_length(1, target)
        for target in (0.5, 0.7, 0.8, 0.9, 0.95)
    ]
    assert thresholds == sorted(thresholds)


def test_fallback_hierarchy_uses_length_one_table():
    length_one = _length_one_samples()
    calibrator = LengthCalibrator().fit(length_one)
    assert set(calibrator.tables) == {1}

    # Missing lengths use table1 ** n (independence approximation).
    assert calibrator.calibrate(90, 2) == pytest.approx(0.7**2)
    assert calibrator.calibrate(90, 3) == pytest.approx(0.7**3)
    assert calibrator.calibrate(90, 5) == pytest.approx(0.7**5)
    assert calibrator.calibrate_per_step(90, 3) == pytest.approx(0.7)

    threshold1 = calibrator.threshold_for_length(1, 0.9)
    threshold2 = calibrator.threshold_for_length(2, 0.9)
    assert threshold1 == pytest.approx(97.5, rel=1e-9)
    assert 99.0 < threshold2 <= 100.0
    assert calibrator.calibrate(threshold2, 2) >= 0.9
    assert calibrator.should_escalate(threshold2, 2, 0.9) is False

    # table1 tops out at 0.95, so a 3-action chunk can never reach 0.9.
    assert calibrator.threshold_for_length(3, 0.9) == 100.0
    assert calibrator.should_escalate(100, 3, 0.9) is True

    feasible3 = calibrator.threshold_for_length(3, 0.3)
    assert feasible3 < threshold1
    assert calibrator.calibrate(feasible3, 3) >= 0.3
    assert calibrator.should_escalate(feasible3, 3, 0.3) is False

    calibrator_with_length3 = _synthetic_calibrator()
    joint3 = calibrator_with_length3.calibrate(90, 3)
    per_step3 = calibrator_with_length3.calibrate_per_step(90, 3)
    assert joint3 == pytest.approx(0.4)
    assert per_step3 == pytest.approx(0.4 ** (1.0 / 3.0))
    assert per_step3**3 == pytest.approx(0.4)
    assert calibrator_with_length3.calibrate_per_step(90, 2) == pytest.approx(0.7)

    per_step_values = [
        calibrator_with_length3.calibrate_per_step(raw, 3) for raw in range(101)
    ]
    assert all(0.0 <= value <= 1.0 for value in per_step_values)
    assert all(
        later >= earlier - 1e-12
        for earlier, later in zip(per_step_values, per_step_values[1:])
    )


def test_pava_enforces_monotonicity_and_averages_duplicates():
    nonmonotone = (
        _samples_at(70, 0.9, 1, count=10)
        + _samples_at(80, 0.1, 1, count=10)
        + _samples_at(90, 0.6, 1, count=10)
    )
    calibrator = LengthCalibrator().fit(nonmonotone)
    points = calibrator.tables[1]
    assert [x for x, _ in points] == [70.0, 80.0, 90.0]
    assert [p for _, p in points] == pytest.approx([0.5, 0.5, 0.6])
    assert calibrator.calibrate(60, 1) == pytest.approx(0.5)
    assert calibrator.calibrate(85, 1) == pytest.approx(0.55)
    assert calibrator.calibrate(100, 1) == pytest.approx(0.6)

    duplicates = LengthCalibrator().fit(
        [(90, 1, True), (90, 1, False), (90, 1, True), (90, 1, True)]
    )
    assert duplicates.tables[1] == [(90.0, 0.75)]
    assert duplicates.counts == {1: 4}
    assert duplicates.calibrate(0, 1) == pytest.approx(0.75)
    assert duplicates.calibrate(90, 1) == pytest.approx(0.75)
    assert duplicates.calibrate(100, 1) == pytest.approx(0.75)


def test_length_thresholds():
    fallback = LengthCalibrator()
    thresholds = fallback.length_thresholds()
    assert list(thresholds) == list(range(1, MAX_ACTIONS + 1))
    for n_actions, threshold in thresholds.items():
        assert threshold == pytest.approx(100.0 * 0.9 ** (1.0 / n_actions), abs=1e-9)
    assert all(
        thresholds[n] < thresholds[n + 1]
        for n in range(1, MAX_ACTIONS)
    )

    selected = fallback.length_thresholds(target_success=0.8, lengths=[1, 3])
    assert set(selected) == {1, 3}
    assert selected[1] == pytest.approx(80.0)
    assert selected[3] == pytest.approx(100.0 * 0.8 ** (1.0 / 3.0))

    calibrated = _synthetic_calibrator().length_thresholds(target_success=0.9)
    assert set(calibrated) == set(range(1, MAX_ACTIONS + 1))
    assert calibrated[1] == pytest.approx(97.5, rel=1e-9)
    assert calibrated[3] == pytest.approx(90.0 + (0.9 - 0.4) / (0.95 - 0.4) * 10.0, rel=1e-9)
    assert calibrated[2] > calibrated[1]
    assert calibrated[4] == 100.0


def test_decide_route_fallback_and_calibrated():
    decision = decide_route(None, 92, 3, 0.9)
    assert isinstance(decision, ConfidenceDecision)
    assert decision.raw == 92.0
    assert decision.n_actions == 3
    assert decision.calibrated_success == pytest.approx(0.92**3)
    assert decision.target == 0.9
    assert decision.threshold == pytest.approx(100.0 * 0.9 ** (1.0 / 3.0), abs=1e-6)
    assert decision.route == "L2"
    assert "target" in decision.reason

    single = decide_route(None, 92, 1, 0.9)
    assert single.calibrated_success == pytest.approx(0.92)
    assert single.threshold == pytest.approx(90.0)
    assert single.route == "L1"
    assert decide_route(None, single.threshold, 1, 0.9).route == "L1"

    calibrator = _synthetic_calibrator()
    calibrated_one = decide_route(calibrator, 90, 1, 0.9)
    assert calibrated_one.calibrated_success == pytest.approx(0.7)
    assert calibrated_one.threshold == pytest.approx(97.5, rel=1e-9)
    assert calibrated_one.route == "L2"

    calibrated_three = decide_route(calibrator, 90, 3, 0.9)
    assert calibrated_three.calibrated_success == pytest.approx(0.4)
    assert calibrated_three.threshold == pytest.approx(
        90.0 + (0.9 - 0.4) / (0.95 - 0.4) * 10.0, rel=1e-9
    )
    assert calibrated_three.route == "L2"

    calibrated_high = decide_route(calibrator, 100, 1, 0.9)
    assert calibrated_high.calibrated_success == pytest.approx(0.95)
    assert calibrated_high.route == "L1"

    fallback_length = decide_route(calibrator, 90, 2, 0.9)
    assert fallback_length.calibrated_success == pytest.approx(0.49)
    assert fallback_length.route == "L2"

    length_one_only = LengthCalibrator().fit(_length_one_samples())
    impossible = decide_route(length_one_only, 100, 3, 0.9)
    assert impossible.threshold == 100.0
    assert impossible.calibrated_success == pytest.approx(0.95**3)
    assert impossible.route == "L2"

    with pytest.raises(ValueError):
        decide_route(None, 101, 1)
    with pytest.raises(ValueError):
        decide_route(None, 90, 9)
    with pytest.raises(ValueError):
        decide_route("not-a-calibrator", 90, 1)


def test_to_dict_roundtrip_and_save_load(tmp_path):
    calibrator = _synthetic_calibrator()
    data = calibrator.to_dict()

    assert data["version"] == SERIALIZATION_VERSION
    assert data["max_actions"] == MAX_ACTIONS
    assert data["counts"] == {"1": 80, "3": 70}
    assert set(data["breakpoints"]) == {"1", "3"}
    assert len(data["breakpoints"]["1"]) == 6
    assert len(data["breakpoints"]["3"]) == 5
    assert json.loads(json.dumps(data, allow_nan=False)) == data

    restored = LengthCalibrator.from_dict(json.loads(json.dumps(data)))
    assert restored == calibrator
    assert restored.tables == calibrator.tables
    assert restored.counts == calibrator.counts

    grid = (0, 25, 50, 70, 80, 85, 90, 95, 99.5, 100)
    for raw in grid:
        for n_actions in range(1, MAX_ACTIONS + 1):
            assert restored.calibrate(raw, n_actions) == calibrator.calibrate(raw, n_actions)
            assert restored.calibrate_per_step(raw, n_actions) == calibrator.calibrate_per_step(
                raw, n_actions
            )
    for n_actions in range(1, MAX_ACTIONS + 1):
        assert restored.threshold_for_length(n_actions) == calibrator.threshold_for_length(n_actions)

    path = tmp_path / "confidence_calibrator.json"
    calibrator.save(path)
    loaded = LengthCalibrator.load(path)
    assert loaded == calibrator
    for raw in grid:
        for n_actions in range(1, MAX_ACTIONS + 1):
            assert loaded.calibrate(raw, n_actions) == calibrator.calibrate(raw, n_actions)
    for n_actions in range(1, MAX_ACTIONS + 1):
        assert loaded.threshold_for_length(n_actions) == calibrator.threshold_for_length(n_actions)

    empty = LengthCalibrator()
    empty_data = empty.to_dict()
    assert empty_data["counts"] == {}
    assert empty_data["breakpoints"] == {}
    empty_roundtrip = LengthCalibrator.from_dict(json.loads(json.dumps(empty_data)))
    assert empty_roundtrip == empty
    for raw in (0, 50, 92, 100):
        for n_actions in (1, 3, 8):
            assert empty_roundtrip.calibrate(raw, n_actions) == empty.calibrate(raw, n_actions)


def test_from_dict_validation():
    base = _synthetic_calibrator().to_dict()

    with pytest.raises(ValueError):
        LengthCalibrator.from_dict([])

    cases = []

    bad_version = copy.deepcopy(base)
    bad_version["version"] = SERIALIZATION_VERSION + 1
    cases.append(bad_version)

    bool_version = copy.deepcopy(base)
    bool_version["version"] = True
    cases.append(bool_version)

    bad_max_actions = copy.deepcopy(base)
    bad_max_actions["max_actions"] = MAX_ACTIONS + 1
    cases.append(bad_max_actions)

    missing_counts = copy.deepcopy(base)
    missing_counts.pop("counts")
    cases.append(missing_counts)

    mismatched_lengths = copy.deepcopy(base)
    mismatched_lengths["counts"].pop("3")
    cases.append(mismatched_lengths)

    bad_key = copy.deepcopy(base)
    bad_key["breakpoints"]["9"] = bad_key["breakpoints"].pop("3")
    bad_key["counts"]["9"] = bad_key["counts"].pop("3")
    cases.append(bad_key)

    zero_count = copy.deepcopy(base)
    zero_count["counts"]["1"] = 0
    cases.append(zero_count)

    bool_count = copy.deepcopy(base)
    bool_count["counts"]["1"] = True
    cases.append(bool_count)

    small_count = copy.deepcopy(base)
    small_count["counts"]["1"] = 1
    cases.append(small_count)

    empty_breakpoints = copy.deepcopy(base)
    empty_breakpoints["breakpoints"]["1"] = []
    cases.append(empty_breakpoints)

    duplicate_x = copy.deepcopy(base)
    duplicate_x["breakpoints"]["1"] = [[50.0, 0.2], [50.0, 0.3]]
    cases.append(duplicate_x)

    bad_probability = copy.deepcopy(base)
    bad_probability["breakpoints"]["1"] = [[50.0, 0.2], [60.0, 1.2]]
    cases.append(bad_probability)

    nonmonotone_probability = copy.deepcopy(base)
    nonmonotone_probability["breakpoints"]["1"] = [[50.0, 0.5], [60.0, 0.4]]
    cases.append(nonmonotone_probability)

    bad_x = copy.deepcopy(base)
    bad_x["breakpoints"]["1"] = [[101.0, 0.5]]
    cases.append(bad_x)

    malformed_point = copy.deepcopy(base)
    malformed_point["breakpoints"]["1"] = [[50.0]]
    cases.append(malformed_point)

    for data in cases:
        with pytest.raises(ValueError):
            LengthCalibrator.from_dict(data)


def test_evaluate_metrics_and_validation():
    samples = [(60, 1, True), (60, 1, False), (80, 1, True), (80, 1, True)]
    calibrator = LengthCalibrator().fit(samples)
    report = calibrator.evaluate(samples)
    assert set(report) == {1}
    metrics = report[1]
    assert metrics["n"] == 4
    assert metrics["mean_brier"] == pytest.approx(0.15)
    assert metrics["calibrated_brier"] == pytest.approx(0.125)
    assert metrics["mean_raw"] == pytest.approx(70.0)
    assert metrics["mean_success"] == pytest.approx(0.75)
    assert metrics["ece"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["raw_ece"] == pytest.approx(0.15, abs=1e-12)
    assert 0.0 <= metrics["ece"] <= 1.0
    assert ECE_BINS == 10

    full = _synthetic_calibrator()
    full_samples = _length_one_samples() + _length_three_samples()
    full_report = full.evaluate(full_samples)
    assert set(full_report) == {1, 3}
    assert full_report[1]["n"] == 80
    assert full_report[3]["n"] == 70
    assert full_report[1]["mean_raw"] == pytest.approx(85.0)
    assert full_report[1]["mean_success"] == pytest.approx(0.7)
    assert full_report[3]["mean_raw"] == pytest.approx(5400.0 / 70.0)
    assert full_report[3]["mean_success"] == pytest.approx(29.0 / 70.0)
    for metrics in full_report.values():
        for key in (
            "mean_brier",
            "calibrated_brier",
            "mean_success",
            "ece",
            "raw_ece",
        ):
            assert 0.0 <= metrics[key] <= 1.0
        assert 0.0 <= metrics["mean_raw"] <= 100.0
        assert metrics["calibrated_brier"] <= metrics["mean_brier"]

    with pytest.raises(ValueError):
        calibrator.evaluate([])
    with pytest.raises(ValueError):
        calibrator.evaluate(None)
    with pytest.raises(ValueError):
        calibrator.evaluate([(101, 1, True)])


def test_invalid_inputs_raise_value_error():
    calibrator = LengthCalibrator()
    for bad_confidence in (-0.1, 100.1, float("nan"), float("inf"), "90", None, True):
        with pytest.raises(ValueError):
            calibrator.calibrate(bad_confidence, 1)
        with pytest.raises(ValueError):
            calibrator.calibrate_per_step(bad_confidence, 1)
    for bad_length in (0, 9, -1, 1.5, True, "1", None):
        with pytest.raises(ValueError):
            calibrator.calibrate(90, bad_length)
        with pytest.raises(ValueError):
            calibrator.calibrate_per_step(90, bad_length)
        with pytest.raises(ValueError):
            calibrator.threshold_for_length(bad_length)
        with pytest.raises(ValueError):
            calibrator.should_escalate(90, bad_length)
        with pytest.raises(ValueError):
            calibrator.route_tier(90, bad_length)
    with pytest.raises(ValueError):
        calibrator.threshold_for_length(3, float("nan"))
    with pytest.raises(ValueError):
        calibrator.threshold_for_length(3, "0.9")
    with pytest.raises(ValueError):
        calibrator.should_escalate(90, 1, float("inf"))
    with pytest.raises(ValueError):
        calibrator.length_thresholds(lengths=[0])
    with pytest.raises(ValueError):
        calibrator.length_thresholds(lengths=None)
    with pytest.raises(ValueError):
        calibrator.length_thresholds(target_success=float("inf"), lengths=[1])

    for bad_args in (
        (101, 1, True),
        (-1, 1, True),
        (float("nan"), 1, True),
        (90, 0, True),
        (90, 9, True),
        (90, 1, 1),
        (90, 1, "yes"),
    ):
        with pytest.raises(ValueError):
            CalibrationSample(*bad_args)

    for bad_samples in (
        [],
        [(90, 1)],
        [(90, 1, True, "extra")],
        [(90, 1, 1)],
        [(101, 1, True)],
        [(90, 9, True)],
        [{"raw": 90}],
        None,
    ):
        with pytest.raises(ValueError):
            LengthCalibrator().fit(bad_samples)

import copy
import json

import pytest

from openskydive.confidence import (
    DEFAULT_MAX_ACTIONS,
    DEFAULT_TARGET_PER_STEP,
    DEFAULT_TARGET_SUCCESS,
    ECE_BINS,
    MAX_ACTIONS,
    SERIALIZATION_VERSION,
    CalibrationSample,
    ConfidenceDecision,
    LengthCalibrator,
    decide_route,
    joint_success_from_per_step,
    per_step_from_joint,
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
    assert DEFAULT_TARGET_PER_STEP == DEFAULT_TARGET_SUCCESS == 0.9
    assert joint_success_from_per_step(0.95, 3) == pytest.approx(0.857375)
    assert per_step_from_joint(0.857375, 3) == pytest.approx(0.95)
    assert joint_success_from_per_step(0.95, 1) == pytest.approx(0.95)
    assert joint_success_from_per_step(-0.5, 2) == 0.0
    assert joint_success_from_per_step(1.5, 2) == 1.0
    for bad_n in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            joint_success_from_per_step(0.9, bad_n)
    for bad_probability in (float("nan"), float("inf"), "0.9", None):
        with pytest.raises(ValueError):
            joint_success_from_per_step(bad_probability, 1)


def test_joint_semantics_no_double_exponent_and_equal_per_step_routing():
    # Protocol v2: raw confidence is already a joint response-success estimate.
    cal = LengthCalibrator()
    assert cal.raw_semantics == "joint"
    assert cal.calibrate(95, 1) == pytest.approx(0.95)
    assert cal.calibrate(85.7375, 3) == pytest.approx(0.857375)
    assert cal.calibrate_per_step(85.7375, 3) == pytest.approx(0.95)
    # No double exponent: raw 90 for 3 actions stays 0.90 joint, not 0.729.
    assert cal.calibrate(90, 3) == pytest.approx(0.90)

    # Thresholds for equal per-step quality target 0.90: 90 / 81 / 72.9.
    assert cal.threshold_for_length(1) == pytest.approx(90.0, abs=1e-6)
    assert cal.threshold_for_length(2) == pytest.approx(81.0, abs=1e-6)
    assert cal.threshold_for_length(3) == pytest.approx(72.9, abs=1e-6)
    assert cal.threshold_for_length(1) > cal.threshold_for_length(3)

    # 95% per-step: joint 95% (1 action) vs 85.7375% (3 actions) route identically.
    assert cal.should_escalate(95.0, 1, 0.90) is False
    assert cal.should_escalate(85.7375, 3, 0.90) is False
    assert cal.route_tier(95.0, 1, 0.90) == "L1"
    assert cal.route_tier(85.7375, 3, 0.90) == "L1"
    # At target_per_step=0.95, equal-quality 95% also routes identically.
    assert cal.should_escalate(95.0, 1, 0.95) is False
    assert cal.should_escalate(85.7375, 3, 0.95) is False

    # Below the per-step target: 85% per-step escalates for both lengths.
    assert cal.should_escalate(85.0, 1, 0.90) is True
    assert cal.should_escalate(100.0 * 0.85**3, 3, 0.90) is True

    assert cal.should_escalate(92, 3, 0.9) is False  # joint 92% => per-step 97.3%
    assert cal.should_escalate(92, 1, 0.9) is False
    assert cal.route_tier(70, 3, 0.9) == "L2"
    assert cal.route_tier(90, 3, 0.9) == "L1"

    for n_actions in (1, 2, 3, 5, 8):
        threshold = cal.threshold_for_length(n_actions, 0.9)
        expected = 100.0 * 0.9 ** n_actions
        assert threshold == pytest.approx(expected, abs=1e-6)
        assert cal.should_escalate(threshold, n_actions, 0.9) is False
        assert cal.should_escalate(threshold - 0.01, n_actions, 0.9) is True

    assert cal.threshold_for_length(3, 0.0) == 0.0
    assert cal.threshold_for_length(3, -0.5) == 0.0
    assert cal.threshold_for_length(3, 1.0) == pytest.approx(100.0)
    assert cal.threshold_for_length(3, 1.5) == 100.0
    assert cal.should_escalate(100, 3, 1.5) is True


def test_target_by_length_explicit_joint_target():
    cal = LengthCalibrator()
    # Explicit joint target 0.5 for length 3 => raw threshold 50 under joint semantics.
    assert cal.threshold_for_length(3, target_by_length={3: 0.80}) == pytest.approx(80.0, abs=1e-6)
    assert cal.should_escalate(80, 3, target_by_length={3: 0.80}) is False
    assert cal.should_escalate(79, 3, target_by_length={3: 0.80}) is True
    # Length 2 falls back to target_per_step ** 2 when absent from map.
    assert cal.threshold_for_length(2, 0.90, target_by_length={3: 0.80}) == pytest.approx(81.0, abs=1e-6)

    decision = decide_route(None, 80, 3, target_by_length={3: 0.8})
    assert decision.route == "L1"
    assert decision.target_joint_success == pytest.approx(0.8)
    assert decision.target_per_step == pytest.approx(0.8 ** (1 / 3))
    assert decision.threshold == pytest.approx(80.0, abs=1e-6)

    with pytest.raises(ValueError):
        cal.threshold_for_length(3, target_by_length={0: 0.8})
    with pytest.raises(ValueError):
        cal.threshold_for_length(3, target_by_length={"bad": 0.8})
    assert cal.should_escalate(80, 3, target_by_length={3: -0.1}) is False
    with pytest.raises(ValueError):
        cal.threshold_for_length(3, target_by_length=[(3, 0.8)])


def test_per_step_raw_semantics_is_explicit_and_consistent():
    cal = LengthCalibrator(raw_semantics="per_step")
    assert cal.calibrate_per_step(95, 1) == pytest.approx(0.95)
    assert cal.calibrate_per_step(95, 3) == pytest.approx(0.95)
    assert cal.calibrate(95, 3) == pytest.approx(0.857375)
    assert cal.calibrate(95, 1) == pytest.approx(0.95)
    # Raw threshold for equal per-step target is 90 for every length.
    for n in (1, 2, 3, 5):
        assert cal.threshold_for_length(n, 0.9) == pytest.approx(90.0, abs=1e-6)
    assert cal.should_escalate(95, 3, 0.9) is False
    assert cal.should_escalate(85, 3, 0.9) is True
    # A per-step calibrator's table is also fit in joint-success space.
    cal.fit(_length_one_samples() + _length_three_samples())
    assert cal.calibrate_per_step(90, 3) == pytest.approx(0.4 ** (1 / 3))
    # Roundtrip preserves semantics.
    restored = LengthCalibrator.from_dict(cal.to_dict())
    assert restored.raw_semantics == "per_step"
    assert restored == cal


def test_fit_synthetic_per_length_calibration_and_monotonicity():
    calibrator = _synthetic_calibrator()
    assert calibrator.counts == {1: 80, 3: 70}
    assert set(calibrator.tables) == {1, 3}
    assert calibrator.calibrate(90, 1) == pytest.approx(0.7)
    assert calibrator.calibrate(90, 3) == pytest.approx(0.4)
    assert calibrator.tables[1][0] == pytest.approx((50.0, 0.2))
    assert calibrator.tables[1][-1] == pytest.approx((100.0, 0.95))
    assert calibrator.calibrate(0, 1) == pytest.approx(0.2)
    assert calibrator.calibrate(35, 1) == pytest.approx(0.2)
    assert calibrator.calibrate(100, 1) == pytest.approx(0.95)
    assert calibrator.calibrate(0, 3) == pytest.approx(0.05)
    assert calibrator.calibrate(100, 3) == pytest.approx(0.95)
    assert calibrator.calibrate(85, 1) == pytest.approx(0.65)
    assert calibrator.calibrate(95, 3) == pytest.approx(0.675)

    for n_actions in (1, 2, 3, 5, 8):
        values = [calibrator.calibrate(raw, n_actions) for raw in range(101)]
        assert all(0.0 <= value <= 1.0 for value in values)
        assert all(later >= earlier - 1e-12 for earlier, later in zip(values, values[1:]))

    # Per-step target 0.9: length 1 target joint 0.9 => raw 97.5;
    # length 3 target joint 0.729 => 90 + (0.729-0.4)/(0.95-0.4)*10.
    threshold1 = calibrator.threshold_for_length(1, 0.9)
    threshold3 = calibrator.threshold_for_length(3, 0.9)
    assert threshold1 == pytest.approx(97.5, rel=1e-6)
    expected3 = 90.0 + (0.729 - 0.4) / (0.95 - 0.4) * 10.0
    assert threshold3 == pytest.approx(expected3, rel=1e-6)
    assert calibrator.should_escalate(threshold1 - 0.1, 1, 0.9) is True
    assert calibrator.should_escalate(threshold1 + 0.1, 1, 0.9) is False
    assert calibrator.should_escalate(threshold3 - 0.1, 3, 0.9) is True
    assert calibrator.should_escalate(threshold3 + 0.1, 3, 0.9) is False

    thresholds = [calibrator.threshold_for_length(1, target) for target in (0.5, 0.7, 0.8, 0.9, 0.95)]
    assert thresholds == sorted(thresholds)


def test_fallback_hierarchy_uses_length_one_table_without_extra_power():
    calibrator = LengthCalibrator().fit(_length_one_samples())
    assert set(calibrator.tables) == {1}
    # Joint semantics: length-1 table applied on joint confidence, not raised to n.
    assert calibrator.calibrate(90, 2) == pytest.approx(0.7)
    assert calibrator.calibrate(90, 3) == pytest.approx(0.7)
    assert calibrator.calibrate_per_step(90, 3) == pytest.approx(0.7 ** (1 / 3))

    threshold1 = calibrator.threshold_for_length(1, 0.9)
    threshold3 = calibrator.threshold_for_length(3, 0.9)
    assert threshold1 == pytest.approx(97.5, rel=1e-6)
    # Length-3 target joint 0.729 maps through table1 between raw 90 (.7) and 95 (.85).
    assert threshold3 == pytest.approx(90.0 + (0.729 - 0.7) / (0.85 - 0.7) * 5.0, rel=1e-6)
    assert calibrator.should_escalate(threshold3, 3, 0.9) is False
    # Unreachable joint target > table top.
    assert calibrator.threshold_for_length(3, target_by_length={3: 0.99}) == 100.0
    assert calibrator.should_escalate(100, 3, target_by_length={3: 0.99}) is True

    synthetic = _synthetic_calibrator()
    joint3 = synthetic.calibrate(90, 3)
    per_step3 = synthetic.calibrate_per_step(90, 3)
    assert joint3 == pytest.approx(0.4)
    assert per_step3 == pytest.approx(0.4 ** (1 / 3))
    assert per_step3**3 == pytest.approx(0.4)
    assert synthetic.calibrate_per_step(90, 2) == pytest.approx(0.7 ** (1 / 2))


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
    duplicates = LengthCalibrator().fit([(90, 1, True), (90, 1, False), (90, 1, True), (90, 1, True)])
    assert duplicates.tables[1] == [(90.0, 0.75)]
    assert duplicates.counts == {1: 4}
    assert duplicates.calibrate(0, 1) == pytest.approx(0.75)


def test_length_thresholds():
    fallback = LengthCalibrator()
    thresholds = fallback.length_thresholds()
    assert list(thresholds) == list(range(1, MAX_ACTIONS + 1))
    for n_actions, threshold in thresholds.items():
        assert threshold == pytest.approx(100.0 * 0.9 ** n_actions, abs=1e-6)
    assert all(thresholds[n] > thresholds[n + 1] for n in range(1, MAX_ACTIONS))

    selected = fallback.length_thresholds(0.8, [1, 3])
    assert set(selected) == {1, 3}
    assert selected[1] == pytest.approx(80.0)
    assert selected[3] == pytest.approx(51.2)

    calibrated = _synthetic_calibrator().length_thresholds(0.9)
    assert set(calibrated) == set(range(1, MAX_ACTIONS + 1))
    assert calibrated[1] == pytest.approx(97.5, rel=1e-6)
    assert calibrated[3] == pytest.approx(90.0 + (0.729 - 0.4) / (0.95 - 0.4) * 10.0, rel=1e-6)
    # Length 2 uses table1 (joint target 0.81): between raw 90 (.7) and 95 (.85).
    assert calibrated[2] == pytest.approx(90.0 + (0.81 - 0.7) / (0.85 - 0.7) * 5.0, rel=1e-6)
    # Length 4 target joint 0.9**4=.6561 also reachable via table1 top .95.
    assert calibrated[4] < 100.0


def test_decide_route_fallback_and_calibrated():
    decision = decide_route(None, 85.7375, 3, 0.9)
    assert isinstance(decision, ConfidenceDecision)
    assert decision.raw == pytest.approx(85.7375)
    assert decision.n_actions == 3
    assert decision.raw_semantics == "joint"
    # No double exponentiation for joint response confidence.
    assert decision.calibrated_joint_success == pytest.approx(0.857375)
    assert decision.calibrated_per_step_success == pytest.approx(0.95)
    assert decision.target_joint_success == pytest.approx(0.729)
    assert decision.target_per_step == pytest.approx(0.9)
    assert decision.threshold == pytest.approx(72.9, abs=1e-6)
    assert decision.route == "L1" and decision.upgrade_to_l2 is False
    assert "target" in decision.reason

    single = decide_route(None, 95, 1, 0.9)
    assert single.calibrated_joint_success == pytest.approx(0.95)
    assert single.target_joint_success == pytest.approx(0.9)
    assert single.threshold == pytest.approx(90.0, abs=1e-6)
    assert single.route == "L1"
    assert decide_route(None, single.threshold, 1, 0.9).route == "L1"
    # 80 joint for 3 actions => per-step 0.928 >= 0.90 => L1.
    assert decide_route(None, 80, 3, 0.9).route == "L1"
    assert decide_route(None, 70, 3, 0.9).route == "L2"

    calibrator = _synthetic_calibrator()
    calibrated_one = decide_route(calibrator, 90, 1, 0.9)
    assert calibrated_one.calibrated_joint_success == pytest.approx(0.7)
    assert calibrated_one.threshold == pytest.approx(97.5, rel=1e-6)
    assert calibrated_one.route == "L2"
    calibrated_three = decide_route(calibrator, 90, 3, 0.9)
    assert calibrated_three.calibrated_joint_success == pytest.approx(0.4)
    assert calibrated_three.route == "L2"
    calibrated_high = decide_route(calibrator, 100, 1, 0.9)
    assert calibrated_high.calibrated_joint_success == pytest.approx(0.95)
    assert calibrated_high.route == "L1"
    fallback_length = decide_route(calibrator, 95, 2, 0.9)
    # Joint semantics fallback to table1 helper: table1(95)=.85 -> per-step sqrt(.85)=.922 >=.9
    assert fallback_length.calibrated_joint_success == pytest.approx(0.85)
    assert fallback_length.route == "L1"

    length_one_only = LengthCalibrator().fit(_length_one_samples())
    impossible = decide_route(length_one_only, 100, 3, 0.9, target_by_length={3: 0.99})
    assert impossible.threshold == 100.0
    assert impossible.route == "L2"

    for bad_args in ((101, 1), (-1, 1)):
        with pytest.raises(ValueError):
            decide_route(None, bad_args[0], bad_args[1])
    with pytest.raises(ValueError):
        decide_route(None, 90, 9)
    with pytest.raises(ValueError):
        decide_route("not-a-calibrator", 90, 1)


def test_to_dict_roundtrip_and_save_load(tmp_path):
    calibrator = _synthetic_calibrator()
    data = calibrator.to_dict()
    assert data["version"] == SERIALIZATION_VERSION == 2
    assert data["raw_semantics"] == "joint"
    assert data["max_actions"] == MAX_ACTIONS
    assert data["counts"] == {"1": 80, "3": 70}
    assert set(data["breakpoints"]) == {"1", "3"}
    assert json.loads(json.dumps(data, allow_nan=False)) == data

    restored = LengthCalibrator.from_dict(json.loads(json.dumps(data)))
    assert restored == calibrator
    grid = (0, 25, 50, 70, 80, 85, 90, 95, 99.5, 100)
    for raw in grid:
        for n_actions in range(1, MAX_ACTIONS + 1):
            assert restored.calibrate(raw, n_actions) == calibrator.calibrate(raw, n_actions)
            assert restored.calibrate_per_step(raw, n_actions) == calibrator.calibrate_per_step(raw, n_actions)
    for n_actions in range(1, MAX_ACTIONS + 1):
        assert restored.threshold_for_length(n_actions) == calibrator.threshold_for_length(n_actions)

    path = tmp_path / "confidence_calibrator.json"
    calibrator.save(path)
    loaded = LengthCalibrator.load(path)
    assert loaded == calibrator

    # Version 1 files remain readable and default to joint semantics.
    v1 = copy.deepcopy(data)
    v1["version"] = 1
    v1.pop("raw_semantics")
    legacy = LengthCalibrator.from_dict(v1)
    assert legacy.raw_semantics == "joint" and legacy == calibrator

    empty = LengthCalibrator()
    empty_data = empty.to_dict()
    assert empty_data["counts"] == {} and empty_data["breakpoints"] == {}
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
    bad_semantics = copy.deepcopy(base)
    bad_semantics["raw_semantics"] = "marginal"
    cases.append(bad_semantics)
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
    full_report = full.evaluate(_length_one_samples() + _length_three_samples())
    assert set(full_report) == {1, 3}
    assert full_report[1]["n"] == 80 and full_report[3]["n"] == 70
    assert full_report[1]["mean_raw"] == pytest.approx(85.0)
    assert full_report[1]["mean_success"] == pytest.approx(0.7)
    assert full_report[3]["mean_success"] == pytest.approx(29.0 / 70.0)
    for metrics in full_report.values():
        for key in ("mean_brier", "calibrated_brier", "mean_success", "ece", "raw_ece"):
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
        calibrator.length_thresholds(float("inf"), [1])
    with pytest.raises(ValueError):
        LengthCalibrator(raw_semantics="mixed")
    for bad_args in (
        (101, 1, True), (-1, 1, True), (float("nan"), 1, True),
        (90, 0, True), (90, 9, True), (90, 1, 1), (90, 1, "yes"),
    ):
        with pytest.raises(ValueError):
            CalibrationSample(*bad_args)
    for bad_samples in (
        [], [(90, 1)], [(90, 1, True, "extra")], [(90, 1, 1)],
        [(101, 1, True)], [(90, 9, True)], [{"raw": 90}], None,
    ):
        with pytest.raises(ValueError):
            LengthCalibrator().fit(bad_samples)

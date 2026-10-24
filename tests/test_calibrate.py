"""The hardware-validation pipeline end to end on the simulated arm: every experiment, then the fit, must recover the
servo the SimBus was built from (which differs from the package prior on purpose)."""

import contextlib
import io
import json

import numpy as np
import pytest

from servosense.calibrate import analysis, experiments
from servosense.calibrate.__main__ import run_all_sim
from servosense.calibrate.rig import Rig, SafetyStop
from servosense.calibrate.simbus import SIM_TRUTH, SimBus


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    out = tmp_path_factory.mktemp("hw_sim")
    with contextlib.redirect_stdout(io.StringIO()):
        run_all_sim(Rig(SimBus(seed=1), out))
        res = analysis.analyze(out, figures=False)
    return out, res


def test_recovers_firmware_loop(fitted):
    _, res = fitted
    m = res["measured"]
    assert m["vin"] == pytest.approx(SIM_TRUTH.vin, abs=0.1)
    assert m["error_gain"] == pytest.approx(SIM_TRUTH.error_gain, rel=0.03)
    assert m["min_startup_duty"] == pytest.approx(SIM_TRUTH.min_startup_duty, abs=0.002)
    assert m["dead_zone_counts"] == SIM_TRUTH.dead_zone_counts
    assert m["resistance"] == pytest.approx(SIM_TRUTH.resistance, rel=0.05)
    assert all(s["sign_matches_servosense"] for s in res["stall"])


def test_recovers_gearbox_friction(fitted):
    _, res = fitted
    m = res["measured"]
    assert m["load_friction_external"] == pytest.approx(SIM_TRUTH.load_friction_external, abs=0.03)
    assert m["load_friction_external_stribeck"] == pytest.approx(SIM_TRUTH.load_friction_external_stribeck, abs=0.04)
    assert m["friction_base"] == pytest.approx(SIM_TRUTH.friction_base, abs=0.015)
    for fit in res["liftlower"].values():
        assert fit["torque_scale"] == pytest.approx(1.0, abs=0.05)
        assert fit["ratio"] == pytest.approx(fit["ratio_pred"], abs=0.05)


def test_press_signal_within_friction_band(fitted):
    _, res = fitted
    (p,) = res["press"]
    lo, hi = sorted(p["pred_band_counts_per_N"])
    assert lo <= p["drive_press"]["counts_per_N"] <= hi
    assert p["noise_std"] == pytest.approx(0.82, abs=0.15)
    assert p["hysteresis_N"] > 0.2  # the gearbox holds part of the contact force without the duty changing


def test_noise_and_rate(fitted):
    _, res = fitted
    (n,) = res["noise"]
    assert n["read_hz"] == pytest.approx(30.0, rel=0.01)
    assert np.allclose(n["load_std"], 0.82, atol=0.15)  # +-1 count uniform


def test_report_written(fitted):
    out, _ = fitted
    text = (out / "report.md").read_text()
    assert "SIMULATED RUN" in text and "MEASURED = dataclasses.replace(STS3215_7V4" in text
    params = json.loads((out / "measured_params.json").read_text())
    assert params["params"]["error_gain"] == pytest.approx(SIM_TRUTH.error_gain, rel=0.03)


def test_safety_stop_on_sustained_overload(tmp_path):
    rig = Rig(SimBus(), tmp_path)
    j = rig.index("elbow_flex")
    rig.bus.add_stop(j, gap_counts=5, side=1)
    rig.hold()
    g = rig.goal.copy()
    g[j] += 400  # far into the stop: duty saturates
    with pytest.raises(SafetyStop):
        rig.run(3.0, g, "overload")
    # frozen: the goal now equals the present position, so the duty has collapsed
    s = rig.run(0.5, None, "after")
    assert abs(s["load"][j]) < 0.5 * rig.overload_load[j]


def test_stall_never_trips_protection(tmp_path):
    rig = Rig(SimBus(), tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        experiments.stall(rig, "elbow_flex", direction=1)
    assert not bool(rig.bus.model._overload.any())


def test_liftlower_without_weights(tmp_path):
    """A single run with no added mass still estimates mu_e (friction_base taken from the prior)."""
    with contextlib.redirect_stdout(io.StringIO()):
        experiments.liftlower(Rig(SimBus(), tmp_path), "elbow_flex", mass_g=0.0)
        res = analysis.analyze(tmp_path, figures=False)
    slow, fast = res["liftlower"]["5"], res["liftlower"]["30"]
    assert slow["single_mass"] and fast["single_mass"]
    assert slow["mu_e"] == pytest.approx(slow["mu_e_pred"], abs=0.03)
    assert fast["mu_e"] == pytest.approx(fast["mu_e_pred"], abs=0.03)
    assert slow["arm_gravity_torque"] == pytest.approx(0.30, abs=0.02)  # SimBus elbow gravity


def test_options_after_the_experiment_name():
    from servosense.calibrate.__main__ import build_parser

    a = build_parser().parse_args(["all", "--sim", "--out", "/tmp/x"])
    assert a.sim and a.out == "/tmp/x"
    a = build_parser().parse_args(["--sim", "--out", "/tmp/y", "press"])
    assert a.sim and a.out == "/tmp/y"

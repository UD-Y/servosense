"""Fits for the runs written by :mod:`.experiments`, the measured parameter set, and the sim-vs-real report.

numpy only; figures are drawn when matplotlib is installed. Every prediction uses :data:`servosense.STS3215_7V4` with
the supply voltage the arm measured, so "predicted" means "what servosense says before seeing this arm".
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..params import CURRENT_LSB_A, STS3215_7V4, STS3215Params

RAD_PER_COUNT = 2 * math.pi / 4096
COUNTS_PER_DEG = 4096 / 360
DETECT_COUNTS = 3  # a change larger than the +-1 count noise band plus one quantization step


@dataclass
class Run:
    path: Path
    info: dict
    data: dict

    @property
    def name(self) -> str:
        return self.info["experiment"]

    @property
    def meta(self) -> dict:
        return self.info["meta"]

    def mask(self, tag: str) -> np.ndarray:
        tags = self.info["tags"]
        return self.data["tag"] == tags.index(tag) if tag in tags else np.zeros(len(self.data["t"]), bool)

    def tags(self, prefix: str) -> list[str]:
        return [t for t in self.info["tags"] if t.startswith(prefix)]

    def cfg(self, reg: str, j: int) -> int:
        return self.info["config"][reg][j]


def load_runs(directory: str | Path) -> list[Run]:
    runs = []
    for js in sorted(Path(directory).glob("*.json")):
        info = json.loads(js.read_text())
        if "experiment" not in info or not js.with_suffix(".npz").exists():
            continue
        with np.load(js.with_suffix(".npz")) as z:
            runs.append(Run(js, info, {k: z[k] for k in z.files}))
    return runs


def _tail(mask: np.ndarray, frac: float) -> np.ndarray:
    """The last ``frac`` of the samples selected by ``mask`` (the settled part of a hold)."""
    idx = np.flatnonzero(mask)
    return idx[int(len(idx) * (1 - frac)):] if len(idx) else idx


def supply_voltage(runs: list[Run]) -> float | None:
    """Median bus voltage while the servos work (stall / lift-lower / press), else at idle."""
    loaded = [r.data["volt"].ravel() for r in runs if r.name.split("_")[0] in ("stall", "liftlower", "press")]
    idle = [r.data["volt"].ravel() for r in runs if r.name == "inventory"]
    pool = loaded or idle
    return float(np.median(np.concatenate(pool))) * 0.1 if pool else None


# --- noise ---------------------------------------------------------------------------------------------------------


def fit_noise(run: Run) -> dict:
    d = run.data
    still = _tail(run.mask("still"), 1.0)
    t = d["t"][still]
    out = {
        "run": run.path.stem,
        "read_hz": float(1 / np.median(np.diff(t))),
        "dt_p95_ms": float(np.percentile(np.diff(t), 95) * 1e3),
        "read_ms_median": float(np.median(d["read_ms"][still])),
        "read_ms_p95": float(np.percentile(d["read_ms"][still], 95)),
        "load_mean": d["load"][still].mean(0).tolist(),
        "load_std": d["load"][still].std(0).tolist(),
        "current_mean": d["cur"][still].mean(0).tolist(),
        "current_std": d["cur"][still].std(0).tolist(),
    }
    base = d["load"][still].mean(0)
    out["push_delta_load"] = {}
    for tag in run.tags("push_"):
        sel = _tail(run.mask(tag), 0.6)
        out["push_delta_load"][tag[5:]] = (d["load"][sel].mean(0) - base).tolist()
    return out


# --- stall ---------------------------------------------------------------------------------------------------------


def stall_points(run: Run) -> np.ndarray:
    """Per step: ``[k, err, load, current, volt_V, vel]`` averaged over the settled 40 % of the hold."""
    j = run.meta["joint_index"]
    d = run.data
    rows = []
    for tag in run.tags("step:"):
        sel = _tail(run.mask(tag), 0.4)
        err = d["goal"][sel, j] - d["pos"][sel, j]
        rows.append([float(tag[5:]), err.mean(), d["load"][sel, j].mean(), d["cur"][sel, j].mean(),
                     d["volt"][sel, j].mean() * 0.1, d["vel"][sel, j].mean()])  # fmt: skip
    return np.array(rows)


def _infer_stall_meta(run: Run) -> None:
    """Stall runs stopped before the end (older runs saved no settings): the joint is the one that moved most."""
    if "joint_index" in run.meta:
        return
    d = run.data
    j = int(np.argmax(np.ptp(d["pos"], axis=0)))
    app = run.mask("approach")
    direction = int(np.sign(np.mean(d["goal"][app, j] - d["pos"][app, j]))) or 1
    overload = min(run.cfg("Overload_Torque", j) * 10, run.cfg("Max_Torque_Limit", j))
    run.meta.update(joint=run.info["joints"][j], joint_index=j, direction=direction, load_cap=0.7 * overload)


def fit_stall(run: Run) -> dict:
    j, direction = run.meta["joint_index"], run.meta["direction"]
    kp = run.cfg("P_Coefficient", j)
    pts = stall_points(run)
    k, err, load, cur, volt, vel = pts.T
    e = err * direction  # error into the stop, counts
    load_sign = int(np.sign(np.sum(load * err)))  # +1: Present_Load > 0 when Goal > Present (servosense convention)
    lo = load * direction * load_sign
    cap = run.meta["load_cap"]
    held = np.arange(len(e)) <= int(np.argmax(e))  # after the peak error the stop gave way (block slipped)
    sel = (e > 2.5) & (lo < 0.98 * cap) & held
    if sel.sum() < 3:
        raise ValueError(f"{run.path.name}: fewer than 3 usable stall points")
    a, b = np.polyfit(e[sel], lo[sel], 1)
    resid = lo[sel] - (a * e[sel] + b)
    # Dead zone: largest error with no output. Only visible when the first steps start near zero error (a joint
    # holding gravity already carries an error at contact).
    quiet = np.abs(lo) < DETECT_COUNTS
    dead = float(e[quiet].max()) if quiet.any() and e.min() < 1.5 else float("nan")
    duty = np.abs(load) / 1000
    amps = cur * CURRENT_LSB_A
    csel = sel & (cur > 0)
    s_i, c_i = np.polyfit(volt[csel] * duty[csel], amps[csel], 1) if csel.sum() >= 3 else (np.nan, np.nan)
    # Alternative: the servo senses supply-side current, duty * motor current = V duty^2 / R at a stall.
    k_q = float(np.sum(amps[csel] * duty[csel] ** 2) / np.sum(duty[csel] ** 4)) if csel.sum() >= 3 else np.nan
    rms_lin = float(np.std(amps[csel] - (s_i * volt[csel] * duty[csel] + c_i))) if csel.sum() >= 3 else np.nan
    rms_quad = float(np.std(amps[csel] - k_q * duty[csel] ** 2)) if csel.sum() >= 3 else np.nan
    raw_cur = run.data["cur"][:, j]
    return {
        "joint": run.meta["joint"], "run": run.path.stem, "kp": kp, "points": pts.tolist(),
        "load_per_count": float(a), "intercept_load": float(b), "rms_resid_load": float(resid.std()),
        "error_gain": float(a * 4096 / (2 * math.pi * 1000 * kp)),
        "min_startup_duty": float(max(b, 0.0) / 1000),
        "dead_zone_counts": dead,
        "load_sign": load_sign,
        "sign_matches_servosense": load_sign > 0,
        "resistance": float(1 / s_i) if s_i and s_i > 0 else float("nan"),
        "current_offset_A": float(c_i),
        "current_rms_linear_mA": rms_lin * 1e3,
        "current_rms_duty2_mA": rms_quad * 1e3,
        "current_duty2_A": k_q,  # Present_Current [A] = k * duty^2 at a stall
        "resistance_duty2": float(np.mean(volt[csel]) / k_q) if k_q and k_q > 0 else float("nan"),
        "current_law": "duty^2 (supply side)" if rms_quad < rms_lin else "linear (motor current)",
        "current_sign_bit_seen": bool((raw_cur > 0x7FFF).any()),
        "max_velocity_counts_s": float(np.abs(vel).max()),
    }


# --- lift / lower --------------------------------------------------------------------------------------------------


def liftlower_rows(run: Run, kt: float, resistance: float) -> list[dict]:
    """Per speed and branch: mean motor torque (from duty, voltage and speed), load and speed in the mid sweep."""
    m = run.meta
    j, center, amp = m["joint_index"], m["center"], m["amp_counts"]
    d = run.data
    up_load = np.sign(m["hold_load"]) or 1.0  # Present_Load sign while holding against gravity
    up_counts = np.sign(m["hold_err"]) or 1.0  # count direction of "up"
    rows = []
    for v in m["speeds_dps"]:
        sel = run.mask(f"sweep:{v:g}")
        g, pos = d["goal"][sel, j], d["pos"][sel, j].astype(float)
        # Speed from positions: Present_Velocity comes in steps of 50 counts/s (coarse at 5 deg/s = 57 counts/s).
        vel = np.gradient(pos, d["t"][sel])
        load, volt = d["load"][sel, j].astype(float), d["volt"][sel, j] * 0.1
        moving = np.sign(g - pos)  # toward the goal (the pass's end point, or the leading host goal)
        fast = np.abs(vel) > 0.5 * v * COUNTS_PER_DEG
        v_run = float(np.median(np.abs(vel[fast]))) if fast.any() else v * COUNTS_PER_DEG
        # Second half of each pass (center -> 80 % of the amplitude, ahead of the turnaround), at the steady speed:
        # the transient after a turnaround has decayed. Lift and lower windows mirror about the start pose.
        ahead = (pos - center) * moving
        ok = (ahead > 0) & (ahead < 0.8 * amp) & (np.sign(vel) == moving) & (np.abs(np.abs(vel) - v_run) < 0.25 * v_run)
        for branch, bsel in (("lift", ok & (moving * up_counts > 0)), ("lower", ok & (moving * up_counts < 0))):
            if bsel.sum() < 5:
                continue
            duty = load[bsel] * up_load / 1000
            w = vel[bsel] * up_counts * RAD_PER_COUNT
            tau = kt * (volt[bsel] * duty - kt * w) / resistance
            rows.append({"mass_g": m["mass_g"], "dT": m["added_torque_nm"], "speed_dps": v, "branch": branch,
                         "tau": float(tau.mean()), "load_up": float((load[bsel] * up_load).mean()),
                         "omega": float(w.mean()), "n": int(bsel.sum())})  # fmt: skip
    return rows


def mu_ext_effective(p: STS3215Params, omega: float) -> float:
    """BAM m5 external-load friction at speed ``omega``: ``mu_e + s(w) * mu_es``."""
    s = math.exp(-((abs(omega) / p.dtheta_stribeck) ** p.alpha))
    return p.load_friction_external + s * p.load_friction_external_stribeck


def asymmetry_ratio(mu_e: float, mu_m: float) -> float:
    """d(motor torque)/d(load torque) lowering over lifting: ``(1-mu_e)(1-mu_m) / ((1+mu_e)(1+mu_m))``."""
    return (1 - mu_e) * (1 - mu_m) / ((1 + mu_e) * (1 + mu_m))


def fit_liftlower(rows: list[dict], mu_m: float, prior: STS3215Params) -> dict:
    """Per speed, with >= 2 masses: solve the quasi-static m5 balance for mu_e, friction_base and a torque scale.

    Lifting  ``tau (1 - mu_m) = (T0 + dT)(1 + mu_e) + f_b``;  lowering ``tau (1 + mu_m) = (T0 + dT)(1 - mu_e) - f_b``,
    with ``tau = s * kt (V d - kt w) / R``. ``s`` absorbs any error in kt / R; ``mu_m`` is held at the prior.
    """
    out = {}
    for v in sorted({r["speed_dps"] for r in rows}):
        lift = [r for r in rows if r["speed_dps"] == v and r["branch"] == "lift"]
        lower = [r for r in rows if r["speed_dps"] == v and r["branch"] == "lower"]
        res = {"lift_tau": [(r["dT"], r["tau"]) for r in lift], "lower_tau": [(r["dT"], r["tau"]) for r in lower]}
        omega = float(np.mean([abs(r["omega"]) for r in lift + lower])) if lift + lower else 0.0
        mu_pred = mu_ext_effective(prior, omega)
        res.update(omega=omega, mu_e_pred=mu_pred, ratio_pred=asymmetry_ratio(mu_pred, prior.load_friction_motor))
        if len({r["dT"] for r in lift}) >= 2 and len({r["dT"] for r in lower}) >= 2:
            ku, iu = np.polyfit([r["dT"] for r in lift], [r["tau"] for r in lift], 1)
            kd, i_d = np.polyfit([r["dT"] for r in lower], [r["tau"] for r in lower], 1)
            s = (ku * (1 - mu_m) + kd * (1 + mu_m)) / 2
            mu_e = (ku * (1 - mu_m) - kd * (1 + mu_m)) / (2 * s)
            a, b = iu * (1 - mu_m) / s, i_d * (1 + mu_m) / s
            t0 = (a + b) / 2
            lu = np.polyfit([r["dT"] for r in lift], [r["load_up"] for r in lift], 1)[0]
            ld = np.polyfit([r["dT"] for r in lower], [r["load_up"] for r in lower], 1)[0]
            res.update(slope_lift=float(ku), slope_lower=float(kd), torque_scale=float(s), mu_e=float(mu_e),
                       arm_gravity_torque=float(t0), friction_base=float(a - t0 * (1 + mu_e)),
                       load_per_nm_lift=float(lu), load_per_nm_lower=float(ld), ratio=float(ld / lu))  # fmt: skip
        else:
            # One mass (e.g. 0 g only): two equations, so take friction_base (+ viscous at this speed) from the prior
            # and solve the arm's own gravity torque T and mu_e:  A = tau_up (1 - mu_m) = T (1 + mu_e) + f,
            # B = tau_dn (1 + mu_m) = T (1 - mu_e) - f   ->   T = (A + B) / 2,  mu_e = (A - B - 2 f) / (2 T).
            pairs = [(lf, lw) for lf in lift for lw in lower if lf["dT"] == lw["dT"]]
            if pairs:
                f = prior.friction_base + prior.friction_viscous * omega
                a = np.mean([lf["tau"] for lf, _ in pairs]) * (1 - mu_m)
                b = np.mean([lw["tau"] for _, lw in pairs]) * (1 + mu_m)
                t = (a + b) / 2
                res.update(single_mass=True, arm_gravity_torque=float(t), mu_e=float((a - b - 2 * f) / (2 * t)),
                           half_band_tau=float((a - b) / 2))  # fmt: skip
        out[f"{v:g}"] = res
    return out


# --- press ---------------------------------------------------------------------------------------------------------


def fit_press(run: Run, prior: STS3215Params, resistance: float, vin: float) -> dict:
    m = run.meta
    j = m["joint_index"]
    d = run.data
    names = run.info["joints"]
    e = names.index("elbow_flex")
    pts = []
    for p in m["points"]:
        sel = run.mask(f"pt:{p['i']}")
        if sel.any():
            pts.append({**p, "load": d["load"][sel].mean(0).tolist(), "load_std": d["load"][sel].std(0).tolist()})
    press = [p for p in pts if p["branch"] == "press"]
    release = [p for p in pts if p["branch"] == "release"]
    hold = press[0]["load"][j] if press else 0.0
    out = {"joint": m["joint"], "run": run.path.stem, "points": pts, "hold_load": hold}
    zero = [p for p in press if p["F_N"] < 0.05]
    out["noise_std"] = float(np.mean([p["load_std"][j] for p in zero])) if zero else float("nan")

    def slope(points, jj, cond=lambda p: True):
        sel = [p for p in points if p["F_N"] > 0.2 and cond(p)]
        if len(sel) < 3:
            return None
        k, c = np.polyfit([p["F_N"] for p in sel], [p["load"][jj] for p in sel], 1)
        return {"counts_per_N": float(k), "intercept": float(c), "n": len(sel),
                "F_range": [min(p["F_N"] for p in sel), max(p["F_N"] for p in sel)]}  # fmt: skip

    out["drive_press"] = slope(press, j)
    out["drive_release"] = slope(release, j)
    out["elbow_press"] = slope(press, e)
    out["elbow_release"] = slope(release, e)
    if out["drive_press"]:
        out["min_detectable_N"] = DETECT_COUNTS / abs(out["drive_press"]["counts_per_N"])
    # Same goal, pressing vs releasing: the gearbox stiction band (force the arm holds without its duty changing).
    by_off = {p["offset"]: p for p in press}
    pairs = [(by_off[r["offset"]], r) for r in release if r["offset"] in by_off]
    out["hysteresis_N"] = max((abs(a["F_N"] - b["F_N"]) for a, b in pairs), default=float("nan"))
    out["hysteresis_load"] = max((abs(a["load"][j] - b["load"][j]) for a, b in pairs), default=float("nan"))
    lever = m.get("lever_m")
    if lever:
        # Present_Load counts per N of tip force without friction; contact unloads the holding motor (sign of hold).
        c = -float(np.sign(hold) or 1.0) * 1000 * resistance / (vin * prior.kt) * lever
        mu_e = mu_ext_effective(prior, 0.0)
        mu_m = prior.load_friction_motor
        out["pred_no_friction_counts_per_N"] = c
        # quasi-static m5 bounds: contact back-drives the holding motor ... motor pushes into the contact
        out["pred_band_counts_per_N"] = sorted([c * (1 - mu_e) / (1 + mu_m), c * (1 + mu_e) / (1 - mu_m)], key=abs)
    return out


# --- measured parameters and report --------------------------------------------------------------------------------


def analyze(directory: str | Path, figures: bool = True) -> dict:
    """Fit every run in ``directory``; write ``report.md`` and ``measured_params.json`` there."""
    directory = Path(directory)
    runs = load_runs(directory)
    if not runs:
        raise FileNotFoundError(f"no runs in {directory}")
    vin = supply_voltage(runs) or STS3215_7V4.vin
    prior = dataclasses.replace(STS3215_7V4, vin=vin)
    res: dict = {"dir": str(directory), "vin": vin, "simulated": any(r.info["simulated"] for r in runs)}

    inv = [r for r in runs if r.name == "inventory"]
    if inv:
        res["inventory"] = {**inv[-1].meta, "config": inv[-1].info["config"]}
    res["noise"] = [fit_noise(r) for r in runs if r.name == "noise"]
    res["stall"] = []
    for r in runs:
        if r.name == "partial_stall" and r.tags("step:"):
            _infer_stall_meta(r)
        if r.name.startswith("stall_") or (r.name == "partial_stall" and "joint_index" in r.meta):
            try:
                res["stall"].append(fit_stall(r))
            except ValueError as e:
                print(f"[fit] skipped: {e}")
    # R from the current only if the current follows servosense's motor-current law; with supply-side sensing
    # (duty^2) the current scale (6.5 mA/count) and R cannot be separated, so R keeps the prior.
    stall_ok = [s for s in res["stall"] if not math.isnan(s["resistance"]) and s["current_law"].startswith("linear")]
    resistance = float(np.median([s["resistance"] for s in stall_ok])) if stall_ok else prior.resistance

    rows = []
    for r in runs:
        if r.name.startswith("liftlower_"):
            rows += liftlower_rows(r, prior.kt, resistance)
    res["liftlower_rows"] = rows
    res["liftlower"] = fit_liftlower(rows, prior.load_friction_motor, prior) if rows else {}
    res["press"] = [fit_press(r, prior, resistance, vin) for r in runs if r.name.startswith("press_")]
    res["poses"] = [p for r in runs if r.name == "pose" for p in r.meta["poses"]]

    measured, provenance = measured_params(res, prior, resistance)
    res["measured"] = {k: getattr(measured, k) for k in provenance}
    res["provenance"] = provenance
    (directory / "measured_params.json").write_text(json.dumps(
        {"params": dataclasses.asdict(measured), "measured_fields": provenance, "source_dir": str(directory)},
        indent=1))  # fmt: skip
    (directory / "fit.json").write_text(json.dumps(res, indent=1, default=float))
    figs = draw_figures(res, runs, prior, directory) if figures else []
    (directory / "report.md").write_text(report(res, prior, measured, provenance, figs))
    print(f"[fit] wrote {directory / 'report.md'}, measured_params.json, fit.json" + (f", {len(figs)} figures" if figs else ""))
    return res


def measured_params(res: dict, prior: STS3215Params, resistance: float) -> tuple[STS3215Params, dict]:
    """The prior with every field these runs measured replaced; ``provenance`` says which run gave each."""
    upd, prov = {"vin": res["vin"]}, {"vin": "median Present_Voltage under load"}
    if res["stall"]:
        upd["error_gain"] = float(np.median([s["error_gain"] for s in res["stall"]]))
        upd["min_startup_duty"] = float(np.median([s["min_startup_duty"] for s in res["stall"]]))
        dead = [s["dead_zone_counts"] for s in res["stall"] if not math.isnan(s["dead_zone_counts"])]
        if dead:
            upd["dead_zone_counts"] = int(round(max(dead)))
        joints = ", ".join(s["joint"] for s in res["stall"])
        for k in ("error_gain", "min_startup_duty") + (("dead_zone_counts",) if dead else ()):
            prov[k] = f"stall staircase ({joints})"
        if not math.isnan(resistance) and resistance != prior.resistance:
            upd["resistance"] = resistance
            prov["resistance"] = f"stall current vs V*duty ({joints})"
    ll = res["liftlower"]
    fast = [v for v in ll.values() if "mu_e" in v and v["omega"] > 1.3 * prior.dtheta_stribeck]  # s(w) < 1e-5
    slow = [v for v in ll.values() if "mu_e" in v and v["omega"] < 0.5 * prior.dtheta_stribeck]
    note = " (one mass: friction_base from the prior)" if any(v.get("single_mass") for v in fast + slow) else ""
    if fast:
        upd["load_friction_external"] = max(0.0, fast[0]["mu_e"])
        prov["load_friction_external"] = f"lift/lower at {math.degrees(fast[0]['omega']):.0f} deg/s{note}"
        if slow:
            upd["load_friction_external_stribeck"] = max(0.0, slow[0]["mu_e"] - fast[0]["mu_e"])
            prov["load_friction_external_stribeck"] = f"lift/lower slow minus fast{note}"
    if slow and "friction_base" in slow[0]:
        upd["friction_base"] = max(0.0, slow[0]["friction_base"])
        prov["friction_base"] = f"lift/lower at {math.degrees(slow[0]['omega']):.0f} deg/s"
    return dataclasses.replace(prior, **upd), prov


def _f(x, fmt=".3g"):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, fmt)


def report(res: dict, prior: STS3215Params, measured: STS3215Params, prov: dict, figs: list[str]) -> str:
    L = ["# servosense hardware validation", ""]
    if res["simulated"]:
        L += ["> **SIMULATED RUN** (SimBus dry run, not hardware). Numbers check the pipeline, not the servo.", ""]
    L += [f"Runs: `{res['dir']}`. Prior: `STS3215_7V4` with `vin` = measured {res['vin']:.2f} V. "
          "'Predicted' = what servosense says before seeing this arm.", ""]  # fmt: skip
    if "inventory" in res:
        inv = res["inventory"]
        L += ["## Inventory", "", f"Idle supply {inv['vin_idle']:.2f} V."]
        L += [f"- {'ok' if ok else '**FAIL**'}: {k}" for k, ok in inv["checks"].items()]
        L += [f"- note: {n}" for n in inv["notes"]] + [""]
    for n in res["noise"]:
        L += [f"## Bus rate and noise (holding still), `{n['run']}`", "",
              f"Read rate {n['read_hz']:.1f} Hz (p95 period {n['dt_p95_ms']:.1f} ms); one 6-register read "
              f"{n['read_ms_median']:.1f} ms median, {n['read_ms_p95']:.1f} ms p95. servosense models +-1 count "
              "uniform noise (std 0.82).", "",
              "| joint | Present_Load mean | std | Present_Current mean | std | " +
              " | ".join(f"push {d}: dLoad" for d in n["push_delta_load"]) + " |",
              "|---|---|---|---|---|" + "---|" * len(n["push_delta_load"])]  # fmt: skip
        for j, name in enumerate(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]):
            L.append(f"| {name} | {n['load_mean'][j]:.1f} | {n['load_std'][j]:.2f} | {n['current_mean'][j]:.1f} | "
                     f"{n['current_std'][j]:.2f} | " + " | ".join(f"{v[j]:+.0f}" for v in n["push_delta_load"].values()) + " |")  # fmt: skip
        L.append("")
    if res["stall"]:
        pred = 1000 * RAD_PER_COUNT * 16 * prior.error_gain
        L += ["## Stall staircase (firmware P loop, sign, resistance)", "",
              "| run | load/count (pred {:.2f}) | error_gain (prior {:.3f}) | start-up duty | dead zone | "
              "R [ohm] (prior {:.2f}) | Present_Current law (rms linear / duty^2, mA) | load sign = servosense | fit rms |".format(
                  pred, prior.error_gain, prior.resistance),
              "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for s in res["stall"]:  # noqa: B020
            L.append(f"| {s['run']} | {s['load_per_count']:.2f} | {s['error_gain']:.3f} | {s['min_startup_duty']:.4f} | "
                     f"{_f(s['dead_zone_counts'], '.1f')} | {_f(s['resistance'], '.2f')} | {s['current_law']} "
                     f"({s['current_rms_linear_mA']:.1f} / {s['current_rms_duty2_mA']:.1f}) | "
                     f"{'yes' if s['sign_matches_servosense'] else '**NO, flip**'} | {s['rms_resid_load']:.1f} |")  # fmt: skip
        L.append("")
    if res["liftlower"]:
        L += ["## Lift / lower (gearbox friction, push vs back-drive)", "",
              "| speed | w [rad/s] | mu_e fit | mu_e pred | ratio lower/lift fit | ratio pred | torque scale | friction_base | "
              "load/N.m lift | load/N.m lower |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for v, r in res["liftlower"].items():
            L.append(f"| {v} deg/s | {r['omega']:.3f} | {_f(r.get('mu_e'))} | {r['mu_e_pred']:.3f} | {_f(r.get('ratio'))} | "
                     f"{r['ratio_pred']:.3f} | {_f(r.get('torque_scale'))} | {_f(r.get('friction_base'))} | "
                     f"{_f(r.get('load_per_nm_lift'), '.0f')} | {_f(r.get('load_per_nm_lower'), '.0f')} |")  # fmt: skip
        L += ["", "Torque scale = measured / modelled motor torque per unit added load (1.0: kt, R and V are right).",
              "With one mass only (e.g. 0 g), mu_e assumes the prior friction_base and there is no torque scale; "
              "two or more masses fit both.", ""]
    for p in res["press"]:
        L += [f"## Press on a scale ({p['joint']}): the contact signal", "",
              f"Run `{p['run']}`.", "", "| quantity | measured | predicted |", "|---|---|---|"]
        band = p.get("pred_band_counts_per_N")
        for key, label, pred in (
            ("drive_press", f"{p['joint']}, pressing", (f"{p['pred_no_friction_counts_per_N']:.0f} without friction; "
             f"{band[0]:.0f} to {band[1]:.0f} with gearbox friction") if band else ""),
            ("drive_release", f"{p['joint']}, releasing", ""),
            ("elbow_press", "elbow_flex, pressing", ""),
            ("elbow_release", "elbow_flex, releasing", ""),
        ):  # fmt: skip
            r = p.get(key)
            L.append(f"| {label} [counts/N] | {_f(r['counts_per_N'], '.1f') if r else 'n/a'} | {pred} |")
        L += [f"| stiction band: largest force difference at the same goal, press vs release [N] | "
              f"{_f(p['hysteresis_N'], '.2f')} | |",
              f"| ... and Present_Load difference [counts] | {_f(p['hysteresis_load'], '.0f')} | |"]
        L += [f"| noise std at 0 N [counts] | {_f(p['noise_std'], '.2f')} | 0.82 |",
              f"| smallest detectable force ({DETECT_COUNTS} counts) [N] | {_f(p.get('min_detectable_N'), '.2f')} | |", ""]
        if not p.get("pred_no_friction_counts_per_N"):
            L += ["(Pass --lever-m, the horizontal distance from the shoulder_lift axis to the contact, for predictions.)", ""]
    if res["poses"]:
        L += ["## Reference poses (raw counts)", "", "| pose | counts | LeRobot deg |", "|---|---|---|"]
        L += [f"| {p['label']} | {', '.join(f'{c:.0f}' for c in p['counts'])} | "
              f"{', '.join(_f(c, '.1f') for c in p['lerobot_deg'])} |" for p in res["poses"]]  # fmt: skip
        L.append("")
    L += ["## Measured preset", "", "| field | prior | measured | from |", "|---|---|---|---|"]
    L += [f"| {k} | {getattr(prior, k) if k != 'vin' else STS3215_7V4.vin:.4g} | {getattr(measured, k):.4g} | {v} |"
          for k, v in prov.items()]  # fmt: skip
    L += ["", "```python", "import dataclasses", "from servosense import STS3215_7V4, so101_follower", "",
          "MEASURED = dataclasses.replace(STS3215_7V4, " +
          ", ".join(f"{k}={getattr(measured, k):.4g}" for k in prov) + ")",
          "params = so101_follower(MEASURED)", "```", ""]  # fmt: skip
    if figs:
        L += ["## Figures", ""] + [f"![{Path(f).stem}]({Path(f).name})" for f in figs] + [""]
    return "\n".join(L)


def draw_figures(res: dict, runs: list[Run], prior: STS3215Params, directory: Path) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[fit] matplotlib not installed: no figures (pip install matplotlib)")
        return []
    out = []
    if res["stall"]:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        for s in res["stall"]:
            k, err, load, cur, volt, _ = np.array(s["points"]).T
            e, lo = np.abs(err), np.abs(load)
            ax[0].plot(e, lo, "o", label=f"{s['joint']}: {s['load_per_count']:.2f}/count")
            ax[1].plot(volt * lo / 1000, cur * CURRENT_LSB_A, "o", label=f"{s['joint']}: R={_f(s['resistance'], '.2f')} ohm")
        x = np.linspace(0, ax[0].get_xlim()[1], 50)
        ax[0].plot(x, x * 1000 * RAD_PER_COUNT * 16 * prior.error_gain, "k--", lw=1, label="servosense prior")
        ax[0].set(xlabel="Goal - Present [counts]", ylabel="|Present_Load|", title="stall: P loop")
        xv = np.linspace(0, ax[1].get_xlim()[1], 50)
        ax[1].plot(xv, xv / prior.resistance, "k--", lw=1, label=f"prior R={prior.resistance:.2f}")
        ax[1].set(xlabel="V * duty [V]", ylabel="Present_Current [A]", title="stall: current")
        for a in ax:
            a.grid(alpha=0.3)
            a.legend(fontsize=8)
        out.append(_save(fig, directory / "stall.png"))
    rows = res["liftlower_rows"]
    if rows:
        speeds = sorted({r["speed_dps"] for r in rows})
        fig, axes = plt.subplots(1, len(speeds), figsize=(5.2 * len(speeds), 4), constrained_layout=True, squeeze=False)
        for ax, v in zip(axes[0], speeds):
            for br, c in (("lift", "tab:blue"), ("lower", "tab:orange")):
                pts = sorted((r["dT"], r["tau"]) for r in rows if r["speed_dps"] == v and r["branch"] == br)
                if pts:
                    ax.plot(*zip(*pts), "o-", c=c, label=br)
            fit = res["liftlower"].get(f"{v:g}", {})
            ax.set(title=f"{v:g} deg/s: mu_e {_f(fit.get('mu_e'))} (pred {fit.get('mu_e_pred', float('nan')):.2f})",
                   xlabel="added gravity torque [N.m]", ylabel="motor torque from duty [N.m]")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        out.append(_save(fig, directory / "liftlower.png"))
    for p in res["press"]:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
        for a, jn in zip(ax, (p["joint"], "elbow_flex")):
            jj = names.index(jn)
            for br, c in (("press", "tab:blue"), ("release", "tab:orange")):
                pts = [(q["F_N"], q["load"][jj]) for q in p["points"] if q["branch"] == br]
                if pts:
                    a.plot(*zip(*pts), "o-", c=c, ms=4, label=br)
            a.set(xlabel="scale force [N]", ylabel=f"Present_Load {jn}", title=jn)
            a.grid(alpha=0.3)
        if p.get("pred_no_friction_counts_per_N"):
            f = np.linspace(0, max(q["F_N"] for q in p["points"]), 20)
            ax[0].plot(f, p["hold_load"] + p["pred_no_friction_counts_per_N"] * f, "k--", lw=1, label="no-friction prediction")
        for a in ax:
            a.legend(fontsize=8)
        out.append(_save(fig, directory / f"press_{p['joint']}.png"))
    for r in runs:
        if r.name == "noise":
            fig, ax = plt.subplots(figsize=(11, 3.6), constrained_layout=True)
            t = r.data["t"] - r.data["t"][0]
            for j, n in enumerate(r.info["joints"]):
                ax.plot(t, r.data["load"][:, j], lw=0.8, label=n)
            for tag in r.tags("push_"):
                idx = np.flatnonzero(r.mask(tag))
                ax.axvspan(t[idx[0]], t[idx[-1]], color="0.9")
                ax.text(t[idx[0]], ax.get_ylim()[1], tag[5:], va="top", fontsize=8)
            ax.set(xlabel="t [s]", ylabel="Present_Load", title="hold still, then hand pushes")
            ax.legend(fontsize=7, ncol=6)
            out.append(_save(fig, directory / "noise.png"))
            break
    return out


def _save(fig, path: Path) -> str:
    fig.savefig(path, dpi=130)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return str(path)

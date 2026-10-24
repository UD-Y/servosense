"""The hardware experiments (docs/CALIBRATION_PROTOCOL.md). Each one drives the arm through a :class:`~.rig.Rig`,
logs every sample and saves one run; :mod:`.analysis` fits them.

| experiment | what moves | measures |
|---|---|---|
| inventory | nothing | register settings, supply voltage, model / firmware |
| noise     | nothing (operator pushes the gripper) | read rate, noise floor, Present_Load sign vs push direction |
| stall     | one joint into a padded stop, error staircase | error_gain, start-up duty, dead zone, sign bit, resistance |
| liftlower | one joint swept up / down under a hung mass | gearbox friction: push vs back-drive asymmetry |
| press     | shoulder_lift pressing the gripper tip into a scale | Present_Load counts per newton (the contact signal) |
| pose      | nothing (torque off, operator poses the arm) | raw counts at reference poses (sim / real zeros) |
"""

from __future__ import annotations

import math

import numpy as np

from .rig import Rig

COUNTS_PER_DEG = 4096 / 360
DEFAULT_GAIN_LOAD_PER_COUNT = 1000 * (2 * math.pi / 4096) * 16 * 0.192  # P=16, default error_gain: ~4.7


def inventory(rig: Rig) -> dict:
    """Print and save the servo configuration; flag anything that differs from what servosense assumes."""
    s = rig.read()
    cfg = rig.config
    names = rig.names
    print(f"{'register':30s}" + "".join(f"{n[:12]:>13s}" for n in names))
    for reg, vals in cfg.items():
        print(f"{reg:30s}" + "".join(f"{v:>13d}" for v in vals))
    for key in ("pos", "volt", "temp", "load", "cur"):
        print(f"{'now ' + key:30s}" + "".join(f"{v:>13d}" for v in s[key]))
    vin = float(np.median(s["volt"])) * 0.1
    checks = {
        "model_number_777 (STS3215)": bool((cfg["Model_Number"] == 777).all()),
        "operating_mode_position": bool((cfg["Operating_Mode"] == 0).all()),
        "lerobot_gains_P16_I0_D32": bool(
            (cfg["P_Coefficient"] == 16).all() and (cfg["I_Coefficient"] == 0).all() and (cfg["D_Coefficient"] == 32).all()
        ),
        "7.4V_servo (Max_Voltage_Limit <= 90)": bool((cfg["Max_Voltage_Limit"] <= 90).all()),
    }
    notes = []
    if abs(vin - 7.4) > 0.5:
        notes.append(f"supply reads {vin:.1f} V, not 7.4 V: set vin={vin:.1f} in the measured preset")
    if (cfg["Minimum_Startup_Force"] != 0).any():
        notes.append(f"Minimum_Startup_Force = {cfg['Minimum_Startup_Force'].tolist()} (servosense default assumes 0)")
    for k, ok in checks.items():
        print(f"[{'ok' if ok else '!!'}] {k}")
    for n in notes:
        print(f"[note] {n}")
    rig.run(1.0, None, "idle")
    rig.save("inventory", {"vin_idle": vin, "checks": checks, "notes": notes})
    return {"vin": vin, "checks": checks, "notes": notes}


def noise(rig: Rig, still_s: float = 10.0, push_s: float = 4.0) -> None:
    """Hold still (read rate, noise floor), then the operator pushes the gripper tip up / down / left / right."""
    rig.instruct(
        """NOISE + SIGN CHECK
Put the arm in a relaxed pose in free space (nothing touching it), e.g. the LeRobot rest pose lifted a little.
Torque will switch ON and hold the current pose. Then:
  1. keep your hands off for the 'still' phase,
  2. when told, push the gripper tip gently (about 1-2 N, a finger's light push) in the named direction,
     hold for the countdown, then let go."""
    )
    rig.hold()
    rig.run(1.0, None, "settle")
    print(f"[noise] still for {still_s:.0f} s ...")
    rig.run(still_s, None, "still")
    for d in ("up", "down", "left", "right"):
        print(f"\n>>> PUSH the gripper tip {d.upper()} now (hold {push_s:.0f} s)")
        rig.sim_apply(lambda b, d=d: b.set_push(d))
        rig.run(push_s, None, f"push_{d}")
        print(">>> let go")
        rig.sim_apply(lambda b: b.set_push(None))
        rig.run(2.0, None, f"free_{d}")
    rig.save("noise", {"still_s": still_s, "push_s": push_s})


def _jog_direction(rig: Rig, j: int, question: str, counts: float = 45) -> int:
    """Jog joint ``j`` by +``counts`` and back; ask the operator whether + was the asked-for direction."""
    start = rig.goal[j]
    print(f"[jog] moving {rig.names[j]} by +{counts:.0f} counts ({counts / COUNTS_PER_DEG:.0f} deg) and back")
    rig.ramp(j, start + counts, 30, "jog")
    yes = rig.ask_yes(question)
    rig.ramp(j, start, 30, "jog")
    return 1 if yes else -1


def stall(rig: Rig, joint: str = "gripper", direction: int | None = None, step: float | None = None,
          hold_s: float = 1.0, rest_s: float = 1.0, load_frac: float = 0.7, approach_cps: float = 30.0,
          max_travel: float = 1000.0, max_k: float = 300.0) -> None:  # fmt: skip
    """Drive ``joint`` onto a padded stop, then step the commanded error and record the stall duty.

    At a stall the joint does not move (w = 0), so Present_Load = P loop output: ``err*kp*error_gain + start-up``,
    and Present_Current = ``V*duty/R``. Every step is held ``hold_s`` and followed by ``rest_s`` at zero error, and
    the staircase stops at ``load_frac`` of the joint's Overload_Torque, so the servo's protection never latches.
    """
    j = rig.index(joint)
    cap = load_frac * rig.overload_load[j]
    where = ("between the gripper jaws (a wooden block, a thick eraser or a roll of tape, 1-3 cm wide)"
             if joint == "gripper" else
             f"so that {joint} meets it after a few degrees of travel; clamp or hold the block firmly")  # fmt: skip
    rig.instruct(
        f"""STALL STAIRCASE on {joint}
Place a rigid, padded block {where}.
The joint will move slowly (about 3 deg/s) until it touches the block, then push into it in small steps,
each for {hold_s:.0f} s, up to Present_Load {cap:.0f} ({cap / 10:.0f} % duty; the servo's own protection is at
{rig.overload_load[j] / 10:.0f} %). Keep fingers clear of the jaws / the block.""",
        sim=lambda b: b.add_stop(j, gap_counts=60, side=1),
    )
    rig.hold()
    rig.run(1.0, None, "settle")
    start = rig.goal.copy()
    if direction is None:
        what = "close" if joint == "gripper" else "move toward the block"
        direction = _jog_direction(rig, j, f"Did {joint} {what} just now (before coming back)?")

    # Approach until the joint lags its goal: it is touching the stop.
    lag_n = [0]

    def approach(t, s):
        g = rig.goal.copy()
        g[j] += direction * approach_cps / rig.hz
        return g

    def touching(s):
        lag = (rig.goal[j] - s["pos"][j]) * direction
        lag_n[0] = lag_n[0] + 1 if lag > 20 else 0
        if abs(s["pos"][j] - start[j]) > max_travel:
            raise RuntimeError(f"no stop found within {max_travel / COUNTS_PER_DEG:.0f} deg; check the block")
        return lag_n[0] >= 5

    rig.run(max_travel / approach_cps + 5, approach, "approach", stop_when=touching)
    g = rig.goal.copy()
    g[j] = rig.read()["pos"][j]
    rig.run(1.0, g, "contact")
    p0 = float(np.median(rig.recent("pos", j, 0.5)))
    print(f"[stall] contact at {p0:.0f} counts")

    step = step or max(2.0, round(cap / DEFAULT_GAIN_LOAD_PER_COUNT / 12))
    k = 0.0
    while k <= max_k:
        g = rig.goal.copy()
        g[j] = p0 + direction * k
        rig.run(hold_s, g, f"step:{k:g}")
        load = abs(rig.recent("load", j, 0.4 * hold_s).mean())
        err = (rig.recent_err(j, 0.4 * hold_s) * direction).mean()
        print(f"[stall] k={k:5.0f}  error {err:6.1f} counts  Present_Load {load:6.1f}")
        g[j] = p0
        rig.run(rest_s, g, f"rest:{k:g}")
        if load > cap:
            break
        k += 1 if k < 4 else step  # 1-count steps first: dead zone and start-up duty

    g = rig.goal.copy()
    g[j] = p0 - direction * 40
    rig.run(1.0, g, "release")
    rig.ramp(j, start[j], 60, "return")
    rig.save(f"stall_{joint}", {"joint": joint, "joint_index": j, "direction": direction, "p0": p0, "step": step,
                                "hold_s": hold_s, "load_cap": cap})  # fmt: skip


def liftlower(rig: Rig, joint: str = "elbow_flex", mass_g: float = 0.0, lever_m: float = 0.0,
              amp_deg: float = 15.0, speeds_dps: tuple[float, ...] = (5.0, 30.0), min_sweep_s: float = 16.0) -> None:  # fmt: skip
    """Sweep ``joint`` up and down through its start pose at each speed, with ``mass_g`` hung at ``lever_m``.

    Lifting, the motor drives the load; lowering, the load back-drives the gearbox. Run once per mass (0 g first);
    the fit takes the change of torque with the added gravity torque ``m*g*r`` on each branch.
    """
    j = rig.index(joint)
    torque = mass_g / 1000 * 9.81 * lever_m
    rig.instruct(
        f"""LIFT / LOWER on {joint}, added mass {mass_g:g} g at {lever_m * 100:g} cm from the {joint} axis
Pose: upper arm roughly vertical, forearm HORIZONTAL (check with a phone level app), wrist straight.
{'Hang the mass from a string loop at the measured distance (horizontal distance from the joint axis to the string).'
 if mass_g > 0 else 'No added mass for this run (the baseline). Use the SAME pose for every mass.'}
The joint will sweep +-{amp_deg:g} deg around this pose at {', '.join(f'{v:g}' for v in speeds_dps)} deg/s
(about {len(speeds_dps) * min_sweep_s:.0f} s). Keep clear of the arm's swing.""",
        sim=lambda b: b.set_extra_torque(j, torque),
    )
    rig.hold()
    rig.run(2.0, None, "hold")
    hold_load = float(rig.recent("load", j, 1.0).mean())
    hold_err = float(rig.recent_err(j, 1.0).mean())
    if abs(hold_load) < 30:
        print(f"[liftlower] warning: holding load only {hold_load:.0f} counts; is the forearm horizontal?")
    center = rig.goal[j]
    amp = amp_deg * COUNTS_PER_DEG
    # The firmware profiles each pass (Goal_Velocity): a 30 Hz goal staircase would make the duty ripple at the
    # command rate, and reads taken at a fixed phase of that ripple bias Present_Load.
    try:
        for v in speeds_dps:
            pass_s = 2 * amp / (v * COUNTS_PER_DEG)
            n = max(2, math.ceil(min_sweep_s / (2 * pass_s)))
            print(f"[liftlower] {v:g} deg/s, {n} cycles")
            rig.set_speed(j, v * COUNTS_PER_DEG)
            for end in [center + amp, center - amp] * n:
                g = rig.goal.copy()
                g[j] = end
                rig.run(pass_s + 0.4, g, f"sweep:{v:g}")
            g = rig.goal.copy()
            g[j] = center
            rig.run(amp / (v * COUNTS_PER_DEG) + 1.0, g, "pause")
    finally:
        rig.set_speed(j, 0)
    rig.save(f"liftlower_{joint}", {
        "joint": joint, "joint_index": j, "mass_g": mass_g, "lever_m": lever_m, "added_torque_nm": torque,
        "amp_counts": amp, "speeds_dps": list(speeds_dps), "center": center, "hold_load": hold_load,
        "hold_err": hold_err,
    })  # fmt: skip


def press(rig: Rig, joint: str = "shoulder_lift", down: int | None = None, step: float = 6.0,
          max_force_n: float = 5.0, lever_m: float | None = None, elbow_lever_m: float | None = None,
          settle_s: float = 1.0, avg_s: float = 1.0, max_points: int = 40, clear_counts: float = 60) -> None:  # fmt: skip
    """Press the gripper tip into a kitchen scale in small steps of ``joint``; the operator types each reading.

    Pressing branch up to ``max_force_n``, then the same goals in reverse (release branch, for hysteresis).
    """
    j = rig.index(joint)
    cap = 0.7 * rig.overload_load
    rig.instruct(
        f"""PRESS ON A SCALE with {joint}
Put the kitchen scale (grams, tared, 0.1-1 g resolution) under the gripper. Close the gripper; its tip should
be just above (0-5 mm) a hard spot on the pan (put a coin or a small wooden block there). Torque will switch
ON (the arm sags a little), then the script lifts the tip ~2 cm clear and lowers it again. The script lowers {joint} in small steps; after each step, read the scale and type the grams.
Type q to stop pressing early. Target: up to {max_force_n:g} N ({max_force_n / 9.81 * 1000:.0f} g).""",
        sim=lambda b: b.add_scale(j, gap_counts=15, lever=lever_m or 0.25, elbow_lever=elbow_lever_m or 0.12),
    )
    rig.hold()
    rig.run(2.0, None, "hold")
    if down is None:
        hold_err = float(rig.recent_err(j, 1.0).mean())
        if abs(hold_err) >= 2:
            down = -int(np.sign(hold_err))  # gravity pulls opposite to the holding error
            print(f"[press] down = {down:+d} counts (from the holding error {hold_err:.1f})")
        else:
            down = -_jog_direction(rig, j, "Did the gripper tip move UP just now?")
    # Switching torque on lets the arm sag a few mm onto the scale: lift clear first, so the first points read 0 N.
    g = rig.goal.copy()
    g[j] -= down * clear_counts
    rig.run(1.5, g, "clear")
    center = rig.goal.copy()
    points = []

    def measure(offset: float, branch: str) -> float | None:
        g = center.copy()
        g[j] = center[j] + down * offset
        i = len(points)
        rig.run(settle_s, g, f"settle:{i}")
        grams = rig.ask_number(f"[{branch} {i:2d}, {offset:4.0f} counts] scale reading in grams "
                               "(Enter alone = 0, q = stop)", sim=lambda b: b.scale_grams(), empty=0.0)  # fmt: skip
        if grams is None:
            return None
        rig.run(avg_s, g, f"pt:{i}")
        load = rig.recent("load", j, avg_s).mean()
        points.append({"i": i, "offset": offset, "grams": grams, "F_N": grams * 9.81e-3, "branch": branch})
        print(f"         {grams:7.1f} g = {grams * 9.81e-3:5.2f} N   Present_Load[{joint}] {load:7.1f}")
        if (np.abs(rig.recent("load", slice(None), avg_s)).mean(axis=0) > cap).any():
            print("[press] load near the protection threshold: stop pressing")
            return None
        return grams * 9.81e-3

    offsets = [0.0]
    f = measure(0.0, "press")
    f_prev, stp = 0.0, step
    while f is not None and f < max_force_n and len(points) < max_points:
        off = offsets[-1] + (stp if f > 0.05 else 2 * step)  # bigger steps until the tip touches
        f = measure(off, "press")
        if f is None:
            break
        offsets.append(off)
        if f > 0.2 and f > f_prev:  # in contact: aim for ~10 points up to max_force_n
            stp = float(np.clip(round(stp * (max_force_n / 10) / (f - f_prev)), 1, 4 * step))
        f_prev = f
    for off in reversed(offsets[:-1]):
        if measure(off, "release") is None:
            break
    rig.ramp(j, center[j], 30, "return")
    rig.save(f"press_{joint}", {"joint": joint, "joint_index": j, "down": down, "lever_m": lever_m,
                                "elbow_lever_m": elbow_lever_m, "points": points, "center": center})  # fmt: skip


def pose(rig: Rig) -> None:
    """Torque off; record raw counts (and LeRobot degrees) at poses the operator sets by hand."""
    rig.instruct(
        """POSE CAPTURE (joint zeros)
Torque will switch OFF: support the arm. Move it by hand to each reference pose, type a label and press
Enter to record (q to finish). Suggested poses:
  calib_middle   - the 'middle of range' pose used by lerobot-calibrate
  forearm_level  - upper arm vertical, forearm horizontal, wrist straight (the lift/lower pose)
  arm_straight   - whole arm stretched horizontally forward, gripper in line with the forearm"""
    )
    rig.bus.disable_torque()
    captured = []
    while True:
        label = "sim_pose" if rig.sim and not captured else ("q" if rig.sim else input(">>> label (q = done): ").strip())
        if label.lower() == "q" or not label:
            break
        rig.run(0.5, None, f"pose:{label}")
        counts = np.median(np.array(rig._log["pos"][-15:]), axis=0)
        captured.append({"label": label, "counts": counts.tolist(), "lerobot_deg": rig.deg(counts).tolist()})
        print("    " + "  ".join(f"{n}={c:.0f}" for n, c in zip(rig.names, counts)))
    rig.save("pose", {"poses": captured})

"""servosense hardware validation CLI (docs/CALIBRATION_PROTOCOL.md).

    python -m servosense.calibrate --port PORT --robot-id my_follower <experiment> [options]
    python -m servosense.calibrate fit results/hw/2026-10-24
    python -m servosense.calibrate --sim all          # dry run of every experiment + fit, no hardware

Experiments: inventory, noise, stall, liftlower, press, pose, release. Runs go to ``--out``
(default ``results/hw/<date>``); ``fit`` writes report.md, measured_params.json and figures there.
The port defaults to $SERVOSENSE_PORT; use the /dev/serial/by-id/ path of the FOLLOWER arm.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

from . import analysis, experiments
from .rig import Abort, Rig, SafetyStop, load_calibration, open_lerobot_bus


def _floats(s: str) -> tuple[float, ...]:
    return tuple(float(x) for x in s.split(","))


def _add_common(ap: argparse.ArgumentParser, defaults: bool) -> None:
    def d(value):
        return value if defaults else argparse.SUPPRESS

    ap.add_argument("--port", default=d(os.environ.get("SERVOSENSE_PORT", "")), help="follower serial port")
    ap.add_argument("--robot-id", default=d(os.environ.get("SERVOSENSE_ROBOT_ID", "my_follower")),
                    help="LeRobot calibration id (for degrees in the logs)")
    ap.add_argument("--out", default=d(None), help="run directory (default results/hw/<date>, or results/hw/sim)")
    ap.add_argument("--hz", type=float, default=d(30.0), help="read / command rate (LeRobot: 30)")
    ap.add_argument("--sim", action="store_true", default=d(False), help="simulated arm (SimBus): dry run, no hardware")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m servosense.calibrate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    _add_common(ap, defaults=True)
    # The same options after the experiment name (SUPPRESS: they only override when given there).
    common = argparse.ArgumentParser(add_help=False)
    _add_common(common, defaults=False)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("inventory", parents=[common], help="read-only register dump and checks")
    p = sub.add_parser("noise", parents=[common], help="hold still (rate, noise), then hand pushes (sign)")
    p.add_argument("--still-s", type=float, default=10.0)
    p.add_argument("--push-s", type=float, default=4.0)
    p = sub.add_parser("stall", parents=[common], help="error staircase against a padded stop")
    p.add_argument("--joint", default="gripper")
    p.add_argument("--direction", type=int, choices=(-1, 1), default=None, help="count direction of the stop "
                   "(default: jog and ask)")  # fmt: skip
    p.add_argument("--step", type=float, default=None, help="error step [counts] (default: ~12 points to the cap)")
    p.add_argument("--hold-s", type=float, default=1.0)
    p.add_argument("--load-frac", type=float, default=0.7, help="stop at this fraction of Overload_Torque")
    p = sub.add_parser("liftlower", parents=[common], help="sweep a joint up / down under a hung mass (run once per mass)")
    p.add_argument("--joint", default="elbow_flex")
    p.add_argument("--mass-g", type=float, default=0.0, help="added mass [g] (default 0: no weights needed)")
    p.add_argument("--lever-m", type=float, default=0.0, help="horizontal distance joint axis -> string [m]")
    p.add_argument("--amp-deg", type=float, default=15.0)
    p.add_argument("--speeds", type=_floats, default=(5.0, 30.0), help="deg/s, comma separated")
    p = sub.add_parser("press", parents=[common], help="press the gripper tip into a kitchen scale")
    p.add_argument("--joint", default="shoulder_lift")
    p.add_argument("--down", type=int, choices=(-1, 1), default=None, help="count direction of 'down'")
    p.add_argument("--step", type=float, default=6.0, help="initial goal step [counts]")
    p.add_argument("--max-force-n", type=float, default=5.0)
    p.add_argument("--lever-m", type=float, default=None, help="horizontal distance shoulder_lift axis -> contact [m] "
                   "(asked during the run if not given)")  # fmt: skip
    p.add_argument("--elbow-lever-m", type=float, default=None, help="horizontal distance elbow axis -> contact [m]")
    sub.add_parser("pose", parents=[common], help="torque off; record raw counts at reference poses")
    sub.add_parser("release", parents=[common], help="switch torque off (after supporting the arm)")
    p = sub.add_parser("fit", parents=[common], help="fit all runs in a directory and write the report")
    p.add_argument("dir", nargs="?", default=None)
    p.add_argument("--no-figures", action="store_true")
    sub.add_parser("all", parents=[common], help="with --sim: every experiment then fit (pipeline check)")
    return ap


def run_all_sim(rig: Rig) -> None:
    experiments.inventory(rig)
    experiments.noise(rig)
    experiments.stall(rig, "gripper")
    experiments.stall(rig, "elbow_flex")
    for m in (0.0, 100.0, 200.0):
        experiments.liftlower(rig, "elbow_flex", mass_g=m, lever_m=0.15)
    experiments.press(rig, "shoulder_lift", lever_m=0.25, elbow_lever_m=0.12)
    experiments.pose(rig)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out or (Path("results/hw") / ("sim" if args.sim else dt.date.today().isoformat())))
    if args.cmd == "fit":
        analysis.analyze(args.dir or out, figures=not args.no_figures)
        return 0
    if args.sim:
        from .simbus import SimBus

        bus = SimBus()
    else:
        if not args.port or not Path(args.port).exists():
            found = sorted(str(p) for p in Path("/dev/serial/by-id").glob("*")) if Path("/dev/serial/by-id").exists() else []
            sys.exit(f"port {args.port!r} does not exist. Use the follower's /dev/serial/by-id/... path.\n"
                     "Connected serial devices:\n  " + ("\n  ".join(found) or "(none: is the arm plugged in and powered?)"))
        bus = open_lerobot_bus(args.port)
    rig = Rig(bus, out, hz=args.hz, calibration=load_calibration(args.robot_id), port=args.port)
    print(f"[rig] {'SIMULATED' if args.sim else args.port}, logging to {out}/ at {args.hz:g} Hz")
    done = False
    stop_reason = None
    try:
        if args.cmd == "inventory":
            experiments.inventory(rig)
        elif args.cmd == "noise":
            experiments.noise(rig, args.still_s, args.push_s)
        elif args.cmd == "stall":
            experiments.stall(rig, args.joint, args.direction, args.step, args.hold_s, load_frac=args.load_frac)
        elif args.cmd == "liftlower":
            experiments.liftlower(rig, args.joint, args.mass_g, args.lever_m, args.amp_deg, args.speeds)
        elif args.cmd == "press":
            experiments.press(rig, args.joint, args.down, args.step, args.max_force_n, args.lever_m, args.elbow_lever_m)
        elif args.cmd == "pose":
            experiments.pose(rig)
        elif args.cmd == "all":
            if not args.sim:
                sys.exit("'all' runs only with --sim; on hardware run the experiments one by one")
            run_all_sim(rig)
            analysis.analyze(out)
        done = True
    except SafetyStop as e:
        stop_reason = f"safety stop: {e}"
        print(f"\n[SAFETY STOP] {e}. The arm is holding its present pose.")
    except (Abort, KeyboardInterrupt):
        stop_reason = "stopped by the operator"
        print("\n[stopped] the arm is holding its present pose.")
        rig.freeze()
    except Exception as e:
        stop_reason = f"error: {e!r}"
        rig.freeze()
        raise
    finally:
        if not done and rig._log["t"]:
            rig.save(f"partial_{args.cmd}", {"aborted": True, "reason": stop_reason, **rig.meta})
        if args.cmd not in ("inventory", "pose"):  # these never switch torque on
            rig.release()
        bus.disconnect(disable_torque=False)
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())

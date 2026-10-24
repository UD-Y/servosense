"""The rig for the hardware experiments: a LeRobot Feetech bus (or :class:`~.simbus.SimBus`), a fixed-rate logger,
safety limits and operator prompts.

Positions are raw encoder counts (``normalize=False``), the units the firmware's P loop works in. Telemetry is what
LeRobot's ``sync_read`` returns: signed ``Present_Load`` (0.1 % duty, sign bit 10 decoded), unsigned
``Present_Current`` (6.5 mA), signed ``Present_Velocity`` (counts/s), ``Present_Voltage`` (0.1 V), ``Present_Temperature``
(deg C). lerobot is imported only by :func:`open_lerobot_bus`.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..params import LEROBOT_MOTOR_ORDER

LOG_REGISTERS = {
    "pos": "Present_Position", "vel": "Present_Velocity", "load": "Present_Load", "cur": "Present_Current",
    "volt": "Present_Voltage", "temp": "Present_Temperature",
}  # fmt: skip
CONFIG_REGISTERS = (
    "Operating_Mode", "P_Coefficient", "D_Coefficient", "I_Coefficient", "Max_Torque_Limit", "Torque_Limit",
    "Protection_Current", "Protective_Torque", "Protection_Time", "Overload_Torque", "Over_Current_Protection_Time",
    "Minimum_Startup_Force", "CW_Dead_Zone", "CCW_Dead_Zone", "Min_Position_Limit", "Max_Position_Limit",
    "Homing_Offset", "Max_Voltage_Limit", "Min_Voltage_Limit", "Max_Temperature_Limit", "Acceleration", "Phase",
)  # fmt: skip
ID_REGISTERS = ("Model_Number", "Firmware_Major_Version", "Firmware_Minor_Version")  # not sync-readable
CALIBRATION_DIR = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower"


class SafetyStop(RuntimeError):
    """A limit was hit; the rig has already frozen every joint at its present position."""


class Abort(RuntimeError):
    """The operator typed q."""


@dataclass
class Limits:
    """Rig-side limits, all tighter than the servo's own protection (which would latch the servo for seconds)."""

    load_frac: float = 0.9  # stop if |Present_Load| stays above this fraction of the joint's Overload_Torque ...
    load_time_s: float = 1.0  # ... for this long (the firmware latches after Protection_Time = 2 s above 100 %)
    max_temp_c: float = 55.0  # Max_Temperature_Limit is 70
    min_volt: float = 4.2  # V, median over the six servos (the wrist / gripper readings dip alone on a real arm) ...
    volt_time_s: float = 0.5  # ... sustained this long


def open_lerobot_bus(port: str):
    """Connect to an SO-101 follower bus with LeRobot (ping only; nothing is written)."""
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    motors = {n: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, n in enumerate(LEROBOT_MOTOR_ORDER)}
    bus = FeetechMotorsBus(port=port, motors=motors)
    bus.connect()
    return bus


def load_calibration(robot_id: str | None) -> dict | None:
    if not robot_id:
        return None
    path = CALIBRATION_DIR / f"{robot_id}.json"
    return json.loads(path.read_text()) if path.exists() else None


class Rig:
    """Fixed-rate read / write loop over the six SO-101 servos, with logging, limits and prompts.

    Args:
        bus: a connected LeRobot ``FeetechMotorsBus`` or a :class:`~.simbus.SimBus`.
        out_dir: where :meth:`save` writes runs.
        hz: logging / command rate (LeRobot's control loop runs at 30 Hz).
        calibration: LeRobot calibration dict (only for printing degrees).
    """

    def __init__(self, bus, out_dir: str | Path, hz: float = 30.0, calibration: dict | None = None,
                 limits: Limits | None = None, port: str = ""):  # fmt: skip
        self.bus = bus
        self.sim = hasattr(bus, "advance")
        self.names = list(LEROBOT_MOTOR_ORDER)
        self.hz = hz
        self.out_dir = Path(out_dir)
        self.calibration = calibration
        self.limits = limits or Limits()
        self.port = port
        self.config = self.read_config()
        overload = self.config["Overload_Torque"] * 10  # % -> Present_Load counts
        self.overload_load = np.minimum(overload, self.config["Max_Torque_Limit"]).astype(float)
        self.goal = self.read()["pos"].astype(float)
        self._over_t = np.zeros(len(self.names))
        self._low_v_t = 0.0
        self.meta: dict = {}  # experiments put their settings here as they go, so an interrupted run keeps them
        self._clear_log()

    # --- registers ---

    def index(self, joint: str) -> int:
        if joint not in self.names:
            raise ValueError(f"unknown joint {joint!r}; one of {self.names}")
        return self.names.index(joint)

    def read_config(self) -> dict[str, np.ndarray]:
        cfg = {}
        for reg in CONFIG_REGISTERS:
            vals = self.bus.sync_read(reg, self.names, normalize=False)
            cfg[reg] = np.array([vals[n] for n in self.names])
        for reg in ID_REGISTERS:
            cfg[reg] = np.array([self.bus.read(reg, n, normalize=False) for n in self.names])
        return cfg

    def now(self) -> float:
        return self.bus.t if self.sim else time.monotonic()

    def sleep_until(self, t: float) -> None:
        if self.sim:
            if t > self.bus.t:
                self.bus.advance(t - self.bus.t)
            return
        while (left := t - time.monotonic()) > 0:
            time.sleep(left)

    def read(self) -> dict:
        t0 = time.perf_counter()
        s = {"t": self.now()}
        for key, reg in LOG_REGISTERS.items():
            vals = self.bus.sync_read(reg, self.names, normalize=False)
            s[key] = np.array([vals[n] for n in self.names], dtype=np.int64)
        s["read_ms"] = (time.perf_counter() - t0) * 1e3
        return s

    def set_goal(self, goal) -> None:
        lo, hi = self.config["Min_Position_Limit"], self.config["Max_Position_Limit"]
        self.goal = np.clip(np.asarray(goal, dtype=float), lo, hi)
        g = np.round(self.goal).astype(int)
        self.bus.sync_write("Goal_Position", {n: int(g[i]) for i, n in enumerate(self.names)}, normalize=False)

    def set_speed(self, joint: int, counts_per_s: float) -> None:
        """Goal_Velocity (SRAM, volatile): the firmware moves its internal target at this speed; 0 = no limit."""
        self.bus.write("Goal_Velocity", self.names[joint], int(round(counts_per_s)), normalize=False)

    def hold(self) -> dict:
        """Goal = present position on every joint, then torque on (no jump)."""
        s = self.read()
        self.set_goal(s["pos"])
        self.bus.enable_torque()
        return s

    def freeze(self) -> None:
        """Goal = present position (used after a limit or an error)."""
        self._over_t[:] = 0.0
        self._low_v_t = 0.0
        try:
            self.set_goal(self.read()["pos"])
        except Exception as e:  # noqa: BLE001 - best effort on the way out
            print(f"[rig] could not freeze the arm: {e}")

    def release(self) -> None:
        """Torque off, after the operator confirms they are supporting the arm."""
        if not self.sim:
            ans = input("\n>>> Support the arm with your hand, then press Enter to switch torque OFF "
                        "(type k + Enter to keep it holding): ").strip().lower()  # fmt: skip
            if ans == "k":
                print("[rig] torque left ON. Run the release command or power-cycle when done.")
                return
        self.bus.disable_torque()

    def deg(self, counts: np.ndarray) -> np.ndarray:
        """LeRobot ``use_degrees`` value of raw counts (needs the calibration file)."""
        if not self.calibration:
            return np.full(len(self.names), np.nan)
        c = self.calibration
        mid = np.array([(c[n]["range_min"] + c[n]["range_max"]) / 2 for n in self.names])
        return (np.asarray(counts) - mid) * 360 / 4095

    # --- loop ---

    def _clear_log(self) -> None:
        self._log = {k: [] for k in ("t", "tag", "read_ms", "goal", *LOG_REGISTERS)}
        self._tags: list[str] = []

    def _tag_id(self, tag: str) -> int:
        if tag not in self._tags:
            self._tags.append(tag)
        return self._tags.index(tag)

    def run(self, duration: float, goal=None, tag: str = "", stop_when=None) -> dict:
        """Read / log / command at ``hz`` for ``duration`` seconds.

        ``goal``: None (keep), an array of 6 counts, or ``f(t, sample) -> array`` (``t`` from the start of this call).
        ``stop_when(sample) -> bool`` ends the run early. Returns the last sample.
        """
        tid = self._tag_id(tag)
        n = max(1, round(duration * self.hz))
        t_start = self.now()
        s = None
        for i in range(n):
            self.sleep_until(t_start + i / self.hz)
            s = self.read()
            self._log["t"].append(s["t"])
            self._log["tag"].append(tid)
            self._log["read_ms"].append(s["read_ms"])
            self._log["goal"].append(self.goal.copy())  # the goal in effect while this sample was taken
            for k in LOG_REGISTERS:
                self._log[k].append(s[k])
            self._check(s)
            g = goal(s["t"] - t_start, s) if callable(goal) else goal
            if g is not None:
                self.set_goal(g)
            if stop_when is not None and stop_when(s):
                break
        return s

    def ramp(self, joint: int, target: float, speed_cps: float, tag: str = "ramp") -> dict:
        """Move one joint's goal linearly to ``target`` counts at ``speed_cps``."""
        start = self.goal.copy()
        dist = target - start[joint]
        dur = abs(dist) / speed_cps

        def g(t, s):
            out = self.goal.copy()
            out[joint] = start[joint] + dist * min(1.0, t / dur if dur > 0 else 1.0)
            return out

        s = self.run(dur + 1 / self.hz, g, tag)
        return self.run(0.3, None, tag) if s is not None else s

    def recent(self, key: str, joint: int, seconds: float) -> np.ndarray:
        n = max(1, round(seconds * self.hz))
        return np.array([row[joint] for row in self._log[key][-n:]], dtype=float)

    def recent_err(self, joint: int, seconds: float) -> np.ndarray:
        return self.recent("goal", joint, seconds) - self.recent("pos", joint, seconds)

    def _check(self, s: dict) -> None:
        lim = self.limits
        over = np.abs(s["load"]) > lim.load_frac * self.overload_load
        self._over_t = np.where(over, self._over_t + 1 / self.hz, 0.0)
        # Supply: the median servo, sustained. Single servos (seen: gripper 3.8 V, wrist 4.3 V for one sample while
        # the shoulder read 5.3 V) report short dips that are not the supply.
        self._low_v_t = self._low_v_t + 1 / self.hz if np.median(s["volt"]) * 0.1 < lim.min_volt else 0.0
        msg = None
        if (self._over_t >= lim.load_time_s).any():
            j = int(np.argmax(self._over_t))
            msg = f"{self.names[j]} Present_Load {s['load'][j]} above {lim.load_frac:.0%} of its overload threshold"
        elif s["temp"].max() > lim.max_temp_c:
            msg = f"{self.names[int(np.argmax(s['temp']))]} at {s['temp'].max()} C"
        elif self._low_v_t >= lim.volt_time_s:
            msg = f"supply sagged to {np.median(s['volt']) * 0.1:.1f} V"
        if msg:
            self.freeze()
            raise SafetyStop(msg)

    # --- operator ---

    def instruct(self, text: str, sim=None) -> None:
        """Print set-up instructions and wait for Enter (``sim(bus)`` sets up the simulated plant instead)."""
        print("\n" + "-" * 78 + "\n" + text.strip() + "\n" + "-" * 78)
        if self.sim:
            if sim is not None:
                sim(self.bus)
            return
        if input(">>> Press Enter when ready (q + Enter aborts): ").strip().lower() == "q":
            raise Abort("aborted by operator")

    def ask_yes(self, question: str, sim: bool = True) -> bool:
        if self.sim:
            return sim
        while True:
            a = input(f">>> {question} [y/n]: ").strip().lower()
            if a in ("y", "n"):
                return a == "y"

    def ask_number(self, prompt: str, sim=None, empty: float | None = None) -> float | None:
        """A number typed by the operator; None if they type q; ``empty`` if they just press Enter."""
        if self.sim:
            return float(sim(self.bus))
        while True:
            a = input(f">>> {prompt}: ").strip().lower()
            if a == "q":
                return None
            if not a and empty is not None:
                return empty
            try:
                return float(a)
            except ValueError:
                print("    type a number, or q")

    def sim_apply(self, fn) -> None:
        if self.sim:
            fn(self.bus)

    # --- output ---

    def save(self, name: str, meta: dict) -> Path:
        """Write the log since the last save as ``<out_dir>/<name>_<HHMMSS>.npz`` + ``.json``; clears the log."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now().strftime("%H%M%S") if not self.sim else f"sim{len(list(self.out_dir.glob('*.json'))):03d}"
        path = self.out_dir / f"{name}_{stamp}"
        arrays = {k: np.asarray(v) for k, v in self._log.items()}
        np.savez_compressed(path.with_suffix(".npz"), **arrays)
        info = {
            "experiment": name, "meta": meta, "tags": self._tags, "joints": self.names, "hz": self.hz,
            "simulated": self.sim, "port": self.port, "limits": asdict(self.limits),
            "config": {k: v.tolist() for k, v in self.config.items()},
            "calibration": self.calibration, "saved": dt.datetime.now().isoformat(timespec="seconds"),
        }  # fmt: skip
        path.with_suffix(".json").write_text(json.dumps(info, indent=1, default=_json_default))
        self._clear_log()
        print(f"[rig] saved {path.with_suffix('.npz')}")
        return path


def _json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))

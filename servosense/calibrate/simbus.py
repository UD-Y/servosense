"""A simulated SO-101 Feetech bus for dry runs and tests of the calibration experiments (no hardware).

Six independent 1-DOF joints, each driven by :class:`~servosense.servo.STS3215Model` and integrated with
:func:`~servosense.sim1d.joint_step`, read and written through the subset of LeRobot's ``FeetechMotorsBus`` API the
:class:`~servosense.calibrate.rig.Rig` uses (raw counts, ``normalize=False``). The plant has what the experiments
need: constant gravity torques, an optional hanging mass, padded hard stops, a kitchen scale under the gripper tip
(coupled to the elbow) and hand pushes. Joints with torque off are frozen (the operator holds the arm).

The "true" servo differs from the package default on purpose (:data:`SIM_TRUTH`: 5.3 V supply, error_gain 0.24,
1.6 % start-up duty), so the tests check that the fit recovers it rather than the prior.
"""

from __future__ import annotations

import dataclasses
import math

import torch

from .. import registers
from ..params import LEROBOT_MOTOR_ORDER, STS3215_7V4, so101_follower
from ..servo import STS3215Model
from ..sim1d import joint_step

G = 9.81
RAD_PER_COUNT = 2 * math.pi / 4096
CENTER = 2048

SIM_TRUTH = dataclasses.replace(
    STS3215_7V4, vin=5.3, error_gain=0.24, min_startup_duty=0.016, min_delay=1, max_delay=1
)
"""The servo the simulated arm is built from (all six joints; the gripper gets LeRobot's limits on top)."""

# Register values of a LeRobot-configured SO-101 follower (read from the real arm, 24 Oct 2026).
_CONFIG = {
    "P_Coefficient": 16, "D_Coefficient": 32, "I_Coefficient": 0, "Max_Torque_Limit": 1000, "Torque_Limit": 1000,
    "Protection_Current": 500, "Protective_Torque": 20, "Protection_Time": 200, "Overload_Torque": 80,
    "Over_Current_Protection_Time": 200, "Minimum_Startup_Force": 16, "CW_Dead_Zone": 1, "CCW_Dead_Zone": 1,
    "Min_Position_Limit": 0, "Max_Position_Limit": 4095, "Homing_Offset": 0, "Operating_Mode": 0,
    "Max_Voltage_Limit": 80, "Min_Voltage_Limit": 40, "Max_Temperature_Limit": 70, "Acceleration": 254,
    "Firmware_Major_Version": 3, "Firmware_Minor_Version": 10, "Model_Number": 777, "Phase": 12,
}  # fmt: skip
_GRIPPER_CONFIG = {"Max_Torque_Limit": 500, "Torque_Limit": 500, "Protection_Current": 250, "Overload_Torque": 25}


class SimBus:
    """Simulated ``FeetechMotorsBus`` (raw counts). Advance time with :meth:`advance`."""

    phys_dt = 1 / 240

    def __init__(self, truth=SIM_TRUTH, seed: int = 0, noise_counts: int = 1, supply_ohm: float = 0.08):
        self.motors = {name: i + 1 for i, name in enumerate(LEROBOT_MOTOR_ORDER)}
        self.names = list(LEROBOT_MOTOR_ORDER)
        self.truth = so101_follower(truth)
        self.model = STS3215Model(self.truth, 1, self.phys_dt, friction_mode="physx_joint")
        self.p = self.model.p
        self.gen = torch.Generator().manual_seed(seed)
        self.noise = noise_counts
        self.supply_ohm = supply_ohm  # supply + wiring resistance: the bus voltage sags with total current
        n = len(self.names)
        start = torch.tensor([[2048, 1400, 2900, 2600, 2048, 1500]], dtype=torch.float32)
        self.q = (start - CENTER) * RAD_PER_COUNT
        self.qd = torch.zeros(1, n)
        self.goal = self.q.clone()
        self.on = torch.zeros(1, n, dtype=torch.bool)
        self.J = torch.tensor([[0.04, 0.08, 0.04, 0.025, 0.022, 0.022]])  # armature + link inertia [kg.m^2]
        # Gravity pulls shoulder_lift / elbow_flex / wrist_flex toward negative counts ("up" = positive).
        self.gravity = torch.tensor([[0.0, 0.55, 0.30, 0.05, 0.0, 0.0]])
        self.extra = torch.zeros(1, n)  # hanging mass torque on top of gravity [N.m]
        self.push = torch.zeros(1, n)  # operator's hand [N.m]
        self.stops: list[tuple[int, float, int, float]] = []  # (joint, q_stop, side, k [N.m/rad])
        self.scale: dict | None = None
        self._vin0 = self.p["vin"].clone()
        self._ext_prev = torch.zeros(1, n)
        self._duty = torch.zeros(1, n)
        self._current = torch.zeros(1, n)
        self.t = 0.0
        self.is_connected = True

    # --- plant set-up (called from the experiments' ``sim=`` hooks) ---

    def index(self, name: str) -> int:
        return self.names.index(name)

    def add_stop(self, joint: int, gap_counts: float = 40, side: int = 1, k: float = 150.0) -> None:
        """A padded hard stop ``gap_counts`` from the current position on ``side`` (+1: blocks increasing counts)."""
        self.stops.append((joint, float(self.q[0, joint]) + side * gap_counts * RAD_PER_COUNT, side, k))

    def set_extra_torque(self, joint: int, torque: float) -> None:
        self.extra.zero_()
        self.extra[0, joint] = torque

    def add_scale(self, joint: int, gap_counts: float = 20, lever: float = 0.25, k_tip: float = 2.0e4,
                  elbow_lever: float = 0.12) -> None:  # fmt: skip
        """Kitchen scale under the tip: blocks ``joint`` moving down (negative counts), force read in grams."""
        q0 = float(self.q[0, joint]) - gap_counts * RAD_PER_COUNT
        self.scale = {"joint": joint, "q": q0, "lever": lever, "k": k_tip, "elbow_lever": elbow_lever, "F": 0.0}

    def scale_grams(self) -> float:
        return round(self.scale["F"] / G * 1000) if self.scale else 0.0

    def set_push(self, direction: str | None, torque: float = 0.3) -> None:
        self.push.zero_()
        axis = {"up": (1, 1), "down": (1, -1), "left": (0, 1), "right": (0, -1)}
        if direction:
            j, s = axis[direction]
            self.push[0, j] = s * torque

    # --- physics ---

    def _external(self) -> torch.Tensor:
        ext = -(self.gravity + self.extra) + self.push
        for j, q_stop, side, k in self.stops:
            pen = max(0.0, side * (float(self.q[0, j]) - q_stop))
            ext[0, j] -= side * (k * pen + (2.0 * float(self.qd[0, j]) * side if pen > 0 else 0.0))
        if self.scale:
            s = self.scale
            j = s["joint"]
            pen = max(0.0, s["q"] - float(self.q[0, j])) * s["lever"]  # tip below the pan [m]
            s["F"] = s["k"] * pen
            ext[0, j] += s["F"] * s["lever"]
            ext[0, self.index("elbow_flex")] += s["F"] * s["elbow_lever"]
        return ext

    def _bus_volts(self) -> torch.Tensor:
        return self._vin0 - self.supply_ohm * self._current.abs().sum()

    def _step(self) -> None:
        self.p["vin"] = self._bus_volts()  # the motors run on the sagged supply the registers report
        ext = self._external()
        out = self.model.step(self.goal, self.q, self.qd, self._ext_prev)
        tau = torch.where(self.on, out["tau"], torch.zeros_like(out["tau"]))
        q, qd = joint_step(self.q, self.qd, tau + ext, self.J, self.phys_dt, out["friction_budget"],
                           self.p["friction_viscous"])  # fmt: skip
        self.q = torch.where(self.on, q, self.q)
        self.qd = torch.where(self.on, qd, torch.zeros_like(qd))
        self.model._q_int = torch.where(self.on, self.model._q_int, self.q)  # firmware target follows when off
        self._ext_prev = ext
        self._duty = torch.where(self.on, out["duty"], torch.zeros_like(out["duty"]))
        self._current = torch.where(self.on, out["current"], torch.zeros_like(out["current"]))

    def advance(self, dt: float) -> None:
        for _ in range(int(dt / self.phys_dt + 1e-6)):
            self._step()
            self.t += self.phys_dt

    # --- FeetechMotorsBus subset ---

    def connect(self, handshake: bool = True) -> None:
        self.is_connected = True

    def disconnect(self, disable_torque: bool = True) -> None:
        if disable_torque:
            self.on[:] = False
        self.is_connected = False

    def _ids(self, motors) -> list[int]:
        if motors is None:
            return list(range(len(self.names)))
        motors = [motors] if isinstance(motors, str) else motors
        return [self.index(m) for m in motors]

    def enable_torque(self, motors=None, num_retry: int = 0) -> None:
        for j in self._ids(motors):
            self.on[0, j] = True

    def disable_torque(self, motors=None, num_retry: int = 0) -> None:
        for j in self._ids(motors):
            self.on[0, j] = False

    def _noisy(self, x: torch.Tensor) -> torch.Tensor:
        if self.noise <= 0:
            return x
        return x + torch.randint(-self.noise, self.noise + 1, x.shape, generator=self.gen)

    def _register(self, name: str) -> torch.Tensor:
        if name == "Present_Position":
            return torch.round(self.q / RAD_PER_COUNT + CENTER).clamp(0, 4095).long()
        if name == "Present_Velocity":
            return torch.round(self.qd / RAD_PER_COUNT).long()
        if name == "Present_Load":
            return self._noisy(registers.present_load(self._duty)).clamp(-1000, 1000)
        if name == "Present_Current":
            return self._noisy(registers.present_current(self._current)).clamp(min=0)
        if name == "Present_Voltage":
            return torch.round(self._bus_volts() * 10).long()
        if name == "Present_Temperature":
            return torch.full((1, 6), 30)
        if name == "Goal_Position":
            return torch.round(self.goal / RAD_PER_COUNT + CENTER).long()
        if name == "Torque_Enable":
            return self.on.long()
        if name in _CONFIG:
            vals = [(_GRIPPER_CONFIG if n == "gripper" else {}).get(name, _CONFIG[name]) for n in self.names]
            return torch.tensor([vals])
        raise KeyError(f"SimBus has no register {name!r}")

    def sync_read(self, data_name: str, motors=None, *, normalize: bool = True, num_retry: int = 0) -> dict:
        assert not normalize, "the calibration rig reads raw counts"
        row = self._register(data_name)[0]
        return {self.names[j]: int(row[j]) for j in self._ids(motors)}

    def read(self, data_name: str, motor: str, *, normalize: bool = True, num_retry: int = 0) -> int:
        return self.sync_read(data_name, [motor], normalize=False)[motor]

    def sync_write(self, data_name: str, values: dict, *, normalize: bool = True, num_retry: int = 0) -> None:
        assert not normalize, "the calibration rig writes raw counts"
        for name, v in values.items():
            j = self.index(name)
            if data_name == "Goal_Position":
                self.goal[0, j] = (int(v) - CENTER) * RAD_PER_COUNT
            elif data_name == "Goal_Velocity":  # firmware profile speed [counts/s]; 0 = the servo's own maximum
                self.p["max_velocity"][0, j] = int(v) * RAD_PER_COUNT if v else self.truth[name].max_velocity
            else:
                raise KeyError(f"SimBus cannot write {data_name!r}")

    def write(self, data_name: str, motor: str, value: int, *, normalize: bool = True, num_retry: int = 0) -> None:
        self.sync_write(data_name, {motor: value}, normalize=normalize)


__all__ = ["SIM_TRUTH", "SimBus"]

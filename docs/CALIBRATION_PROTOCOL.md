# Hardware validation run-book (real SO-101)

servosense predicts what a Feetech STS3215 reports in `Present_Load` and `Present_Current`. Its default parameters
come from Rhoban BAM's identification of one STS3215 at Feetech's default gain (P = 32) and from the datasheet
([DERIVATION.md](DERIVATION.md)). This run-book measures what only a real arm can tell, using the arm's own registers
through LeRobot, a kitchen scale and a few household items. It takes about an hour. The scripts are in
`servosense.calibrate`; the fit writes a report that sets the measured value next to each servosense prediction.

**Status:** scripts verified end to end on a simulated arm (`tests/test_calibrate.py`: the fit recovers the hidden
parameters of the simulated servo) and `inventory` run on a real SO-101 follower (24 Oct 2026). The other experiments
have not yet run on hardware.

## What the arm already told us (inventory, 24 Oct 2026)

- **Supply 5.3-5.4 V, not 7.4 V.** `Present_Voltage` reads 53-54 on every servo; `Max_Voltage_Limit` = 80 marks the
  7.4 V STS3215 (model 777, firmware 3.10). At 5.3 V the stall torque is ~0.72x the 7.4 V value and each newton of
  contact gives ~1.4x more Present_Load counts. The measured preset uses the measured voltage.
- `Minimum_Startup_Force` = 16 on all servos (servosense assumed 0); the stall test measures its effect.
- LeRobot gains as expected: P = 16, I = 0, D = 32. Gripper: Max_Torque_Limit 500, Overload_Torque 25 %.
- One read of six registers on all six servos takes 6 ms: 30 Hz logging has plenty of margin.

## Items to prepare

| # | Item | Used in | Notes |
|---|---|---|---|
| 1 | SO-101 **follower** with its usual power supply, USB to the laptop | all | The leader arm is not needed. |
| 2 | Kitchen scale, **1 g resolution or better**, >= 1 kg capacity | masses, press | Check it does not auto-switch-off within ~3 min and does not "auto-zero" slowly applied loads (press a finger slowly: the reading must follow). |
| 3 | A rigid block 1-3 cm wide (wooden block, hard plastic part, thick rubber eraser) | stall (gripper) | Not cardboard or foam alone: too soft. A layer of tape on it is fine. |
| 4 | A heavy stack of books (>= 2 kg) or a clamp + wooden block | stall (shoulder_pan) | The arm pushes sideways into it with ~5 N; it must not slide. |
| 5 | Two masses of about **100 g and 200 g**, weighed on the scale to 1 g | lift/lower | Zip bags of coins or washers, or small water bottles. **Tape them to the forearm** rather than hanging them: a hanging mass swings at the turnarounds. |
| 6 | Tape (masking or electrical) | lift/lower, press | |
| 7 | Ruler or tape measure, mm marks | lift/lower, press | For lever arms (horizontal distance from a joint axis to a point). |
| 8 | Phone with a spirit-level / inclinometer app | lift/lower, pose | To set the forearm horizontal. |
| 9 | A coin or small hard pad | press | Put on the scale pan so the gripper tip presses on something hard. |
| 10 | Clear table area of ~60 cm around the arm; a few books to raise the scale if needed | press | |
| 11 | Pen and paper (or a phone note) | lift/lower, press | Record masses and lever arms before each run. |

## Before you start

```bash
conda activate lerobot                      # the env with lerobot; servosense is installed in it (pip install -e)
cd ~/work/servosense
export SERVOSENSE_PORT=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B61033760-if00   # the FOLLOWER
python -m servosense.calibrate inventory    # read-only: checks the connection and settings
```

Runs are saved to `results/hw/<today>/` (one `.npz` + `.json` per run). Repeat any experiment as often as you like:
every run in the folder is used by the fit, and the report lists runs by file name.

**Safety rules built into the scripts**

- The arm holds its current pose when torque switches on (goal = present position): no jump.
- Each run stops itself (and freezes the arm in place) if any servo stays above 90 % of its overload threshold for
  1 s, goes above 55 C, or the supply drops below 4.2 V. The stall and press tests stop well before that (70 %).
  The servo's own overload protection (100 % for 2 s) never latches.
- **Ctrl-C** at any time freezes the arm where it is. At the end of each run the script asks you to support the arm
  before it switches torque off (type `k` to leave it holding).
- Hard stop: unplug the power supply.
- Keep fingers out of the gripper jaws and out of the arm's swing.

## The experiments (run in this order)

### 1. Noise and sign check (2 min)

```bash
python -m servosense.calibrate noise
```

*Measures:* the real read rate, the noise of Present_Load / Present_Current at rest (servosense assumes +-1 count),
and which way Present_Load moves when a force pushes the gripper.
*Setup:* arm in a relaxed pose in free space, nothing touching it.
*What happens:* torque on, 10 s still (hands off). Then the screen says PUSH UP / DOWN / LEFT / RIGHT: push the
gripper tip with one finger, lightly (about 1-2 N, like pressing a light switch), for the 4 s countdown, then let go.

### 2. Stall staircase (firmware gain, start-up duty, dead zone, sign, resistance): 3-5 min per joint

```bash
python -m servosense.calibrate stall --joint gripper
python -m servosense.calibrate stall --joint shoulder_pan
```

*Measures:* how much duty the firmware's P loop outputs per count of position error at LeRobot's P = 16
(`error_gain`, the biggest unknown: the sim randomizes it x[0.5, 2]), the start-up duty (`Minimum_Startup_Force`),
the dead zone, the direction convention of Present_Load's sign bit, and the motor resistance (current vs voltage x duty).
Physics: at a stall the joint does not move, so Present_Load is the P loop output alone.

*Setup, gripper:* open the gripper partly (a jaw gap a bit wider than the block, e.g. by hand with torque off or in
teleop), put the block between the jaws, keep fingers away.
*Setup, shoulder_pan:* fold the arm so the gripper is low, put the book stack (or clamped block) 2-4 cm to one side of
the forearm/wrist so the pan joint meets it after a few degrees. Gravity does not load this joint, so its dead zone
is visible.
*What happens:* the joint first jogs ~4 deg and asks "did it move toward the block?" (answer y/n: this sets the
direction). It then moves slowly (3 deg/s) until it touches, and pushes in small steps (1 s each, with 1 s rests).
The last step is about 56 % duty on body joints, 17 % on the gripper. Each step prints its error and Present_Load.

*Optional:* `--joint elbow_flex` against a block under the forearm gives a third gain value (dead zone not visible:
gravity pre-loads it).

### 3. Lift / lower under a mass (gearbox friction asymmetry): 3 runs, ~2 min each + set-up

Measure first: the **horizontal distance from the elbow_flex axis to the center of the taped mass**, in metres.

```bash
python -m servosense.calibrate liftlower --mass-g 0
python -m servosense.calibrate liftlower --mass-g 101 --lever-m 0.150    # your weighed mass and measured lever
python -m servosense.calibrate liftlower --mass-g 203 --lever-m 0.150
```

*Measures:* the core claim of servosense. Lifting, the motor drives the load through the gearbox; lowering, the load
back-drives it. The gearbox friction grows with the load (BAM model m5), so Present_Load changes less per newton
when the load drives (predicted ratio ~0.40 near rest, ~0.57 at speed). Fits `load_friction_external`, its near-rest
(Stribeck) part, `friction_base`, and a torque scale that checks kt, R and the supply voltage together (1.0 = right).
*Setup:* upper arm about vertical, **forearm horizontal** (phone level on the forearm), wrist straight. Use the
**same pose for all three runs** (mark it, or note the inventory-style counts the script prints). Tape the mass on
top of the forearm at the measured distance.
*What happens:* the elbow sweeps +-15 deg around the pose: about 16 s at 5 deg/s, then 16 s at 30 deg/s. The
firmware generates the constant-speed motion (Goal_Velocity, reset afterwards).

### 4. Press on the scale (contact signal in newtons): ~10 min

Measure first: the horizontal distance from the **shoulder_lift axis** to the gripper tip (contact point), and from
the **elbow_flex axis** to the tip.

```bash
python -m servosense.calibrate press --lever-m 0.24 --elbow-lever-m 0.11
```

*Measures:* Present_Load counts per newton at the gripper tip on shoulder_lift and elbow_flex, the noise floor at
0 N, the smallest detectable force, and the stiction band (press vs release at the same goal). This is the sim-to-real
check of the signal latchbench's telemetry controller uses; servosense predicts a slope between the two friction
bounds the report prints (sim SO-101 at 7.4 V: 55-90 counts/N).
*Setup:* scale on the table (raise it on books if needed), tared, coin on the pan. Close the gripper. Pose the arm so
the gripper points down with its tip **just above** the coin (0-5 mm).
*What happens:* torque on; the arm sags a little, then lifts ~2 cm clear. It lowers shoulder_lift in steps; after
each step it waits 1 s and asks for the scale reading. **Type the grams and press Enter** (Enter alone = 0 g;
`q` = stop pressing). It stops at 5 N (~510 g), then steps back up through the same positions, asking again.
About 25-35 readings.

### 5. Reference poses (sim / real joint zeros): 3 min

```bash
python -m servosense.calibrate pose
```

*Measures:* raw counts at poses you set by hand (torque off: support the arm). Suggested labels: `calib_middle` (the
lerobot-calibrate middle pose), `forearm_level` (the lift/lower pose), `arm_straight` (whole arm stretched forward
horizontally). `isaaclab_so101.mapping` currently maps real to sim by stretching the calibration range onto the USD
joint limits; these poses let us replace that with measured offsets.

### 6. Fit and report (1 min)

```bash
python -m servosense.calibrate fit results/hw/$(date +%F)
```

Writes `report.md` (measured vs predicted, per experiment), `measured_params.json`, `fit.json` and figures
(`pip install matplotlib` in the env for figures) into the same folder. The report ends with the measured preset:

```python
MEASURED = dataclasses.replace(STS3215_7V4, vin=..., error_gain=..., ...)
params = so101_follower(MEASURED)
```

Then narrow `RandomizationRanges` around the measured values and rerun `pytest -q` and `python examples/push_wall.py`.
Commit the raw runs with the report so every number can be audited.

## Dry run without hardware

```bash
python -m servosense.calibrate --sim all --out /tmp/hw_sim
```

Runs every experiment on `SimBus` (six 1-DOF joints driven by `STS3215Model`, with a 5.3 V supply, error_gain 0.24
and 1.6 % start-up duty hidden in it) and fits them. Use it to see what each prompt and report looks like.

## Notes on the method

- Positions are raw encoder counts; the firmware's P loop works on `Goal_Position - Present_Position` in counts.
- At 5 deg/s the BAM Stribeck term is fully on (its velocity scale is 0.37 rad/s = 21 deg/s, exponent 10); at
  30 deg/s it is off. The two speeds separate `load_friction_external` from its near-rest part.
- Sweeps are profiled by the firmware (Goal_Velocity), not by a 30 Hz goal staircase: with a staircase the duty
  ripples at the command rate and reads at a fixed phase of the ripple bias Present_Load (found on the simulated arm:
  -0.05 on mu_e at 30 deg/s).
- Motor torque is computed from the registers as `kt (V duty - kt w) / R`. The lift/lower torque scale absorbs any
  error in kt / R; the stall test measures R independently.

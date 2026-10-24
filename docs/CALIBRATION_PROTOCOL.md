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
| 5 | *Optional:* two masses of about **100 g and 200 g**, weighed to 1 g | lift/lower | Not needed: lift/lower works without them. They improve the friction fit. Bags of coins or small water bottles, **taped** to the forearm (a hanging mass swings). |
| 6 | Tape (masking or electrical) | lift/lower, press | |
| 7 | Ruler or tape measure, mm marks | press | Two distances along the table, asked at the end of the press test. |
| 8 | Phone with a spirit-level app | lift/lower, pose | To set the forearm level. |
| 9 | A coin or small hard pad | press | Put on the scale pan so the gripper tip presses on something hard. |
| 10 | Clear table area of ~60 cm around the arm; a few books to raise the scale if needed | press | |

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

### 3. Lift / lower (gearbox friction asymmetry): ~2 min, no weights needed

```bash
python -m servosense.calibrate liftlower
```

*Measures:* the core claim of servosense. Lifting, the motor drives the load through the gearbox; lowering, the load
back-drives it. The gearbox friction grows with the load (BAM model m5), so Present_Load changes less per newton
when the load drives (predicted ratio ~0.40 near rest, ~0.57 at speed).
*Setup:* upper arm pointing up, **forearm forward and level** (phone level on the forearm), wrist straight. The
screen walks you through it.
*What happens:* the elbow sweeps +-15 deg around the pose: about 16 s at 5 deg/s, then 16 s at 30 deg/s. The
firmware generates the constant-speed motion (Goal_Velocity, reset afterwards). Nothing to type.

*With no weights* (one run, the arm's own forearm as the load) the fit estimates `load_friction_external` and its
near-rest part, taking the smaller `friction_base` from the prior (checked on the simulated arm: 0.385 vs 0.390 and
0.229 vs 0.241). *With weights* (optional, better): add runs with ~100 g and ~200 g taped on the forearm, same pose,
`liftlower --mass-g 101 --lever-m 0.150` (weighed mass; horizontal distance from the elbow motor's centre to the
mass). Two or more masses fit `friction_base` and a torque scale (checks kt, R and the supply voltage) as well.

### 4. Press on the scale (contact signal in newtons): ~10 min

```bash
python -m servosense.calibrate press
```

*Measures:* Present_Load counts per newton at the gripper tip on shoulder_lift and elbow_flex, the noise floor at
0 N, the smallest detectable force, and the stiction band (press vs release at the same goal). This is the sim-to-real
check of the signal latchbench's telemetry controller uses; servosense predicts a slope between two friction bounds
that the report prints (sim SO-101 at 7.4 V: 55-90 counts/N).
*What happens (the screen says all of this step by step):* with the motors off, you put the tared scale with a coin
on it in front of the arm, close the gripper and hold the arm so the gripper points down just above the coin, then
press Enter. The motors hold the arm, it lifts ~2 cm and then comes down in small steps. After each step type the
grams the scale shows and press Enter (just Enter = 0; `q` = stop pressing). It stops at about 510 g, goes back up
in the same steps asking again (about 30 readings), and at the end asks for two distances in cm, measured along the
table from the centre of the shoulder motor (motor 2) and of the elbow motor (motor 3) to the gripper tip (Enter to
skip; they are only needed for the predicted slope).

### 5. Reference poses (sim / real joint zeros): 3 min

```bash
python -m servosense.calibrate pose
```

*Measures:* raw counts at three poses you set by hand with the motors off (the screen asks for them one by one; `s`
skips one): the lerobot-calibrate **middle** pose, the folded **rest** pose (parts against their stops, so it repeats
exactly), and the arm **straight** forward and level. `isaaclab_so101.mapping` currently maps real to sim by stretching
the calibration range onto the USD joint limits; these poses let us replace that with measured offsets.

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
python -m servosense.calibrate all --sim --out /tmp/hw_sim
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

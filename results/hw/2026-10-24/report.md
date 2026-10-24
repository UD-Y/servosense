# servosense hardware validation

Runs: `results/hw/2026-10-24`. Prior: `STS3215_7V4` with `vin` = measured 5.30 V. 'Predicted' = what servosense says before seeing this arm.

## Inventory

Idle supply 5.40 V.
- ok: model_number_777 (STS3215)
- ok: operating_mode_position
- ok: lerobot_gains_P16_I0_D32
- ok: 7.4V_servo (Max_Voltage_Limit <= 90)
- note: supply reads 5.4 V, not 7.4 V: set vin=5.4 in the measured preset
- note: Minimum_Startup_Force = [16, 16, 16, 16, 16, 16] (servosense default assumes 0)

## Bus rate and noise (holding still), `noise_194040`

Read rate 30.0 Hz (p95 period 33.3 ms); one 6-register read 5.3 ms median, 5.3 ms p95. servosense models +-1 count uniform noise (std 0.82).

| joint | Present_Load mean | std | Present_Current mean | std | push up: dLoad | push down: dLoad | push left: dLoad | push right: dLoad |
|---|---|---|---|---|---|---|---|---|
| shoulder_pan | -24.8 | 13.08 | 0.3 | 0.46 | -7 | -10 | -45 | +127 |
| shoulder_lift | 50.9 | 10.51 | 1.2 | 0.62 | +5 | +119 | +117 | +118 |
| elbow_flex | 15.7 | 8.20 | 0.1 | 0.22 | +4 | +68 | +77 | +87 |
| wrist_flex | 0.0 | 0.00 | 0.0 | 0.06 | +0 | -3 | -8 | +3 |
| wrist_roll | 0.0 | 0.00 | 0.0 | 0.00 | +0 | +0 | +13 | +34 |
| gripper | 0.0 | 0.00 | 0.0 | 0.06 | +0 | +0 | +0 | +0 |

## Stall staircase (firmware P loop, sign, resistance)

| run | load/count (pred 4.71) | error_gain (prior 0.192) | start-up duty | dead zone | R [ohm] (prior 2.75) | Present_Current law (rms linear / duty^2, mA) | load sign = servosense | fit rms |
|---|---|---|---|---|---|---|---|---|
| partial_stall_194547 | 4.00 | 0.163 | 0.0120 | n/a | 6.09 | duty^2 (supply side) (19.8 / 4.6) | **NO, flip** | 0.0 |
| partial_stall_203753 | 3.99 | 0.163 | 0.0122 | 1.0 | 13.55 | duty^2 (supply side) (2.4 / 0.8) | **NO, flip** | 0.2 |

## Lift / lower (gearbox friction, push vs back-drive)

| speed | w [rad/s] | mu_e fit | mu_e pred | ratio lower/lift fit | ratio pred | torque scale | friction_base | load/N.m lift | load/N.m lower |
|---|---|---|---|---|---|---|---|---|---|
| 5 deg/s | 0.111 | 0.515 | 0.390 | n/a | 0.406 | n/a | n/a | n/a | n/a |
| 30 deg/s | 0.514 | 0.396 | 0.241 | n/a | 0.566 | n/a | n/a | n/a | n/a |

Torque scale = measured / modelled motor torque per unit added load (1.0: kt, R and V are right).
With one mass only (e.g. 0 g), mu_e assumes the prior friction_base and there is no torque scale; two or more masses fit both.

## Measured preset

| field | prior | measured | from |
|---|---|---|---|
| vin | 7.4 | 5.3 | median Present_Voltage under load |
| error_gain | 0.1919 | 0.1628 | stall staircase (shoulder_pan, gripper) |
| min_startup_duty | 0 | 0.01212 | stall staircase (shoulder_pan, gripper) |
| dead_zone_counts | 1 | 1 | stall staircase (shoulder_pan, gripper) |
| load_friction_external | 0.2408 | 0.3957 | lift/lower at 29 deg/s (one mass: friction_base from the prior) |
| load_friction_external_stribeck | 0.1492 | 0.1193 | lift/lower slow minus fast (one mass: friction_base from the prior) |

```python
import dataclasses
from servosense import STS3215_7V4, so101_follower

MEASURED = dataclasses.replace(STS3215_7V4, vin=5.3, error_gain=0.1628, min_startup_duty=0.01212, dead_zone_counts=1, load_friction_external=0.3957, load_friction_external_stribeck=0.1193)
params = so101_follower(MEASURED)
```

## Figures

![stall](stall.png)
![liftlower](liftlower.png)
![noise](noise.png)

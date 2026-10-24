"""Hardware validation of the servosense model on a real SO-101 (docs/CALIBRATION_PROTOCOL.md).

Run ``python -m servosense.calibrate --help``. :mod:`.rig` talks to the arm through LeRobot (imported lazily),
:mod:`.experiments` drives it, :mod:`.analysis` fits the logs, and :mod:`.simbus` is a simulated arm for dry runs.
"""

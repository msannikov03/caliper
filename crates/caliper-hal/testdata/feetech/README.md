# Feetech test data

- `lerobot_norm_golden.txt`: raw ↔ LeRobot-unit conversions, 468 cases over the
  three norm modes, six calibrations (both drive modes), in-range and out-of-range
  inputs.
  - Written by `gen_lerobot_norm_golden.py`. That script is a line-by-line
    transcription of `SerialMotorsBus._normalize` / `_unnormalize` in
    huggingface/lerobot@6a0137d2ef, `src/lerobot/motors/motors_bus.py`.
  - Run under CPython (3.15), so Python's own float arithmetic and `int()`
    truncation produce the values.
  - It is a transcription checked by eye against that source, not LeRobot's code
    executed.
  - Regenerate with `python3 gen_lerobot_norm_golden.py lerobot_norm_golden.txt`.
- `so101_follower_issue3942.json`: a real SO-101 follower calibration, made by
  LeRobot's calibration script.
  - Source: posted in https://github.com/huggingface/lerobot/issues/3942. The
    issue is about the gripper; the file's values are as posted.
  - Re-serialised with Python's `json.dumps(indent=4)`, LeRobot's layout.

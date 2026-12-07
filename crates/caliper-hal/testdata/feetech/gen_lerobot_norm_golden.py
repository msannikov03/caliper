# Golden vectors for LeRobot's raw <-> normalized conversions. The two functions
# below are a line-by-line TRANSCRIPTION of SerialMotorsBus._normalize and
# _unnormalize in huggingface/lerobot@6a0137d2ef src/lerobot/motors/motors_bus.py
# (resolution 4096; a Feetech inverts in software, so drive_mode applies).
# Run with Python so Python's own int() truncation and float rounding are used.
import json, sys
RES = 4096
def normalize(mode, lo, hi, dm, val):
    if hi == lo: raise ValueError
    bounded = min(hi, max(lo, val))
    if mode == "range_m100_100":
        norm = (((bounded - lo) / (hi - lo)) * 200) - 100
        return -norm if dm else norm
    if mode == "range_0_100":
        norm = ((bounded - lo) / (hi - lo)) * 100
        return 100 - norm if dm else norm
    if mode == "degrees":
        mid = (lo + hi) / 2
        return (val - mid) * 360 / (RES - 1)
def unnormalize(mode, lo, hi, dm, val):
    if hi == lo: raise ValueError
    if mode == "range_m100_100":
        val = -val if dm else val
        b = min(100.0, max(-100.0, val))
        return int(((b + 100) / 200) * (hi - lo) + lo)
    if mode == "range_0_100":
        val = 100 - val if dm else val
        b = min(100.0, max(0.0, val))
        return int((b / 100) * (hi - lo) + lo)
    if mode == "degrees":
        mid = (lo + hi) / 2
        return int((val * (RES - 1) / 360) + mid)
cals = [(758, 3292, 0), (758, 3292, 1), (0, 4095, 0), (2030, 3460, 0), (2030, 3460, 1), (1001, 3000, 0)]
raws = [0, 1, 700, 758, 759, 1500, 2025, 2047, 2048, 3291, 3292, 3300, 4095]
outs = [-180.0, -100.0, -90.37, -45.5, -0.04, 0.0, 0.04, 12.345, 45.5, 99.99, 100.0, 120.0, 179.9]
cases = []
for mode in ("range_0_100", "range_m100_100", "degrees"):
    for lo, hi, dm in cals:
        for r in raws:
            cases.append([mode, lo, hi, dm, "n", r, normalize(mode, lo, hi, dm, r)])
        for v in outs:
            cases.append([mode, lo, hi, dm, "u", v, unnormalize(mode, lo, hi, dm, v)])
with open(sys.argv[1], "w") as f:
    f.write("# mode min max drive_mode dir(n=normalize,u=unnormalize) in out\n")
    for c in cases:
        f.write(" ".join(repr(x) if isinstance(x, float) else str(x) for x in c) + "\n")
print(len(cases), "cases")

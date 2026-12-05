# Data factory — randomization, coverage, materials & video

Once you can [record](./learning.md) and [doctor](./doctors.md) datasets, the
next problem is *making enough good data* without a robot. The data factory is
the sim-side toolkit for that: vary the world deterministically, fill the holes
the [dataset doctor](./doctors.md) finds, give contacts sane material
behaviour, and store camera streams as real MP4 video that lerobot reads.

All of this lives in the `caliper_learn` sidecar (Python) and
`caliper-sim-mujoco` (Rust, the optional `mujoco` feature). It is a **data
factory, not an RL framework** — you get the substrate; you bring the task.

## Domain randomization

`caliper_learn.randomize` turns one nominal scene into a distribution of
scenes, seeded so a run is reproducible and its draw is a diffable JSON record
(you can commit the exact randomization a dataset was collected under).

<!-- snippet-setup
import caliper
import numpy as np
robot = caliper.Robot.from_urdf("robot.urdf")
rng = np.random.default_rng(0)
ndof = robot.ndof
-->
```python
from caliper_learn.randomize import RandomizationSpec, sample, apply_to_mjcf, apply_to_env

spec = RandomizationSpec(
    mass_scale=(0.8, 1.2),            # per-body multiplier (mass and inertia)
    joint_damping=(0.0, 0.5),         # ABSOLUTE N·m·s/rad, sets <joint damping>
    kp_scale=(0.9, 1.1),              # PD gain multipliers
    kd_scale=(0.9, 1.1),
    camera_pos_jitter=(-0.02, 0.02),  # m, added per axis
    spawn_jitter=(-0.01, 0.01),       # per dof, added to the reset pose
    gravity_jitter=(-0.1, 0.1),       # m/s², added per component
)
draw = sample(spec, rng, ndof)     # a plain, JSON-serializable dict
```

- **`sample(spec, rng, ndof)`** draws once from every enabled field in a fixed
  order, so disabling one field never reshuffles the others' random stream —
  the same integer seed gives byte-identical draws.
- **`apply_to_mjcf(draw, mjcf)`** edits model-level parameters (mass — which
  also scales inertia — joint damping/frictionloss, gravity) as a structural
  XML edit and returns a new MJCF string. Only `b_`-prefixed robot bodies are
  touched; props are left alone.
- **`apply_to_env(draw, env)`** applies the runtime parameters (controller
  gains, spawn offset clipped into joint bounds, camera jitter around a
  snapshotted base pose so resets never drift).

### In a vectorized env

`VecSimEnv` takes a spec directly and draws **per environment** at every reset:

<!-- snippet: skip (needs MuJoCo) -->
```python
from caliper_learn import VecSimEnv
env = VecSimEnv(robot, num_envs=8, randomization=spec, seed=0)
obs = env.reset()                 # each env gets its own draw
env.randomization_draws           # the 8 draws, also in info['randomization']
```

`VecSimEnv` also takes `success=` — the
[manipulation success predicates](./verdicts.md) — reporting
`info["success"]` / `info["final_success"]` per step, and composes with
randomization.

Model-level draws recompile that env's `MjModel` from the randomized MJCF at
reset. That is a real cost — one model plus one XML compile per env per reset —
documented in the module so you size `num_envs` accordingly. Runtime-only
randomization (gains, spawn, camera) has no rebuild cost.

## The doctor → generator loop

The [dataset doctor's](./doctors.md) `D007` coverage finding tells you *which
joint-limit bins your data never visits*. `coverage_gen` closes that loop:
read the finding, plan new episodes whose goals land in the emptiest bins,
append them to a **new** dataset (the input is never mutated), and re-run the
doctor to show the occupancy delta.

```
caliper-learn coverage INPUT_DATASET OUTPUT_DATASET --urdf robot.urdf -n 40 --seed 0
```

<!-- snippet: skip (needs a recorded dataset) -->
```python
from caliper_learn import generate_coverage
report = generate_coverage(dataset_root, robot, out_root, episodes=40, seed=0)
report.occupancy_before, report.occupancy_after   # min-bin occupancy
report.d007_before, report.d007_after             # finding counts
```

The histogram updates as episodes are planned, so consecutive episodes chase
*different* holes; it widens the goal window and falls back to free sampling
when a bin is hard to reach. Runs are deterministic — the same seed produces a
byte-identical output dataset. In a smoke test on a deliberately corridor-shaped
dataset it raised min-bin occupancy 0.2 → 0.7 and drove `D007` findings 3 → 0.

## Contact materials

Tuning MuJoCo's `solref`/`solimp`/`friction` by hand is the classic dark art —
stiff contacts jitter or explode, soft ones penetrate. `ContactMaterial` turns
it into a named choice with derivations documented in the source:

| Preset | Use for | Character |
|---|---|---|
| `Rigid` | metal-on-metal, hard stops | stiff, near-inelastic |
| `Steel` | tools, structural parts | very stiff, low friction |
| `Wood` | props, fixtures | stiff, medium friction |
| `Rubber` | grippers, feet, bumpers | soft, high friction |
| `Foam` | soft props, padding | very soft, damped |
| `Custom{solref, solimp, friction}` | your own | validated on construction |

Set a scene default or override per prop:

```rust
let opts = MjcfOptions {
    default_material: Some(ContactMaterial::Foam),   // ground + unmarked props
    props: vec![PropSpec { material: Some(ContactMaterial::Steel), ..cube }],
    ..Default::default()
};
```

`Custom` is validated on build (positive `solref` timeconst/dampratio, `solimp`
`dmin`/`dmax` in `(0,1)` with `dmin ≤ dmax`) — a bad tuple is rejected loudly,
not silently clamped.

From Python, the same presets ride `model_to_mjcf`'s `material=` kwarg — a
preset name or a custom dict:

```python
xml = caliper.model_to_mjcf(robot, ground=0.0, material="rubber")
xml = caliper.model_to_mjcf(robot, ground=0.0, material={
    "solref": (0.01, 1.0),
    "solimp": (0.9, 0.95, 0.001),
    "friction": (1.2, 0.01, 0.0002),
})
```

## Contact stability linter

With the `mujoco` feature, `lint_contact_stability` runs a settle rollout and
reports how a scene misbehaves, each finding with a concrete fix:

- **`C001` explosion** — `|qacc|`/energy grows during settling (the "spins
  uncontrollably" class). *Fix: raise the `solref` timeconst to ≥ 2× the
  timestep, or reduce the timestep.*
- **`C002` penetration** — persistent contact depth after settling. *Fix:
  stiffen the material or the `solimp` `dmax`.*
- **`C003` jitter** — contact force oscillates after settling. *Fix: increase
  `solref` damping or switch to a damped preset.*

`C001` suppresses `C002`/`C003` (depth and force stats are meaningless mid
blow-up). The classifier core (`classify_stability`) is pure and always
compiled; only the rollout that produces a trace needs MuJoCo.

In Studio (mujoco builds), the linter runs **automatically after every
contact bake** — drop / hold / drive-to — over the same rollout's per-step
trace; findings appear under the Simulate panel's contact badges (a clean
scene shows a `stability ✓` badge).

## Convex decomposition seam

A single convex hull is a poor collider for a concave part (a cup collides like
a solid blob). The `ColliderDecomposer` trait is the seam for real convex
decomposition (CoACD-class); the shipped `NaiveDecomposer` is the identity —
one piece, the existing hull — and `MjcfOptions.hull_decomposer` plumbs
multi-piece output through to MJCF (`<mesh>` asset + `<geom>` per piece). The
seam is here so a decomposer can drop in without touching the exporter; the
heavy algorithm is deliberately **not** vendored yet.

## MP4 video features

Datasets can store camera streams as real MP4 video (dtype `video`) instead of
per-frame PNGs — the layout modern lerobot policies expect. `caliper_learn.video`
mirrors lerobot's own encode settings (`libsvtav1`, `yuv420p`, `g=2`,
`crf=30`; H.264 alternative — 0.4.4's defaults, still 0.6.0's software-encode
defaults) so the output is byte-compatible.

```python
from caliper_learn.video import available, encode_episode_video, VideoRecorder
available()   # (bool, reason) — probes PyAV → ffmpeg → unavailable
```

`VideoRecorder` buffers a camera stream per episode and writes the v3.0
`videos/{key}/chunk-XXX/file-XXX.mp4` layout (one episode per file,
`from`/`to_timestamp` bookkeeping). The **Rust writer emits video metadata
natively**: declare a `dtype: "video"` feature and it writes the four
`videos/{key}/*` episode columns, the `info.json` feature entry, `video_path`
and the pixel stats in one pass — with coherence gates (the registered span
must cover the episode's frame count, every referenced MP4 must exist, no
orphaned registrations). Rust never encodes or decodes video; Python supplies
the MP4s and the stats. `attach_video_metadata` remains as a documented
repair tool for datasets written without the feature, and a test pins that
native and bridge output are equal down to every `meta/episodes` row. A
recorded sim video dataset loads directly in real lerobot and decodes to
frames matching the renders within measured codec tolerance (≈0.011
mean-abs-diff vs a 0.05 gate).

> **Encoder availability.** Encoding needs PyAV or an `ffmpeg` on `PATH`; the
> gate test skips honestly when neither is present. Decoding for the lerobot
> round-trip uses torchcodec, as lerobot itself does.

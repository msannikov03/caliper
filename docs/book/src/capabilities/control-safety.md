# Control & safety

`caliper-hal` is the hardware/simulation abstraction layer plus a deterministic
control stack. It turns a robot — real or simulated — into a uniform,
tick-driven contract.

## The backend contract

`RobotBackend` is the real backend contract: control modes, lifecycle/safety,
atomic state readback, and a tick-driven `step(dt)`. `SimBackend` is the built-in
simulated implementation. Everything is **clock-free**: nothing advances until
the loop calls `step(dt)`, and `t == tick * dt`. There is no `Instant::now` and
no wall clock, so a rollout is bit-for-bit reproducible and testable without any
real robot.

## The control loop

`ControlLoop` is a deterministic **computed-torque** controller. The design
lesson baked in here is important: a fixed-gain PD controller diverges on
low-inertia wrists, so Caliper uses computed-torque (model-based) control, which
gives one gain pair that works across any robot. The loop saturates the
*command* (not merely the position reference), so limits are actually enforced on
what is sent to the actuator.

## Safety

`SafetyMonitor` is a pure (side-effect-free) safety layer. `SafetyCheck` is the
pluggable predicate the collision crate implements, so collision rejection slots
directly into the safety path. `ControlLoop.step_with_target` exposes a
`last_warn` channel so a caller (or the learning sidecar) can see when the safety
layer intervened.

What the loop guarantees on every tick:

- **Armed only on a trusted reading.** `ControlLoop::new` refuses a non-finite
  or wrong-length initial state, and anchors the rate limiter at the *measured*
  pose (`SafetyMonitor::anchored`). An arm that starts outside a position limit
  is walked back at `vmax`, not commanded to jump to the limit.
- **No NaN reaches a command.** The measured state and the computed command are
  checked every tick; a non-finite value fails the tick before anything is sent.
- **The anchor moves only when a command was sent.** The gate is split into
  `propose` (the safe target) and `commit` (it becomes the anchor and resets the
  watchdog), and the loop and `SafetyBackend` commit only after the write
  succeeded. A rejected (collision) or failed command can no longer let the next
  one jump several `vmax·dt` steps. `gate` (= both at once) is kept.
- **A target clamped at a limit stops pushing.** Its velocity/acceleration
  feed-forward is zeroed when it points past the limit, so velocity and torque
  modes do not drive through the limit the clamp enforced.
- **Torques are capped.** `SafetyBackend` clamps torque commands to each joint's
  effort limit (joints without one pass through), as it already did for
  velocities.
- **An error stops the arm.** When a tick fails inside a runner, the loop sends
  the mode's hold once (position: last safe target; velocity: zeros; torque:
  gravity torque at the last good reading, refused for a joint without an effort
  limit). If the hold fails too, it latches the e-stop. The original error is
  what the caller gets.

### Paced runs (hardware)

`run_to`, `run_record` and `run_stream` step back to back. In simulation a tick
*is* `dt`; on hardware that makes the `vmax·dt` limit apply per bus round trip.
So they refuse a backend whose `real_time()` is true (the CAN, Dynamixel and
remote backends say so; every backend must answer). `run_paced(sp, ticks,
clock, opts, sink)` starts tick `k+1` no earlier than `dt` after tick `k`'s
step ended, by an injected `Clock` (`WallClock` in practice, a fake one in
tests).

A tick that starts late is absorbed by scheduling the next one from the
actual end of its step, never by a catch-up burst. One later than
`opts.max_late` (default two periods), or a step that takes longer than
`dt + max_late`, stops the run with a hold and `Error::Overrun`. Cancel
(the sink returns `false`) is a **stop**: the arm is held at its measured pose
with zero target velocity for `opts.settle` seconds (default 0.5), then given the
mode's hold. A run that completes also ends with the mode's hold
(`opts.hold_at_end`, default on), so a velocity-mode arm does not keep moving
after the runner returns; turn it off only to chain runs back to back. In
`run_stream` a cancel stays a pause, so a stream can be resumed.

Two more rules apply to a `real_time()` backend only. Dropping its
`ControlLoop` while the arm is still enabled sends the mode's hold (an e-stop
if the hold fails), so no velocity or torque stays in force once the loop is
gone; `into_backend()` hands the backend back without one. And in torque mode
it refuses to arm unless every joint has a finite, positive effort limit,
because the effort cap is the only thing bounding a torque command.

## Setpoint sources and teleop

`Setpoint` sources drive the loop, including a **teleop** leader–follower source
(one arm's state commands another). Because everything is tick-driven, teleop is
just another deterministic setpoint stream.

## Dataset record / replay

Caliper records and replays the **LeRobotDataset** format — the standard schema
used for imitation-learning data — in two versions:

- **v3.0 native** (`caliper-dataset`, the default): the layout `lerobot` >= 0.4
  loads directly — no converter (proven against 0.4.4 AND 0.6.0; on lerobot
  >= 0.6 install the dataset extra, `pip install "lerobot[dataset]"` — see the
  [stability contract](../reference/stability.md)). The writer auto-finalizes
  on drop, so lerobot's "forgot to `finalize()`" footgun can't truncate a
  recording. Faces: `caliper record` (CLI, `--format v3` default),
  `RecorderV3` / `DatasetReaderV3` (Python).

  **Crash safety.** Live recorders (`RecorderV3`, Studio teleop) commit every
  finished episode to disk: its data file is sealed and `meta/` is updated
  (each file under a temporary name, pushed to the disk, then renamed;
  `info.json` last). After a crash, a kill or a power cut the folder opens, in
  LeRobot too, with every finished episode, and only the take in progress is
  lost. (A disk or network share that cannot be told to flush can still lose
  the last episodes in a power cut.) The cost is one data file per episode
  (still standard v3.0, addressed by `data/chunk_index` + `data/file_index`), a
  rewrite of the session's episode table per commit, which grows with the
  episode count, and a dozen disk flushes (about 45 ms per episode on a
  laptop SSD): fine for live takes, slow for
  thousands of generated ones, so bulk generators pass
  `RecorderV3(..., commit_every_episode=False)` and get the packed layout at
  `close()`. In Rust it is opt-in: `DatasetWriter::set_commit_every_episode(true)`. A writer refuses a
  folder whose `meta/` or `data/` already holds files, so a crashed recording
  is never overwritten; `DatasetWriter::append` (Rust) goes on with it, or with
  a dataset LeRobot recorded, after checking that fps, robot type, joints and
  cameras are the same. When a save fails (a full disk), the episode is either
  not in the dataset, with its frames still held to save again, or it is in and
  only the counts are missing, which `publish` finishes; the error says which.
  Recording into a dataset and editing it exclude each other, in whatever
  Caliper program either happens (LeRobot's own tools do not know of this lock).
  Within an episode, timestamps must strictly increase (as stored, in float32).
- **legacy v2.1** (`caliper-hal`, feature `dataset`): kept for older toolchains
  (`--format v21`, `RecorderV21` / `DatasetReader`); lerobot >= 0.4 needs its
  official v2.1→v3.0 converter to load these. (Until 0.3.0 the learning
  sidecar's collector emitted this layout; it writes v3.0 now.) It also commits `meta/` after every
  `finalize_episode` (appending the new rows), rejects non-finite or non-increasing timestamps, and keeps
  the buffered episode when its parquet write fails, so the call can be
  retried.

Both directions are oracle-verified against real `lerobot`: natively-written
v3.0 loads through `LeRobotDataset` (windowing, padding, a real SGD step), and
converter-written v3.0 reads back through Caliper's reader.

## Hardware skeletons

Feature-gated **CAN** and **Dynamixel** hardware backends exist as *skeletons*.
They are the interface stubs for real actuators; the physics, control, and safety
above are fully implemented and tested against the simulated backend.

## How control/safety is verified

The computed-torque decoupling and the safety monitor are **re-derived-correct**,
with the control law validated on a 2-DOF pendulum (a case with a known
closed-form). They were further hardened during the audit (input validation,
NaN/limit guards). The dataset path is validated by **pyarrow schema + NumPy
statistics** — note that `lerobot` itself is not importable in the test env, so
the check is against the *schema*, not against lerobot's own reader.

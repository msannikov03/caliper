# Changelog

All notable changes to Caliper are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning follows
the pre-1.0 policy in the
[stability contract](docs/book/src/reference/stability.md): patch releases
never break, minor releases may break **only** with an entry in this file.

Early history is backfilled coarsely (the project moved in phases and waves,
not releases); from `0.1.0` on, every release gets a proper entry.

## [Unreleased]

### Added
- Studio: **Policy**, for a connected and calibrated SO-101. A trained LeRobot policy
  drives the arm while Run is held, through the same limits, latch and Stop as every
  other motion. See [the book](docs/book/src/capabilities/policies.md). Tried with the
  virtual arm and public ACT, SmolVLA and Diffusion checkpoints.
  - What speaks against a checkpoint is said before anything is loaded: another robot,
    a camera that is missing (LeRobot issue #5118), a joint that never moved in training
    (#5289), or did not follow what it was sent, actions past this arm's limits, joints in other units.
  - *What would it do?* shows an answer as the see-through arm. Nothing moves.
  - If its dataset is on this computer, the rate is taken from there, and an arm that was
    calibrated anew since is told of, by joint (#3758).
  - Training's first picture can be laid over what each camera sees now: a camera that was
    moved shows double.
  - Each answer is checked as a path (the arm against itself and the table) before any
    of it is sent (#5372), and the next one is asked for while it is played. Each goal, and the
    straight way to it, is checked once more just before it goes out.
  - A camera that stops giving pictures ends the hold, also in the middle of an answer.
  - After a run: how often and for how long the arm waited, was stopped or slowed down,
    and which joints were where they never were in training. An arm that hardly moved,
    against what it did in training, is told of: a policy that collapsed to one pose
    fails quietly (#5082).
  - Pressing Follow at a leader arm takes over from it. A take that is recorded goes on.
  - Trials count each hold as a try, with a fingerprint of the policy's files (#4617).
- New crate `caliper-policy`: reads a LeRobot checkpoint without Python, says whether it
  fits the arm (`F001`–`F019`), runs it in a process of the LeRobot that is installed, and
  plays its answers on a clock. `caliper policy check DIR` prints the first two.
- `caliper-record`: `meta/caliper_drivers.json` says for each take who asked for its
  actions, a leader, a plan, a jog or a policy, and from which row on.
- Studio: **Trials**. Each Run of a plan on the arm is a try, a person says
  whether it worked, and the card says what so many tries can tell: the range the
  true rate is in (Wilson), and whether two series really differ or only by chance
  (how often, at most, equal ones end up as far apart). A plan that is done can be loaded again as it is. See
  [the book](docs/book/src/capabilities/trials.md). Tried with the virtual arm.
- New crate `caliper-record`: records demonstrations into LeRobotDataset v3.0.
  - One clock for the arm, its goals and every camera. A row shows what there
    was at its time: the newest reading and pictures, and the first goal *sent*
    after that reading. `caliper.timing` keeps how old each was.
  - `action` is what the servos were given, after every limit and their own
    rounding; `caliper.requested` keeps what was asked for (LeRobot issue #4679:
    the goal was recorded before the limits). Policies read only the first.
  - A camera or arm that goes silent makes the take bad, by its name and with
    the time, instead of repeating its last picture (#5712). A bad take is kept
    only by saying so.
  - Nothing is lost: a take goes to a folder of its own beside the dataset while
    it is recorded, and becomes an episode once its videos are on disk. Killed at
    any moment, every saved episode opens, and the unfinished take is there on
    the next opening, marked as cut off.
  - `meta/caliper_sessions.json` says what each sitting was recorded with
    (calibration, cameras, servo settings: #5329). Going on with another
    calibration or camera setting is refused, saying what differs.
  - Video is AV1, LeRobot's own default, encoded in Rust: no ffmpeg to install.
    Building it on x86 needs `nasm`, or `--no-default-features`.
- `caliper-dataset`: `DatasetWriter::append` goes on with a dataset recorded
  earlier, by Caliper or by LeRobot, without rewriting a recorded file. A
  different fps, robot type, feature, size, joint order, codec or pixel format
  is refused, naming every difference with both values. With it:
  `next_video_file` (where the next mp4 goes), `video_stats` and
  `set_episode_video_stats` (pixel stats one episode at a time), and
  `set_aside_orphans` (renames frames no episode points at, which LeRobot would
  otherwise mix in). Checked by reading every frame and picture back with
  LeRobot 0.4.4 and 0.7.0.
- `caliper-dataset`: `EpisodeMeta::videos`, where in which mp4 each episode is.
- `caliper-dataset`: a dataset can be recorded into or edited by one program at a
  time. While a `DatasetWriter` has it open, or an edit is at work, others are
  refused (`Error::Busy`) and nothing is changed; before, an edit could swap an
  older copy in over an episode saved meanwhile. The lock goes when the process
  does, and leaves an empty file `.<name>.caliper-lock` beside the dataset.
  Reading is always free, and so is tagging while a recording goes on.
- `caliper-dataset`: `DatasetWriter::publish` and `Error::Unpublished`, for an
  episode that is in the dataset while `meta/` could not be brought up to date.
- Deleting, splitting and merging episodes works on datasets with video, without
  re-encoding and without copying the videos. A merge that would need encoding
  (the episodes are not next to each other in the same mp4) is refused with the
  reason. What the edit does not know (files under `meta/`, keys in `info.json`,
  columns of the episode table, leftovers under `data/`) is now kept.
- Dataset doctor: **D017**, a joint that comes to rest beside its command by the
  same amount in every pose. A policy learns that offset as part of the task,
  the training loss does not show it, and the arm then misses by it (LeRobot
  issue #3758). Measured only where command and reading both stand still, so
  the lag of a moving arm does not count, and only when it shows in different
  poses. The report says how large it is, and that the data cannot say why.
- Dataset doctor: **D018**, the takes that stand out from the others of their
  task by length, roughness, standing still or where they end, worst first, as
  `review_first` in the report and *Watch these first* in Studio; a take in
  which nothing moves is a warning. On 24 public SO-101 sets (3,123 episodes)
  it found 16 takes in which the arm never moves.
- Dataset doctor: **D019**, a joint resting on the end of its travel while the
  command asks for more: usual when an arm folds to park, a wrong label
  anywhere else.
- Studio, macOS: while an arm is connected the system neither slows the app down
  nor falls asleep. An app whose window is covered by another is otherwise run
  late by a tenth of a second and more, which would jerk the arm and spoil takes.
- Studio: the **Record** card, for a connected and calibrated SO-101. Tick the
  cameras (each with a live picture), choose or go on with a dataset, and record:
  `R` begins and ends a take, `K` keeps it, `X` throws it away. A take in which
  the arm or a camera went silent, or that Stop ended, says so and is kept only
  with *Keep anyway*. After each episode the dataset doctor's remarks show on the
  card. *Every run of a plan is a take* records each Run in Motion. While a
  dataset is open the calibration cannot be changed. macOS asks once for the
  camera. **Tried with the virtual arm; the recorder also with two real USB
  cameras on Linux.** See
  [Recording demonstrations](docs/book/src/capabilities/recording.md).
- `caliper-hal` (`feetech`): `FeetechBackend::watch` tells a listener of every
  reading and every goal as it was sent; `command_limited` carries what was asked
  for along with it; `read_settings` reads what a servo is set to.
- New crate `caliper-camera`: cameras for recording demonstrations, on Linux (V4L2) and
  macOS (AVFoundation). Every frame is a whole JPEG with the time the driver got
  it, not the time it was read (32 ms apart on the USB camera we measured), and
  the camera's own count, so a lost frame shows. A camera that is unplugged,
  stuck, in use by another program or not allowed says so, by name; unplugged
  is known at once, and the same id opens it again when it is back. Ids do not
  change with the video number or the USB socket, and two cameras of one model
  with the same serial number are told apart by socket. A virtual camera shows
  each frame's number in the picture and fails on request, for tests. **The
  Linux side ran on two real cameras; the macOS side has listed real cameras
  but not yet opened one.**
- `caliper-hal` feature `feetech`: a serial bus for Feetech STS3215 servos, the
  SO-101's, built on `rustypot` (the bus layer LeRobot uses), and a virtual
  SO-101: six emulated servos that answer on the wire like real ones, for
  development, CI and trying things without hardware. The emulator reproduces
  the turn count an STS3215 keeps after a joint is moved by hand across its
  encoder's zero (LeRobot issue #5324), which makes the first goal after
  torque-on drive the joint a full turn into its stop; the bus can clear it
  (RESET) before torque-on. **Tested against the virtual arm only: it has not
  driven a physical arm yet.**
- `caliper-hal` (`feetech`): LeRobot-compatible SO-101 calibration. It reads and
  writes LeRobot's calibration files, and converts positions to LeRobot's units
  the way LeRobot does: equal to the bit on 468 cases from LeRobot's formulas, and
  matching LeRobot's own Feetech tests. The calibration procedure comes as steps an
  app drives. Beyond LeRobot's, it refuses a joint that wraps around while its
  range is recorded, and clears the servos' turn counts at the end (LeRobot issue
  #5324). The SO-101 model's joint angles are provisional until checked on a real
  arm. **Tested against the virtual arm only.**
- `caliper-hal` (`feetech`): the calibration check, `CalibrationCheck`. With the
  calibration written and the arm limp, each joint is taken to both of its stops
  again, and each stop is measured against the one recorded, in degrees. A horn
  that slipped on its spline (one tooth is 14.4°) shows as both stops shifted
  alike (`JointCheck::shift_deg`); a stop the recording fell short of shows on
  that stop alone; a stop not yet taken near (within 20°) is "not reached", not
  an error. A shift wider than that shows in `final_rows`, once every joint has
  been to both stops: mid-sweep it reads the same as a recording that fell
  short. A reading that jumps or fails ends the check, and it passes no more.
  Both the calibration and the check refuse a joint with under 10° of travel
  (jostled, not taken to its stops). It cannot see the servos' turn count (#5324), which lives in the
  position controller; the backend clears that. `FeetechBackend::on_bus` and
  `into_bus` hand a bus to the backend and back, so a calibration can become a
  connected arm without letting go of the port; refused, `on_bus` gives the
  bus back, still open. **Tested against the virtual arm only.**
- `caliper-hal` (`feetech`): `FeetechBackend`, an SO-101 as a `RobotBackend`,
  real or virtual, so Caliper's control loop and safety monitor can drive it.
  Connecting only reads: it refuses motors that are missing, of another model,
  not in position mode, or holding another calibration, and never writes EEPROM, moves the arm or changes
  its torque. Enabling refuses a joint resting well outside its calibrated range,
  clears the turn counts, and holds the arm where it is, checking that every
  servo took its goal. E-stop and disable hold each holding servo where it is
  (a limp one stays limp); if one motor is silent, the others are still held and
  the silent one is named. Only `release_torque` lets the arm go limp. Commands
  are clamped to the calibrated ranges.
  `check_so101_model` refuses a model whose joints are in another order.
  **Tested against the virtual arm only.**
- `caliper-hal` (`feetech`): a hardware doctor for the SO-101, `diagnose` /
  `diagnose_port`. In one read-only pass it reports what is wrong, on which
  motor, and what to do, with stable codes H001-H014: the port, motors not
  answering (and at which baud rate they do), several motors sharing an id,
  the model, supply voltage and temperature against each servo's own limits,
  servo alarms, calibration, a joint outside its range, the operating mode,
  failed reads, and settings that differ from LeRobot's. A healthy, calibrated
  arm gives no findings, and every refusal of `FeetechBackend` the motors cause
  has a code. The
  backend now also refuses motors reporting multi-turn positions. The virtual
  SO-101 now carries the settings LeRobot writes. **Tested against the virtual
  arm only.**
- `caliper-hal` (`feetech`): motor setup and configure, the only parts that
  write EEPROM. `setup_motor` makes the one motor on the bus a joint's (its id
  at 1 Mbaud): it searches every baud rate and refuses unless exactly one
  STS3215 answers cleanly (several motors sharing any of ids 1-6 are seen and
  refused), and a second run finishes a setup cut off part-way or leaves a set-up
  motor alone. `configure` writes LeRobot's settings to the six motors (position
  mode, one-turn positions, return delay, PID, the gripper's caps), only those
  that differ, each read back, nothing unless all six answer; the torque stays
  off and every EEPROM lock is closed again. `FeetechBackend`
  sets LeRobot's acceleration, which lives in RAM, at every enable. **Tested
  against the virtual arm only.**
- Studio (backend): a hardware session for one SO-101, real or
  virtual. Commands list the serial ports, connect (a port and the arm's LeRobot
  calibration file, or the virtual SO-101), disconnect, turn the torque on or
  off, Stop and clear it, and run the doctor on a limp arm. `hw://state` events
  (about 33 a second) carry the joint values and the frames to mirror the arm in
  3D, unclamped, and each motor's readings and torque flag, read from the motors:
  whether the arm holds is what the motors say, after Stop or a reset too.
  Nothing moves the arm. A refused connect returns the doctor's findings, and a
  session that loses the arm ends with them. The live simulation and a connected
  arm exclude each other; disconnecting or quitting leaves the arm as it is, and
  calls off a connect under way. Loading another robot ends the session: the arm
  is mirrored onto the robot it connected with. Torque, Clear and the doctor name
  the session they are for, and are refused on any other; Stop goes to whichever
  session there is. `caliper` gains the opt-in feature `feetech`; `caliper-hal` gains
  `calibrate_virtual`, `serial_ports` (USB ports first, without Linux's 32
  reserved `/dev/ttyS*` or macOS's `/dev/tty.*` twin of each `/dev/cu.*`) and
  `FeetechBackend::read_torque`. **Tested against the virtual arm only.**
- Studio: the Arm card, in Jog mode with the SO-101 loaded. Pick a port (or the
  virtual SO-101) and the arm's LeRobot calibration file, and Connect: the 3D
  arm and the joint bars follow the real one, and the singularity HUD with it.
  The card says whether the arm holds, as its motors report it, and offers
  Stop (never held back by another request), Clear stop, Torque on/off (a real
  arm's Torque off asks twice: it drops) and Check, the hardware doctor, on a
  limp arm. A Motors card shows each motor's temperature, voltage, load,
  torque and alarms. While an arm is connected nothing else moves the 3D arm:
  joint edits, the IK gizmo, plans and playback stand down. The arm stays
  connected in Jog and Motion (the cards with it, Stop included); another
  mode or another robot disconnects, leaving the arm as it is. **Tested
  against the virtual arm only.**
- Studio / caliper-graph: programs of moves. Two graph nodes: **End Config**
  (the pose a clip ends at) and **Sequence** (one clip, then the next from
  where it ends, as one clip; nested for more steps). A move started from an
  End Config of the one before, or from the same configuration it went to,
  joins exactly; one that starts elsewhere is refused at the Sequence with the
  joint and how far off ("the second clip starts 5.73° off where the first
  ends (joint 1)"), as are clips at different time steps. Start Config and
  Named Config have **Use current pose**, which sets them from the robot's
  pose on screen: coming from Jog or Motion with the arm, where it was last
  read, until a graph run plays (Graph mode itself has no arm session).
  A joined clip may have at most ten minutes of samples (a Sequence fed one
  clip twice doubles it).
- Studio / caliper-graph: a **Move L** whose straight line goes out of reach
  part-way is refused at its node ("the straight line stops 40% of the way to
  its goal …"), as a plan cut short is in Motion; before, a graph played the
  part it had as if it were the whole move.
- Studio: a graph program runs on the arm. The clip a graph's View showed is
  kept with the graph it came from; in Motion, with the arm connected, it is a
  card among the poses: **Load** shows it as the plan and loads it to Run (hold
  to run, as any plan), while the graph is still the one it ran from and has
  exactly one View (otherwise the card says why: "needs one View", "changed:
  run it again"). A program drives the gripper only if it moves it. Off its
  start, the Run bar says so and offers **Plan to its start**: the way there is
  a plan like any other, checked for collisions and held with Run (a straight
  move could meet what the program went around); there, the program loads
  itself. A run's report
  says which joints were held from the run itself (a program can drive the
  gripper). **Tested against the virtual arm only.**
- Studio: the gripper may close on things, whatever closes it: Follow, a run of a
  plan that drives it, its own − button. Tried on the virtual arm only.
  - Its goal stays within **Grip** of where it is (5°, 3 to 30), and that much lag
    more is no error. Grip is one number of the session, remembered, with a slider
    beside the jog speed. The default is a guess until a real gripper is measured.
    Held closed on a thing, the − button squeezes no harder and does not latch.
    Lowered while it holds something, it eases at once, moving or at rest.
  - A gripper that cannot open latches, as any joint does.
  - In a run the arm waits for a gripper that is still closing, and goes on once it has
    stopped on something. It goes on squeezing after the run.
  - Run held again goes on with the thing in the gripper: it may be more open than
    the plan has it, never more than 2° more closed.
  - The way on is checked for collisions with the gripper held open too, not only as
    closed as the plan has it. A thing that holds it further open than is clear stops
    the run, still held, and the Run bar says so.
  - A plan begun with something in the gripper goes on holding it until the plan opens it.
  - The five body joints are watched as in any run: a blocked one latches. The report
    says which gripper was gripping, and does not call it the joint that lagged
    most.
- Studio, Record card: says when a camera gave too few pictures for the dataset's
  rate, when two cameras have changed names since the last sitting, and the newest
  failure rather than the one before. A camera unplugged while a dataset is open comes
  back only from the USB socket it was in (Linux): a twin with the same serial number
  does not take its place.
- Studio: **Replay**, in the Record card: an episode of the open dataset as a plan
  for the arm, to plan to its start and Run like any other. Tried on the virtual arm
  only.
  - It runs `action`, what the servos were sent, to within 0.25°, at the jog speed
    at most; the card says how much slower than it was recorded that is.
  - Refused, saying why: joints that are not this arm's, more than 1° past a soft
    limit, a path the collision check refuses, a dataset closed meanwhile.
  - A plan, an episode's or any other, may start where the arm was sent to its start
    and rests a few degrees below it, as a real arm does.
    Not while it is still moving there, or through it.
  - Loaded again, or led to, the episode is read again: refused if its dataset was
    closed or the arm was calibrated since.
  - With *Every run of a plan is a take* on, the take is of the episode's task.
- Studio run report: Export says "saved <file>" beside the button once the
  session has written it (nothing showed it went through, 12 Dec drive).

- Studio Arm card: a click on the torque button counts only for what the
  button said when it was pressed. A press begun on "Let go? Click again" (or
  the virtual arm's Torque off) whose arm let go before the release no longer
  turns the torque on, and a kept hold lost mid-press no longer runs the
  torque cycle instead; the button is clicked again for what it says now.
  A pointer's press and a key's are told apart, and a held Enter or Space
  clicks once (its repeats answered the let-go question, then turned the
  torque back on).
- Studio arm: a Stop outlives its session. After Stop, Disconnect, Connect,
  the arm starts stopped (Torque on refused) until Clear stop. The virtual
  arm's Stop is its own: clearing it there leaves a real arm's.
- Studio arm: a jog or run latch (a joint that could not follow, an alarm)
  outlives its session too. After Disconnect, Connect, the jog starts
  latched, with the same reason, until Clear, and the arm is held where it is
  as any latch holds it (goal = present for the motors still on; nothing is
  turned on), so a servo left pushing at an old goal stops. That Clear only
  unlatches, since the new session never turned the torque on. The latch also
  comes back after a calibration made in the same session (before, either one
  dropped it). The virtual arm's latch is its own, as its Stop is.
- Studio Deck: a jog latch shows with its Clear on a limp arm too ("· the
  torque is off"); before, a press there said "Clear it in Jog first" while
  Clear was hidden until Torque on. A torque change that ends a latch's
  failing hold also drops its "trying again".
- Hardware doctor: H014 (warning) when the SO-101 gripper's force caps are
  not the ones LeRobot's configure writes (torque limit 500, protection
  current 250, overload torque 25): uncapped, it squeezes at full torque.
- Studio arm: an arm this app has held since its own Torque on is offered
  Torque on, which takes it over with the torque kept on (after Stop and
  Clear, or on reconnecting, e.g. back from Graph). A reconnect takes the hold
  over only on the same port and calibration, with every motor still on and
  within 20 steps of where the last session left it, and none alarmed. That
  Torque on only keeps the hold: if it is gone, it changes nothing and says
  so (the full cycle is then Torque off, then on). A session that ends latched,
  with a hold owed, or whose final hold failed leaves nothing to take over.
- Studio: the arm follows a leader arm moved by hand. Tried on the virtual arms
  only: no real leader or follower has been moved with it yet.
  - A second SO-101 is connected under the Arm card, with its own LeRobot
    calibration, and is only ever read. It is not connected if its motors hold
    another calibration, and not followed while its torque is on.
  - Follow (F) is a hold that a switch keeps pressing. The arm first goes to the
    leader's pose at the jog speed, then follows at up to 120°/s (30 to 240). It
    ends, and does not begin again by itself, with Stop, a latch, the torque off,
    the window gone, or a leader that was silent for 0.15 s, held by its own torque
    for a moment, or whose wrist was turned past its encoder's end (it would send
    the arm's wrist all the way round). Jog, Go and Run are refused meanwhile.
  - A blocked joint still latches: it must be within 10° of where its goals have been
    in the last 0.15 s. The arm goes at the follow speed only once each of its joints
    is within 10° of the leader's.
  - Recorded, `action` is what the arm was sent and `caliper.requested` the
    leader's own pose; the leader's calibration and settings go into the session's
    notes. A leader lost during a take makes the take bad, by name. So does a motor
    whose torque goes off by itself, with what it reports.
  - A virtual leader, moved by a made-up hand, for the virtual arm.
- `caliper-hal`: `So101Leader`, a leader arm that can only be read (and
  `LeaderReading::jumped`, a joint that went further than a hand can turn it), and
  `VirtualArm::so101_leader` and `VirtualArm::put_in_the_way`.

### Changed
- `caliper-dataset`: with `set_commit_every_episode(true)` (what live recorders
  use) a saved episode now survives a power cut too: files and folders are
  flushed to the disk before each step that depends on them, and the order of
  the steps leaves no state that LeRobot misreads. The episode's mp4s must be
  finished when `save_episode` is called; it refuses otherwise and keeps the
  frames.
- `caliper-dataset`: when `save_episode` fails (a full disk, say), the episode is
  not in the dataset, will not turn up later, and its frames are still held to
  save again; or the error is `Error::Unpublished` and it is in. Before, some
  failures lost the frames, and others brought the episode in with a later save.
- `caliper-dataset`: closing a dataset is refused when an episode has no pixel
  stats for a camera and no whole-dataset numbers cover it; it used to be left
  out of `meta/stats.json` without a word.
- `caliper-dataset`: reading an episode decodes only the part of the data file it
  lies in.
- Studio arm: a joint a plan does not drive (e.g. the gripper in a Motion
  plan) is checked for collisions, and loaded, where the arm is, not where
  the plan has it (up to 2° apart before, as a run's start allows). A plan
  moving such a joint, one more than 2° from the arm there, or a pose that
  is not one, is refused before the check, as the arm would refuse it.
- Studio arm: Motion's Plan and Plan home for a connected arm plan around what
  the load would refuse. The straight joint move is kept when it passes the
  load's own collision check (the 10 mm margin, the surface the arm stands on).
  Otherwise the planner (RRT-Connect, 1° edges, 2 seeds of 5,000 iterations)
  searches under the same rules, with the gripper held and the driven joints
  kept within the arm session's soft limits (the calibration's range and the
  model's limits, 3° in), as the load holds them. The result is retimed and checked again as the
  load will check it. A goal that breaks the rules itself is refused at once
  ("pick another goal"), as is a start the load would refuse. In a probe of
  random SO-101 pose pairs whose straight move went through the table, a way
  around took 0.1–3.7 s in a release build. While a plan is being made, the
  last one is off Run, and a refusal is said on it in the Run bar.
  `caliper-planning`: `Planner::with_rule` (a rule on every configuration
  besides collision) and `Planner::holding_joint` / `bounding_joint`.
- Studio arm: a plan for the arm keeps its links 10 mm apart along its path
  (a run starts up to 2° off and lags up to 10°), and keeps every moving link
  above the surface the arm stands on (z = 0, no margin; only the base stands
  on it). A pair already that close where the plan starts is held to contact
  only, until the path parts it. So is a pair that cannot touch anywhere in
  the range of the one or two joints between them (sampled every degree or
  finer, so that no point moves 2 mm between samples, each shape grown 1 mm;
  worked out once per run of the app): the SO-101's wrist and
  moving jaw, within 10 mm for about half the wrist roll's range but never within
  2 mm (on a 1° grid). Without this, a plan from a wrist rolled below -5.6° to one above it
  (Plan home from -17°, say) was refused.
  A plan starting with a link below the surface is refused ("jog it up"), as
  is a robot whose collision shapes did not all load. Each pose where a joint
  turns back is checked too, besides one every degree. On the SO-101, the
  margin refuses 3.7% of random collision-free poses, mostly the elbow folded
  onto the shoulder.
- Studio (backend; no UI yet): the hardware session calibrates and checks the
  arm. A real arm connects without a calibration file too (its motors scanned:
  six STS3215s), as an uncalibrated arm: readings, no pose. Calibrating follows
  LeRobot's steps (start: the arm goes limp; set the middle; each joint to both
  stops; finish), with the recording's rows on the state event. Finishing writes
  the calibration to the motors and keeps it at once in a new file in the app's
  data folder (`calibrations/so101-<time>.json`, never over another); "save as"
  copies it where the user chooses. Every other way out (cancel, Stop,
  disconnecting, another connect, quitting, a lost arm) gives the motors back the
  calibration they held, turn counts cleared; if that fails, the arm is left
  uncalibrated and the session says so, and a saved file can be written to its
  motors. The calibration check runs on a limp arm, with live and final rows.
  On the virtual arm a hand takes a joint to either stop or its middle. The Stop
  latch belongs to the session and holds across all of it. An arm lost
  mid-calibration ends the session saying it is left uncalibrated, and so does
  any session that left it so earlier (a failed undo). A Stop pressed just
  before a disconnect is still carried out. **Tested against the virtual arm
  only.**
- Studio: calibrating and checking the arm, in the Arm card. A real arm
  connects without its calibration file too (uncalibrated; "×" forgets a
  remembered file), and the card then offers to calibrate it or to write a
  saved file to its motors. The wizard follows LeRobot's steps (the arm goes
  limp, every joint to its middle, each joint to both stops, finish), with
  each joint's recorded travel on a gauge; finishing is offered once every
  joint has moved 10° or more. The check takes each joint to both stops again
  and reads each stop's error, naming a horn that slipped by whole teeth. On
  the virtual arm a hand moves the joints (low · mid · high per joint, or all
  at once). On a real arm, calibrating, and a check while the arm holds, ask
  for a second click: the arm goes limp. A finished calibration is kept in the
  app's data folder at once; the card asks to save it elsewhere, and asks
  twice before disconnecting from one that is in no file. The doctor's button
  is now "Doctor" (the check is the calibration's).
- Studio: moving the real arm, safely. A calibrated arm under torque on is
  moved by holding a joint's − or + in the deck (the UI renews the press every
  0.1 s; one not renewed for 0.3 s ends); letting go stops it, as do the
  pointer leaving the button, a context menu, the window losing focus, a
  hidden tab, Stop and torque off. It stops at its last goal, which the
  joint lags a little (on the virtual arm under 1° at 30°/s, about 2° at
  90°/s). Speed 30°/s to start, 5 to 90°/s on a
  slider; the servos themselves are capped. No goal goes within 3° of a
  joint's recorded stops or past the model's limits; a joint resting on a
  stop may stay or come in, never go further out. A joint 10° or more from
  where it was sent (an obstacle) stops the jog, and the arm is held where it
  is until Clear. A motor that lets go by itself (an overload trip) while
  no jog moves keeps the jog off until the torque is turned on again, a
  failed read in between included; mid-jog, the jog's next goal may turn it
  on again before it is seen (unverified on a real servo), and the 10° check
  is the stop. Torque off, a calibration and disconnecting put the servos back
  to their top speed, for whatever drives them next, once each holding one
  is held where it is (a hold that fails leaves the cap in). **Tested against
  the virtual arm only**; the 10° is a placeholder until a real arm's sag
  under load is measured.
- Studio: going to a saved pose, or home, on the real arm. With the arm under
  torque on, each pose in Motion has a Go to button, and the deck a Go home
  button: held, the arm joints head for the pose on one straight line in joint
  space (the joint farthest off at the jog speed, the others in proportion, all
  arriving together); let go, the arm stops where it is, as a jog does. The
  gripper stays as it is. A joint the pose takes past its soft limits stops at
  them, and the deck names it. The move is not checked for collisions. **Tested
  against the virtual arm only.**
- Studio: running a plan on the real arm. In Motion, with the arm read, each
  pose has a Plan button and the deck a Plan home: a jerk-limited joint move
  from where the arm is, the gripper held where it is. The plan plays as a
  see-through arm (the solid one stays the arm's reading) and is checked for
  the arm hitting itself on the way: at its start, its end, and every degree
  of travel between; a plan that starts where the arm already reads as
  touching itself (a parked arm can) says so, to jog it clear first. Run, held,
  moves the arm along the plan's path at the jog speed (its fastest joint at
  that speed, never faster than the plan's own timing); let go, it stops, and
  held again it goes on from there. A run starts only within 2° of the plan's
  start and goes on only from its own path; a joint past the soft limits, a
  plan that stopped short, or one that moves the gripper is refused. The Run
  bar shows how far along it is and the time left, and says before a press,
  in the session's own words, when the arm is no longer where a hold could
  start or go on (moved off by a Go, a jog, a hand). **Tested against the
  virtual arm only.**
- Studio: what the arm did while Run was held. The session logs, every tick of
  a run, where each joint was sent and where it read (up to 60,000 reads, then
  it says the log is full). As a hold ends, the Motion deck's card turns from
  Last plan to Last run: the joint that fell farthest behind where it was
  sent (its largest gap and RMS), and how long Run was held; Details puts
  every joint (the gripper, held, too) where the poses were, with when each
  gap was largest, beside one joint's sent and read angles over the time
  held, the largest gap marked; Export saves every read as a .csv table or
  .json, while its plan is still on the arm.
- Studio: a key held on a hold button (Space or Enter on Jog's −/+, Go to,
  Run) has its repeats and release caught wherever the focus went. Holding
  with a key and clicking Stop meanwhile left the focus on the Arm card's
  button, which by then read Clear stop, and letting the key go pressed it:
  the Stop undid itself (unreleased: the real-arm jog buttons came after
  0.4.1). Stop and Clear stop also ignore key repeats, and the deck and the
  Arm card say that an arm holding since a Stop needs Torque off, then on,
  before it moves.
- Studio: dragging the real arm's tip. In Jog, with the arm under torque on,
  the tip handle shows again, and dragging it moves the arm, hold-to-run: from
  drag start to drag end the arm follows the dragged pose at the jog speed,
  through the same limits as a jog, and stops where it is let go (or when the
  pointer is let go anywhere, the window loses focus or the tab is hidden).
  Each drag frame is solved by the governed IK, seeded off the last solution,
  with the gripper locked: a drag never opens or closes it. With five joints
  left, the tip goes where it is dragged and turns only as the arm must
  (position first: `solve_ik_governed` takes `positionFirst`; a sideways drag
  turns the tip with the pan). A frame that would swing an arm joint more than
  20° (IK flipping to another branch near a singularity) is not followed, and
  the Arm card says so; and the target never leads the arm itself by more than
  30° on a joint (frames that add up, a drag faster than the arm, a joint held
  at its limit wait until the arm catches up), so a let-go arm goes at most
  that far on its own. The arm follows the moving target at the target's own
  pace (each new target paced to arrive after the next one is due, never
  faster than the jog speed), not in bursts of the full speed with stops
  between. **Tested in parts:** the IK on the SO-101 model, one
  hold retargeted on the virtual arm, the drag logic and its wiring in unit
  tests, and the drag driven in the running app (Linux, virtual arm); not on
  a real arm.
- Studio: Cartesian jog. In Jog, the Tool card has x−/x+/y−/y+/z−/z+: held,
  the tool moves along that base axis, aiming at 50 mm/s for the 30°/s jog
  speed (in proportion to the Speed slider). With the real arm under torque
  it is the arm, hold-to-run, through the tip drag's path (governed IK
  position first, the gripper kept, the 20° jump guard and the 30° leash,
  the same limits);
  with no arm, the model is posed. Each step is the pose at the press moved by
  speed × time held, counted in timer ticks, so a slowed window moves it
  slower, never further. **Tested in unit tests and driven in the running app
  (Linux, virtual arm and the model; there 34 mm/s, as the test VM's timers
  run slow); not on a real arm.**
- `caliper-hal` (`feetech`): `So101Calibration::soft_limits`;
  `OutsideLimits::HoldOrInward` on `SafetyConfig`; `SafetyMonitor::lag` and
  `set_ceiling`;
  `FeetechBackend::set_speed_cap` / `release_speed_cap` (the servos' goal
  speed); `SafetyBackend::into_inner`, and `set_speed_cap` on a gated SO-101
  (one cap for the gate and the servos).

### Changed (breaking)
- `caliper_hal::SafetyConfig` has a new public field, `outside:
  OutsideLimits`: what the monitor does with a joint anchored outside its
  position limits. A struct literal must add `outside:
  OutsideLimits::WalkIn` (the behaviour so far); `SafetyConfig::from_model`
  sets it.

### Fixed
- Studio: the arm could go on for seconds after a hold button held by Space or Enter was
  let go of, on a computer that draws the window slowly (8 s held: 7 s on, on Linux without
  a graphics card; by the mouse 0.13 s). The key's repeats lined up at the page, and its
  release after them. On Linux they no longer reach the page, and everywhere a hold ends
  once its keys arrive 0.3 s late.
- `caliper-dataset`: a feature with one element (a gripper, say) was stored as a
  list of one, which LeRobot cannot load. It is a plain column now; editing an
  older dataset converts it.
- `caliper-dataset`: editing a dataset no longer drops what a killed recording
  left under `data/`; it used to go with the original folder.
- `caliper-dataset`: deleting episodes takes their pixels out of the cameras'
  numbers in `meta/stats.json`, when `meta/episodes` has such numbers for all
  the others.
- `caliper-dataset`: merging or splitting an episode more than 17 minutes long
  could move timestamps by over 0.1 ms, and LeRobot then refuses the frame.

- Studio arm (from a Gemini review of #69–#74):
  - A plan's load with a joint it does not drive is refused when the arm has
    no reading to check that joint at, not left to the session's answer (a
    gate made in between would not have refused it).
  - Plan with a joint it does not drive read past its limit (a gripper, say)
    says so ("joint 6 reads -17.2°, past its limit … jog it in"), not the
    motion planner's "configuration outside joint position limits at dof 5".
  - The torque button: a key held down while another key's click asks "Let go?"
    does not answer it when let go.
- Studio Run bar: a Run press refused because Stop was latched no longer
  keeps saying "Stop is latched" after the Stop is cleared; it says what
  blocks the run now (found driving the app, 12 Dec).
- Studio arm: a plan whose collision check ends after a newer plan was
  asked for is not loaded, even when the newer one was refused; before, it
  replaced the plan on the arm and its run report.
- Studio Graph: a node's run error is shown on its node again (marked, its
  message in the tooltip, "node seq: …" in the banner). The error went out
  with a `node_id` field the Studio did not read, so only the banner showed it.
- Collision: a link on a root joint is adjacent to the base, like any parent
  and child link, so the pair is no longer checked. The SO-101's shoulder sits
  on the base motor: with the pair checked, every pose collided, Simulate's
  "Check collision" always showed `base_link ↔ shoulder_link`, and "Plan to
  home" failed with "start configuration is in collision". Links further from
  the base are still checked against it.

## [0.4.1] — 2026-12-07

### Changed
- Studio: on windows 1100 px wide or narrower, the Conditioning card folds
  to its status line and gauge (plus the way-out note near a singularity),
  so it covers less of the 3D view; the chevron unfolds the full card.

### Fixed
- Studio Data mode: episode charts often showed only axes and a grid, with
  no lines and no time labels. The split-cursor repaint, which also runs
  when a chart first appears, reset the chart's time range before the plot
  had one; it now only repaints. Switching from a short episode to a longer
  one no longer keeps the short episode's time range.

## [0.4.0] — 2026-12-06

### Changed
- **Caliper Studio redesign.** A mode rail on the left (Jog, Motion,
  Simulate, Graph, Data; `⌘1`–`⌘5`), a full-width 3D view, and a joint deck
  under it: one horizontal jog bar per joint, in two columns, with −/+ nudge
  buttons (hold to repeat), a step picker (0.001 / 0.01 / 0.1) and a typed
  value that takes units (`45°`, `12 mm`). In a live Simulate session the bars
  edit the hold target, and each bar marks the measured position.
- **Dark and light themes.** Studio follows the system until you pick one with
  the ☀/☾ switch; the 3D scene, the charts, the graph editor and the native
  title bar follow too. One amber accent; problems are red.
- A new app icon: the rail's caliper mark, amber on a dark tile.
- Asset doctor: a finding repeated on several links folds into one row
  ("Same for L2 · L3 …") when the message, the hint and the repair match.
- The guided tour's card sits next to the control it points at.
- Floating panels (⌘K, the graph's node list, the tour) are opaque: WebKitGTK
  draws no backdrop blur.

### Fixed
- Update chip: a 30-minute download timeout with live progress
  (`updating 42%`); a double click no longer starts a second install;
  permission and read-only errors say what to do; a failed check no longer
  claims to be offline. The session is saved after the verified download,
  right before the install.
- AppImage: the relaunched app no longer keeps the old AppImage's runtime and
  mount alive (inherited descriptors are set close-on-exec at startup).
- Studio: a −/+ button held while the deck locked (playback, Simulate) no
  longer resumes jogging once the deck unlocks.
- Studio: left-truncated path boxes keep their leading `/`.
- Studio: the 3D environment map's render target is freed with the scene.
- Studio: a graph node added where nothing near is free lands below the
  others instead of on top of one.

### Added
- CI: a first-frame smoke gate (logged once three.js has drawn a frame), and a
  manual end-to-end Linux self-update test against the live release.

## [0.3.1] — 2026-12-06

### Added
- **Caliper Studio for Linux (x86_64)**: an AppImage and a `.deb` (Ubuntu
  22.04+, Debian 12+), with the MuJoCo contact sim bundled. Both update
  themselves from the release manifest: the AppImage replaces itself in place;
  the `.deb` installs through the system password prompt. CI builds them on
  Ubuntu 22.04 and checks them in clean Ubuntu 22.04 / 24.04 and Debian 12
  containers (the UI mounts, WebGL starts, the bundled `libmujoco` is the one
  loaded).
- A real-arm sample, the **SO-101** (TheRobotStudio's SO-ARM100 model,
  Apache-2.0; meshes decimated, attribution in `oracle/fixtures/robots/so101/`).
  It is now the default sample; `showcase6` is still in the list.
- When WebGL2 cannot start, Studio says so ("3D view unavailable", with the
  fix for the platform) instead of showing an empty viewport. On Linux it
  first checks that the system's OpenGL ES library loads: without it,
  WebKitGTK's page process aborts on the first WebGL request. If the 3D view
  crashes for any other reason, the viewport shows the error and a button to
  redraw it; the rest of the app keeps working.
- `scripts/verify_updater_sig.py` checks every entry of an update manifest
  against the signing key the app ships with, before the manifest is uploaded.

### Fixed
- Studio: the flickering disc at the robot's base. The synthetic base plate
  was drawn on top of the robot's own base geometry (for `showcase6` the very
  same cylinder), and the two z-fought; the grid also shared their bottom
  plane. The plate is now drawn only for a root link without geometry, the
  grid sits just below the floor, and the camera can no longer orbit under it.
- Studio: the cyan joint markers are drawn only on links without their own
  geometry; on the SO-101 they covered the real motors.
- Studio: shortcut labels read `Ctrl+…` on Linux (`⌘` stays on macOS); the
  keys themselves always accepted both. The palette and graph-editor glyphs
  follow suit.
- Studio log: `dropped_meshes` no longer counts a mesh reused by several links
  as dropped.
- `caliper_learn.profile`: `profile_rollout` takes an optional `clock` (a
  nanosecond counter, `time.perf_counter_ns` by default). Its tests now run on a
  deterministic clock; on loaded CI runners, scheduler noise used to fake or
  hide the latency spikes they assert, and they failed now and then.

## [0.3.0] — 2026-12-05

The entries under "Changed (breaking)" break the API, hence a minor release
(see the stability contract).

### Added
- Doctor finding **A017** (Warn, auto-fixable with `compute_inertials`): a
  fixed link that carries geometry but has no `<inertial>`, so its weight is
  silently ignored. It used to share code A001 with the moving-link error.
- Python `model_to_mjcf(..., hull_meshes=True)` exports convex-hull (mesh)
  colliders, as the CLI's `mjcf --hull-meshes` does.
- Studio keeps unsaved sim props and the graph canvas across a quit or
  relaunch: they are saved as a draft as you edit, and restored when the same
  robot (and task file) is reopened at startup.

### Changed (breaking)
- `caliper_hal::Gains` has one set of gains per mode: `velocity_kp` (1/s),
  `torque_kp` (1/s²) and `torque_kd` (1/s). The shared `kp`/`kd` meant
  different units in each mode. `Gains::torque(kp, kd)` builds torque gains;
  the defaults are unchanged. The CLI's `--kp/--kd`, the graph `Control` node
  and Studio set the torque gains, as they did before.
- `caliper.Recorder` is now the LeRobot **v3.0** writer (the same class as
  `RecorderV3`). The v2.1 writer is renamed `caliper.RecorderV21`; it still
  warns, and goes after the 0.3 series. `caliper_learn` `collect_demos` and
  `rollout_policy(record_to=...)` write v3.0, so `collect_demos` now refuses a
  folder that already holds a dataset.
- `caliper_hal::Error` and `caliper_dynamics::DynError` are
  `#[non_exhaustive]`. New variants: `Error::Overrun` (a paced run fell
  behind; it was `Error::Backend("control loop overran: …")`) and
  `DynError::StepBudget { needed, max }` (it was `DynError::Diverged`).
- `caliper_kinematics::path_report` and `lint_path` return
  `Result<_, PathInputError>`: rows or limit arrays that do not fit the model,
  or a frame index it does not have, are errors. They were `debug_assert`s,
  unchecked in release builds.
- `RobotBackend::real_time()` has no default: every backend must say whether
  it drives hardware in wall-clock time.

### Fixed
- Datasets whose `meta/info.json` stores a feature's `fps` as a float (`10.0`,
  as `lerobot/pusht` on the Hugging Face hub does) now open; before, every
  reader and the dataset doctor failed to parse them. A fractional fps is
  refused with a clear error.
- Torque mode refuses a backend that reports no joint velocity. Before, the
  missing velocity was taken as zero, which silently dropped the damping term.
- Dataset reader: a `tasks.parquet` whose `task_index` values are not exactly
  `0..n` is refused. Before, a gap shifted later tasks onto the wrong frames
  (`edit` relabelled them). Null cells in the timestamp, index, task and image
  columns are refused instead of being read as fabricated values (the float
  feature columns already were).
- Dataset doctor: one NaN state or action no longer hides the D004 echo
  finding (D016 still reports the NaN).
- Python: `Planner.plan`, `plan_optimal` and `verify` release the GIL, so other
  Python threads keep running during a long search or check.
- Python stub: `Robot.center_of_mass` and `Robot.total_mass` were missing; a new
  test fails if the stub and the binding drift apart again.
- **A massless moving link with a massive body welded to it no longer
  disables dynamics.** The body that moves is the link plus everything
  welded below it, so `has_inertia` now asks whether that composite has mass:
  Kinova gen3_lite (massless `end_effector_link`, gripper welded on) now
  simulates and exports to MJCF. The doctor reports such a link as an A001
  Warn (its own weight is ignored) instead of an Error.
- `caliper_learn` closed-loop eval (`VecSimEnv`, `evaluate`) works with
  current MuJoCo Python bindings (3.17 and 4.x). It failed on every robot
  ("compiled as MuJoCo joint type 3, expected hinge or slide": the enum no
  longer equals a numpy int when compared enum-first), and then on
  `MjData.qM`, which those releases removed (`mj_fullM` now takes the data).
  Found by running the Quickstart end to end; its step 9 failed with a plain
  `pip install mujoco`.
- Quickstart: the deploy and eval snippets say to append them to
  `train_tiny.py` (they use its `policy`), and no longer promise the residual
  shrinks (on a 0.2.2 run it grew from 0.50 to 0.88 rad).
- Studio: quitting (Cmd+Q, or closing the last window) during a live session
  now stops it the way Stop does, so an open recording is closed by the app
  instead of the process exiting mid-write. Not covered by an automated GUI
  test.
- Dropping a `ControlLoop` that owns a `real_time()` backend sends the mode's
  hold (an e-stop if the hold fails); before, the last command stayed in force.
  `into_backend()` hands the backend back without one; simulations, a
  backend already disabled or e-stopped, and one whose last command was
  already the hold are left alone.
- A `real_time()` backend in torque mode refuses to arm (and is disabled)
  unless every joint has a finite, positive effort limit; uncapped joints used
  to pass torques through unclamped. A switch to torque mode after arming
  fails the next step (a runner then stops the arm, once). An effort vector
  shorter than the model counts as missing caps.
- `SafetyMonitor::anchored` (so `ControlLoop::new`) refuses a `SafetyConfig`
  with a NaN or inverted (`lo > hi`) position limit, or a NaN velocity or
  effort cap (`SafetyConfig::validate`); infinite bounds still mean "no
  limit". A NaN cap reaching a clamp anyway is refused instead of panicking.
- After `ControlLoop::backend_mut()`, which can command the arm directly,
  dropping the loop sends the hold again even if the last loop command was
  one.
- `SafetyMonitor::new` (which does not validate) no longer panics on a NaN
  or inverted position limit, and `propose` freezes a joint whose position
  limit or velocity cap is unusable. Before, a NaN velocity cap silently
  turned the rate limit off. `ControlLoop` itself refuses to step with such a
  monitor (installed through `with_monitor`), since a feed-forward velocity
  could still move the frozen joint.

### Documentation
- ITA-6 example: `analysis.json` and the figures regenerated on 0.2.2. The
  winner and the README's tables are unchanged; 8 of 36 off-band sweep
  candidates lose one reached pose each.
- CI runs every Python snippet in the README and the book
  (`scripts/check_snippets.py`); it found two that failed as written — the
  repaired-URDF example asserted "clean" (repair leaves non-auto-fixable
  findings such as A005), and the dataset-doctor example passed `~/…`, which
  is not expanded. Both corrected.


## [0.2.2] — 2026-12-05

### Added
- Linux aarch64 (Jetson / Raspberry Pi class) wheels and a source package
  (sdist) on PyPI; every wheel is installed and smoke-tested in a clean venv
  before upload.
- `caliper_spatial::rotation_from_matrix`, `RotationError`,
  `Se3::try_from_rotation_matrix`; `caliper_graph::try_pose_to_se3`
  (`pose_to_se3` is kept, unchanged in signature).
- `ControlLoop::run_paced` with an injectable `Clock` (`WallClock`): wall-clock
  pacing at `dt`, overrun detection (late ticks re-anchor, no catch-up burst;
  beyond `max_late` the run stops with a hold), cancel = settle + hold, and a
  completed run ends with the mode's hold (`PacedOpts::hold_at_end`).
- `RobotBackend::real_time()` (default `false`; the CAN, Dynamixel and remote
  backends return `true`). `run_to`/`run_record`/`run_stream` refuse such a
  backend: they step back to back, with no pacing.
- `SafetyMonitor::propose`/`commit` (`gate` = both) and
  `SafetyMonitor::anchored` (validated, unclamped anchor).
- `ControlLoop::hold` and `ControlLoop::stop_after_error`.

### Changed
Safety and correctness fixes that change visible behaviour. The stability
contract allows them in a patch ("a bug is not an interface"): each one was a
way to damage hardware or lose data.
- The unpaced runners (`run_to`, `run_record`, `run_stream`) refuse a
  `real_time()` backend (CAN, Dynamixel, remote): they ran as fast as the bus
  answered, not at `dt`. Drive hardware with `ControlLoop::run_paced`.
- A runner whose tick fails now sends the mode's hold before returning the
  error (before, the last command stayed in force). A completed `run_paced`
  settles and holds; pass `PacedOpts { hold_at_end: false, .. }` to chain runs.
- `SafetyBackend::enable` and `clear_estop` read the arm's state to re-anchor
  the rate limiter, and fail (staying disabled / e-stopped) when it cannot be
  read or is not finite.
- A new v3.0 dataset writer refuses a folder whose `meta/` or `data/` already
  holds files, so a crashed recording is never written into. Python
  `RecorderV3` commits after every episode by default
  (`commit_every_episode=False` for bulk generation).
- Timestamps must strictly increase within an episode (v3.0 and v2.1
  writers); repeated or backwards timestamps are rejected.
- `try_pose_to_se3` rejects non-finite entries and a bottom row other than
  `[0, 0, 0, 1]`.

### Deprecated
- Python `caliper.Recorder` (LeRobot v2.1) now emits a `DeprecationWarning` on
  construction: current lerobot (codebase v3.0) refuses v2.1 datasets without a
  conversion. Behaviour is unchanged; use `caliper.RecorderV3`. The learn
  sidecar's `collect`/`deploy` still write v2.1.

### Fixed
- **Control loop, second pass** (found by an independent review of the merged
  fixes): `ControlLoop::new` disables the backend again when it refuses to arm
  on an untrusted first reading; in velocity mode an arm measured AT a
  position limit gets no outward command at all (neither feed-forward nor a
  P term toward a target the limiter has not yet walked back inside); a
  non-finite velocity/acceleration feed-forward counts as zero instead of
  being clamped to full speed; `run_paced` spaces writes from the END of each
  step, so a slow read followed by a fast one can no longer put two writes
  ~1 ms apart (a step longer than `dt + max_late` is an overrun); a completed `run_paced` settles (as on a cancel) before its end
  hold, so a torque-mode arm does not coast.
- **Resuming after an e-stop or a release no longer pulls the arm back.**
  `SafetyBackend::clear_estop` and `enable` re-anchor the rate limiter at the
  MEASURED pose (an untrusted reading keeps the e-stop latched / the backend
  disabled); before, the next target was rate-limited from the pose before
  the stop, so an arm moved by hand meanwhile was driven back toward it. New:
  `SafetyMonitor::reanchor` (Python: `reanchor(q)` and `clear_estop(q=None)`)
  and `JogSource::reanchor`.
- **`try_pose_to_se3`** also rejects a non-finite entry anywhere (a NaN
  translation used to pass) and a bottom row other than `[0, 0, 0, 1]`.
- **Dataset writer, failed seals**: if a data file cannot be sealed (disk
  full, I/O error) its episodes are dropped from the writer and the error
  says so, instead of a later commit, `finalize` or `Drop` publishing
  metadata that names a missing file; a failed roll never reopens (truncates)
  that file's path. Each per-episode commit now writes every meta file first
  and renames them back to back, so a kill mid-commit has a window of a few
  renames instead of the time it takes to write the metadata.
- **v2.1 `Recorder`**: a metadata append that fails part-way is cut back to
  the old length, so the retry does not append after half a row; a metadata
  failure after the episode's data was written says that the next
  `finalize_episode()`/`close()` writes it.
- **Studio**: a policy that fails mid-drive while the driver is stuck writing
  to it (the child stopped reading) is now killed after the grace period, and
  the drive ends with its `error` event without anyone pressing Stop.
- **Half-turn target rotations** (e.g. a tool-down grasp, `diag(-1, 1, -1)`)
  were converted with nalgebra's iterative `UnitQuaternion::from_matrix`,
  which can stall at the identity. Numeric `ik` could then report
  `success=True` with the wrong orientation, and `analytic_ik` could return
  `[]` for reachable poses or tool-up branches (180° off, position exact).
  Every pose entry point (Python, CLI, graph, Studio) now uses the new
  closed-form `caliper_spatial::rotation_from_matrix` (SVD projection onto
  SO(3)); slightly non-orthonormal bases are still projected.
- Pose inputs with a non-finite, rank-deficient or reflecting rotation block
  are rejected with an error instead of being silently projected.
- Python pose inputs whose homogeneous row is not `[0, 0, 0, 1]` (typically
  row-major `fk()` output passed back in) raise `ValueError` with a transpose
  hint instead of solving for a different target.
- `analytic_ik` at a wrist gimbal (q5 = 0 or π) now picks a q4/q6 split that
  keeps both joints inside their limits, instead of dropping the branch when
  the default split pushed q6 past a stop.
- `analytic_ik` with the wrist centre on the base axis (zero shoulder offset)
  returns verified branches (seeded q1 first) instead of `[]`.
- `caliper_learn.data.load_episodes` (and so `make_datasets`, the Quickstart's
  record → train step) opened every dataset with the v2.1 `DatasetReader`, so
  the v3.0 datasets written by `RecorderV3`, `collect_sim`, `caliper record`
  and Studio teleop failed with `backend error: No such file or directory`.
  It now picks `DatasetReaderV3` or `DatasetReader` from
  `meta/info.json`'s `codebase_version` (new helper `open_reader`), and an
  unknown version is a clear `ValueError`.
- Policies trained with `device="mps"`/`"cuda"` crashed in `predict`
  (CPU inputs against device weights). `predict` of BC-MLP, ACT-lite and the
  diffusion head now runs on the policy's device (new `Policy.device`); the
  diffusion head keeps its CPU generator, so samples match across devices.
- `load_checkpoint` now uses `torch.load(weights_only=True)`; checkpoints
  store `torch_version` as a plain string, and older ones (TorchVersion
  object) still load.
- **Massless fixed frames no longer disable dynamics.** A fixed link without
  `<inertial>` (a ROS-Industrial `tool0`, a sensor mount) is massless per
  URDF and now folds in as zero mass; only a massless *moving* link still
  sets `has_inertia = false`. Asset doctor `A001` follows: no finding for a
  geometry-less fixed frame, `Warn` for a fixed link that has geometry,
  `Error` for a moving link (unchanged). The zoo's `panda` (massless
  `panda_link8` / `panda_hand_tcp` frames) now has dynamics and reports only
  `A003`.
- Python `Simulator`: `rollout(sample_dt > dt)` (e.g. 50 Hz sampling) and
  `substeps > 64` failed with a false "simulation diverged". Sample intervals
  are now integrated in pieces of at most `dt` (identical to fine sampling),
  the step budget grows with `substeps`, and the engine's substep count
  tolerates the few-ulp rounding of `dt / (dt / n)` (which demanded n + 1
  substeps for e.g. n = 114). A non-finite or non-positive
  `dt` is a `ValueError` instead of a silent fallback to 1 ms.
- `lint_path` (and every call taking `MotionLimits`) with limits of the wrong
  length raised a Rust panic across PyO3; it is a `ValueError` now.
- `calibrate_joint_offsets` takes the regularizer as `lambda_=` (the name the
  type stub already used); `**{"lambda": x}` still works.
- `retime_time_optimal` / `Planner.plan_trajectory` with a coarse `dt` cut
  corners off the planned path (0.5 rad at `dt = 3`), stretched the duration
  (3.2 s for a 3 s move at `dt = 0.4`) and could report `qd = 0` mid-move.
  The knot grid is now no coarser than `dt`, has at least 32 knots per
  segment (never finer than 1 ms unless `dt` is), and ends exactly on the
  true duration.
- Capsule–capsule distance used an absolute "parallel" threshold on a
  length⁴ quantity, so segments around 1 mm were all treated as parallel
  (0.51 mm reported for a 0.1 mm gap); the test is now relative.
- Dataset crash safety. A `RecorderV3` (or Studio teleop) session that was
  killed lost every episode: `meta/` was written only at `close()`. Each
  finished episode is now committed to disk (data file sealed, `meta/` rewritten
  atomically), so a kill loses only the open take. Not fsynced: covers crashes
  and kills, not power loss. Rust: opt-in via
  `DatasetWriter::set_commit_every_episode(true)`. Each commit rewrites the
  episode table, so bulk generators pass `RecorderV3(...,
  commit_every_episode=False)` (the learn sidecar's `collect_sim` and
  `coverage_gen` do) to keep the packed layout written at `close()`.
- A new v3.0 writer no longer writes into a crashed recording: a folder whose
  `meta/` or `data/` already holds files is refused, not only one with
  `meta/info.json`.
- Repeated or backwards timestamps within an episode are rejected (v3.0 and
  v2.1). Offline edit ops still replay old datasets verbatim.
- Legacy v2.1 `Recorder`: rejects NaN/Inf timestamps and values, keeps the
  buffered episode when its parquet write fails (the call can be retried), and
  commits `meta/` after every `finalize_episode` (new rows appended, so the
  cost per episode stays constant).
- A rejected (collision) or failed position command no longer advances the rate
  limiter's anchor, so the next command can no longer jump several `vmax·dt`
  steps. Same in `ControlLoop::step`: the anchor moves after the write.
- `SafetyBackend` now caps torque commands at the effort limits.
- `ControlLoop::new` refuses a non-finite initial state; an arm starting
  outside a position limit is walked back at `vmax` instead of being commanded
  straight to the limit. Measured state and computed commands are checked for
  NaN/Inf every tick.
- A target clamped at a position limit no longer keeps pushing past it through
  its velocity/acceleration feed-forward.
- An error inside `run_to`/`run_record`/`run_stream` now sends the mode's hold
  (and latches the e-stop if that fails too) instead of leaving the last command
  in force.
- Studio: the sample robots now ship inside the app bundle (`bundle.resources`)
  and are found there at runtime. Installed apps used to look for them at the
  build machine's repo path, so the samples dropdown and the tour's "start
  from a sample" step failed for everyone who downloaded the app.
- Studio: saved poses survive Reload, switching robots and restarts. They are
  kept per robot file in `<app data>/poses.json`; an unreadable file is never
  overwritten.
- Studio: the session now includes the open task file. A restart or an update
  relaunch reopens the task (robot, props, zones, success predicate as saved
  in the file), then restores pose and mode. Before an update relaunch the
  session is written immediately, and Studio asks first when a live session
  is running.
- Studio: graph saves (`save_graph`, Export…) and the pose book write to a
  `.partial` file and rename it into place, so a failed write (disk full)
  leaves the previous file intact instead of truncated.
- Studio: the robot file picker no longer offers `.xml`. The backend loads only
  `.urdf`/`.xacro`, and an `.xml` pick was refused only after the current robot
  and live session had been dropped.
- Studio: stopping a policy no longer hangs when the policy process stopped
  reading its input. The driver blocked writing to the full pipe, so Stop (and
  every live command waiting on the session) hung. Stop now kills the child
  after the grace period plus a second.

### Documentation
- Corrected docs that disagreed with the code:
  - `move --time-optimal` (not `--topp`);
  - `ik` needs `--seed`;
  - `graph run`;
  - the real `RandomizationSpec` field names;
  - `autopsy` takes a dataset root;
  - Studio is a workspace member;
  - MJCF hull meshes are opt-in via `--hull-meshes`;
  - the release dmg is notarized;
  - Studio's launch-time update check;
  - which oracle gates skip in CI;
  - what is (not) verified for the Studio GUI.

## [0.2.1] — 2026-07-30

### Added
- **Auto-update**: Studio checks the signed `latest.json` on the newest
  GitHub release shortly after launch (minisign signature verified against
  the public key baked into the app before anything is trusted) and shows an
  `update vX ⟳` chip in the toolbar; installing is strictly click-to-consent
  and relaunches in place. Offline or unreachable-endpoint checks degrade to
  a log line, never an error.
- **Policy-in-the-loop bridge**: Studio's live session can be driven by a
  trained policy from a python env you point it at ("connect policy…" in the
  Live block). Studio spawns `caliper-learn drive CKPT --urdf …` and speaks
  a pure-JSON stdio protocol (obs out at a configurable rate, default 20 Hz;
  actions in, latest-wins, clamped to joint limits, limitless joints never
  clamped); the sim thread never blocks on the child — a one-slot latest-wins
  observation bus feeds a dedicated driver/reader/stderr-pump thread trio,
  and a wedged or dead python ends the drive loudly while the sim keeps
  running. Human inputs still nudge mid-drive, Space pauses the policy with
  the sim, session end reaps the child (no orphans), and recording during a
  policy drive is deliberately allowed — that's how policy-rollout datasets
  are made. State-based policies only: camera-demanding checkpoints are
  refused at load by name.

### Fixed
- Post-release adversarial review (three independent reviewers over the full
  0.2.0 diff; every finding independently verified before fixing): a
  recording request retried after a >2 s save/finalize could consume the
  timed-out request's reply as its own (requests now carry correlation ids);
  a start/stop race could strand a legitimate-looking empty dataset at the
  chosen root (now reclaimed and removed); an episode-replay bake landing
  after a dataset switch adopted the wrong dataset's clip (now
  identity-fenced); an interrupted live IK drag left orbit controls disabled
  until reload; a double-pressed "start live" could double-start; a stale
  live IK solve could land on a newer session; robot/task/mode changes now
  tear the live session down synchronously instead of waiting for the ended
  event; a partially-failed event subscription could leak a listener; and
  python's `Lifted(ref="absolute").reset` no longer requires the scored prop
  at reset time (cross-face parity with the Rust evaluator, which never did).

## [0.2.0] — 2026-07-30

The human-demonstration-loop release: Studio's Simulate mode grew a live
stepped sim you can drive by hand (sliders, IK gizmo, keyboard, gamepad),
grasp with (an honest weld heuristic), and record from — straight into
native LeRobotDataset v3.0 datasets that load in real lerobot 0.6.0. One
`*.caliper-task.json` describes a manipulation task for every face, with
success predicates implemented twice (Rust + Python) and pinned to parity.
Data mode replays episodes on the 3D robot and renders `caliper-learn`
verdicts. Plus: a convex-hull orientation bug that was silently degrading
48% of real robot collision meshes is fixed, mesh-robot loads are 3–6×
faster, video metadata is native in the Rust writer, and CI watches the
newest lerobot monthly.

### Added
- Native **LeRobotDataset v3.0** writer + reader (`caliper-dataset`), exposed
  on all faces (`RecorderV3`/`DatasetReaderV3`, `caliper record`/`replay` with
  auto-detection); our recordings load directly in lerobot 0.4.4.
- Dataset **edit ops** — delete/split/merge episodes + a tags sidecar — and a
  Studio **Data mode** (episode table, channel plots, thumbnails, edit bar).
- **Policy runner**: deploy lerobot ACT hub checkpoints inside caliper's
  control loop, safetensors-only, offline, with the safety monitor live.
- **MuJoCo contact simulation** (optional `mujoco` feature, off by default):
  `caliper-sim-mujoco` crate, MJCF export (`caliper mjcf`, hull-mesh assets),
  a HAL backend so the existing control stack drives contact sim unchanged,
  Studio contact-sim mode with free props, and the dylib bundled in the app.
- **Image features** in datasets (lerobot-exact arrow layout), a headless
  sim-camera collector (offscreen deterministic renders → v3.0 image
  datasets), and a **vectorized sim env** (`VecSimEnv`, gymnasium-vector
  semantics without gymnasium).
- **Doctors**: URDF asset doctor (A-codes, opt-in repair incl.
  inertia-from-mesh), dataset doctor (D-codes, 15 pre-train diagnostics), and
  a trajectory linter (T-codes) — on CLI (`caliper doctor`, `caliper data
  doctor`, `report --strict`), Python, and Studio.
- **Verdicts** for trained policies: seeded eval harness (E-codes, Wilson-95
  aggregates), latency profiler (L-codes, chunk-aware p95), policy autopsy
  (P-codes incl. normalization/cadence mismatch), and a `caliper-learn`
  console script with `--json`.
- OLP-style cycle-time + path-quality **`caliper report`** (`--json`,
  `--strict`) on all three faces.
- Vendored minimal **xacro expander** (pure Rust subset; unsupported
  constructs fail loudly) — `.xacro` files load directly.
- Unified **pose convention** on the Python face (4×4 column-major everywhere)
  and lerobot/robomimic interop exporters.
- Release engineering: GitHub Pages docs deploy, tagged-release wheels
  (macOS arm64 + manylinux x86_64), version-consistency gate.
- Benchmark harness `scripts/measure_lightweight.sh` (+ tests) and three new
  book pages: *Lightweight, measured*, *Stability contract*, *Headless CI
  recipe*. This changelog.
- **Robot zoo**: `caliper fetch <name>` / `--list` materializes a vendored real
  URDF (Panda / SO-101 / SO-100 / Gen3 lite) with license attribution; each
  entry's expected doctor-error set is documented and test-pinned.
- **Studio first-run tour** (dismissible 6-step overlay + palette "Show tour")
  and a *Zero to moving in 10 minutes* quickstart with commands verified
  against the real surfaces.
- **Data factory** (`caliper_learn`): domain randomization (`RandomizationSpec`,
  CI-diffable seeded draws, `VecSimEnv(randomization=)`), a coverage generator
  closing the dataset-doctor → generator loop (`caliper-learn coverage`), and
  MP4 **video** dataset features (`caliper_learn.video`, lerobot-exact encode,
  real round-trip).
- **Contact materials** (`Rigid`/`Rubber`/`Foam`/`Steel`/`Wood`/`Custom`
  presets), a contact **stability linter** (`C001`–`C003` with concrete fixes),
  and a convex-decomposition seam (identity impl) — `caliper-sim-mujoco`.
- Build-program audit page and Data-factory chapter; capability matrix updated
  for the zoo, materials, randomization, coverage, and video.
- **Studio live sim session** (Simulate mode): a background thread steps the
  contact sim (MuJoCo — props + live contact count; the builtin gravity
  integrator in MuJoCo-free builds) at a fixed 1 ms timestep with a PD hold
  target, streaming state to the viewport at ~60 Hz, with Start Live / Pause
  (a freeze, not a de-energize) / deterministic Reset (full MuJoCo reset,
  warmstart included) / Stop. Bake-then-replay stays for reproducible clips
  and the stability lint. First phase of the human-demonstration-loop
  program.
- **Studio live-session input layer**: the live sim is drivable by hand —
  joint sliders edit the PD hold target (measured pose drawn as a ghost tick,
  so servo lag is visible), the IK gizmo retargets the tip live, `[`/`]`
  select a joint and `-`/`=`/arrows jog it, a gamepad drives the tip in
  cartesian (0.15 deadband, cubic response; A pauses, B resets), and Space
  freezes/unfreezes. One target update per rendered frame; inputs write only
  the hold target, never the streamed pose, so input and stream cannot fight.
- **Studio teleop episode recording**: record takes from a live session
  straight into a native LeRobotDataset v3.0 — capture happens in the sim
  thread at exact tick decimation (default 50 fps from the 1 kHz loop), with
  per-episode task labels, stop-and-save / discard, an episode counter,
  finish-dataset, and open-in-Data. Pause freezes capture into the same take;
  reset discards the take (a reset invalidates the demonstration); ending the
  session finalizes the open dataset. Verified end-to-end: a Studio-recorded
  dataset loads in real lerobot 0.6.0. Adds an additive
  `DatasetWriter::discard_buffered` to `caliper-dataset`.
- **Gripper channel + weld attach-on-grasp** (live session): gripper joints
  auto-detect by joint *or child-link* name (mimic joints skipped; explicit
  override supported), open/close rides the same PD hold target as every
  other input (`G`, gamepad X, or the panel button), and closing on a
  touching prop welds it to the attach link with its relative pose captured
  at activation (snap-free, measured < 1 mm) — the standard sim-teleop
  heuristic, labeled as such, not finger physics. Opening releases; reset
  releases and reopens. New `caliper_model::gripper` detection module, MJCF
  inactive-weld emission behind `MjcfOptions::attach_link`, runtime weld
  (de)activation on `MujocoSim`.
- **Success predicates** (`caliper_learn.success`): `Lifted` /
  `PlacedInZone` / `AllOf` / `AnyOf` with an exact JSON round-trip schema;
  `VecSimEnv(success=…)` reports `info["success"]`/`info["final_success"]`
  per the final-observation convention; the eval harness scores
  predicate-based success (wilson intervals unchanged) and the autopsy
  verdict names the criterion. En route, the vectorized env's dof addressing
  became name-resolved — a prop free-joint in `extra_xml` previously landed
  *before* the robot in qpos order, so scene props would have silently
  received the arm's commands; props now also render in image observations.
- **Episode replay in Data mode**: a dataset episode's recorded joint rows
  play back on the docked 3D robot (the take's own positions through the
  loaded robot's FK — velocities are not invented), with an in-panel
  frame-accurate transport; dataset-doctor findings that know an instant
  (`D006`/`D010`/`D011` now carry frame locations) jump the robot straight
  to that pose, landing paused. Refuses honestly on ndof mismatch,
  non-finite rows, or >20k frames — never silently truncates.
- **Verdict viewers in Data mode**: `caliper-learn eval/debug/profile/
  autopsy --json` documents open in Studio — success rate with the Wilson
  interval drawn as a bar, per-episode tables, `E`/`P`/`L` findings with the
  doctor panel's severity vocabulary, and the autopsy's verdict line —
  detected by structural fingerprint, tolerant of additive fields, loud on
  structurally wrong files.
- **The task zoo** (`tasks/`): five graduated, solvability-witnessed starter
  tasks on the bundled gripper arm (lift, place, hold-high, sort, precise
  place) covering every predicate kind and four material presets. Difficulty
  was measured (admissible-pose counts from an FK sweep), not claimed; both
  suites assert no zoo task is born solved and every prop is reachable.
- **Convex hull builder fixed** — the incremental hull oriented seed faces
  against the whole-cloud centroid instead of the seed tetrahedron's, so
  bracket/shell-shaped meshes collapsed and fell back to raw point clouds:
  measured across a six-family robot zoo, **48% of real collision meshes**
  (206/430) were falling back; now 3.3%, with 47% fewer collider points and
  mutation-checked containment/support-equivalence tests. Collision
  semantics are unchanged (a support function over a point set equals its
  hull's); MJCF collider output legitimately shrinks.
- **Native video features in the dataset writer**: `dtype: "video"` is
  first-class — the writer emits the `videos/{key}/*` episode columns,
  `info.json` entry, `video_path`, and pixel stats in one pass, with
  coherence gates (span-vs-frame-count, mp4-exists, no orphaned
  registrations). Python still encodes the MP4s; the pyarrow post-write
  bridge (`attach_video_metadata`) is retired from the writing path and
  demoted to a documented repair tool, with a test proving native and
  bridge output are equal down to every `meta/episodes` row.
- **The task artifact** (`*.caliper-task.json`, version 1, under the
  stability contract): one JSON file — robot, scene props/materials, named
  zones, gripper override, success predicate, horizon, fps — consumed by
  every face. Studio's *Open task…* loads the robot, places the scene, draws
  the zones, pre-fills recording, and streams a live `SUCCESS` verdict;
  `caliper_learn.load_task` / `VecSimEnv.from_task` / `caliper-learn eval
  --task` / `autopsy --task` consume the same file; the success predicates
  are implemented in both Rust and Python with a shared parity table
  (knife-edge rows included) run by both suites. Unknown keys at any level
  are rejected loudly. Along the way: `PropDto`/Studio props gained
  `material`, the Python face's `model_to_mjcf` gained a structured `props=`
  kwarg (one source of truth — the Rust prop path), `VecSimEnv` takes
  `props=`, and `MujocoSim` exposes `prop_velocities()`.
- **Faster mesh-robot loads.** Distinct collision-mesh hulls are now computed
  in parallel up front (scoped std threads, no new dependency) and the link
  walk takes cache hits: SO-101 with real meshes loads in 5.0 ms release
  (was 16.3) and 0.42 s debug (was 2.70) — bit-identical hulls, pinned by a
  determinism test comparing the primed path against the serial one.
- **CI: lerobot pairing watch + Linux runtime job.** `pairing-watch.yml`
  runs monthly against the *newest* lerobot from PyPI (unpinned, py3.12) and
  fails on any skipped gate — a moved converter or changed import shape turns
  red instead of silently skipping. The new `linux` job in `ci.yml` runs the
  Rust workspace plus the built wheel + core oracle on `ubuntu-latest` on
  every push.

### Changed
- `caliper record` default dataset format is **v3.0** (was v2.1); the legacy
  layout stays reachable via `--format v21`.
- Python pose-accepting APIs now take the unified 4×4 column-major convention
  (flat-12 row-major grandfathered only in `plan_to_pose`).

### Fixed
- 1-ulp overshoot in motion `sample_grid` (last knot now lands exactly on the
  profile duration).
- MOVE_C long-way-arc geometry (a >360° sweep is now impossible by
  construction) — shipped in 0.1.0, noted here for visibility.

## [0.1.0] — 2026-07-02

First public release: the entire phase build (0–8) plus the hardening waves,
shipped as a signed `.dmg` (Caliper Studio), a CLI, and a Python package built
from one Rust engine.

### Added
- **Phases 0–2**: URDF → frozen model, FK, geometric Jacobians, SE(3) screw
  math; DLS/LM IK + closed-form analytic 6R IK; singularity analysis.
- **Phase 3**: jerk-limited S-curve motion (MOVE_J/L/C), waypoint retiming,
  time-optimal (corner-stop TOPP) parameterization.
- **Phase 4**: RNEA, CRBA, forward dynamics, semi-implicit-Euler simulator —
  cross-validated against Pinocchio (residuals ≈ 1e-9…1e-15).
- **Phase 5**: real-robot HAL (computed-torque control loop, safety monitor,
  teleop), LeRobotDataset v2.1 record/replay, GJK/EPA collision (primitives,
  capsules, STL→convex-hull meshes), CAN/Dynamixel skeletons.
- **Phase 6**: RRT-Connect / RRT\* / PRM planning, shortcut smoothing,
  collision-aware reachability, CHOMP-style trajectory optimization
  (`caliper-trajopt`).
- **Phase 7**: pure-PyTorch behavior-cloning sidecar (`learn/`), zero lerobot
  dependency; deploy primitives on the bindings.
- **Phase 8**: `caliper-graph` dataflow IR + deterministic executor + Studio
  node-graph editor; graph faces on CLI and Python.
- **Post-phase waves (W1–W9)**: external cross-validation oracles (Ruckig,
  SciPy, NumPy-DLS), proptest fuzz, kinematic calibration (`caliper-calib`),
  vitest headless FE-logic harness, mdBook docs site, criterion benches,
  licensing (Apache-2.0 / CERN-OHL-W / CC-BY).
- **R waves (daily-driver + real robots)**: URDF visuals/meshes/mimic
  rendering in Studio, File→Open + recent files, bounded convex-hull builder
  (mesh-heavy robots load), real-robot URDF corpus cross-validation
  (panda/so101/so100/gen3_lite), ⌘K command palette, logging + panic hook,
  session resume, app icon + "Caliper Studio" identity, lerobot 0.4.4 compat
  contract, first CI-built docs.
- Full-system multi-agent audit + first-principles math re-derivation; all
  face-reachable findings fixed (see `docs/VERIFICATION_REPORT.md`).

[Unreleased]: https://github.com/msannikov03/caliper/compare/v0.4.1...HEAD
[0.4.1]: https://github.com/msannikov03/caliper/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/msannikov03/caliper/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/msannikov03/caliper/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/msannikov03/caliper/compare/v0.2.2...v0.3.0
[0.2.2]: https://github.com/msannikov03/caliper/compare/v0.2.1...v0.2.2
[0.1.0]: https://github.com/msannikov03/caliper/releases/tag/v0.1.0

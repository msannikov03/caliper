# Running a trained policy

You recorded demonstrations and trained a policy with LeRobot. This runs it on the
arm, through the same gate as every other motion, and says what kept it from doing
what it wanted. In Studio it is the **Policy** card; `caliper policy check` looks at a
checkpoint without an arm.

> Tried with the virtual arm and public checkpoints: ACT (on an RTX 5090, a GTX 1080 Ti and
> an M-series Mac), a SmolVLA trained on an SO-101 (on the Mac) and Diffusion (on the RTX
> 5090); the ACT also with two real cameras. No physical arm has been driven by a policy
> through Caliper yet: keep a hand on the power switch the first time.

## What you need

- An SO-101, connected and calibrated, and the cameras the policy was trained with.
- The checkpoint: the folder with `config.json`, the two processor files and
  `model.safetensors` (LeRobot's `checkpoints/last/pretrained_model`).
- A Python that has LeRobot 0.4.4 or newer; as new as the one it was trained with, as an
  older one does not read a newer one's files. Caliper uses it as it is and installs
  nothing. It looks for one where people keep them, and you can choose another.

## Before it moves

1. In **Motion**, open **Policy** (top right) and **Choose…** the folder. At once the
   card says what the policy is and what speaks against it: a
   [list of checks](#what-is-checked) that needs neither Python nor a GPU.
2. Say which of the arm's cameras is which of its. Those of the same name (from the
   **Record** card) are matched; nothing else is guessed. A policy that gets its wrist
   picture where the front one belongs still runs, and does nonsense.
3. **Load**. This starts LeRobot in a process of its own: seconds for ACT, longer for a
   big model. Nothing moves.
4. **What would it do?** It looks once, and the see-through arm shows the whole answer.
   If the arm would be stopped on the way, the card says when and why. Nothing moves.

### Its dataset

If the dataset it was trained on is on this computer, Caliper reads from it what the
checkpoint does not say: the rate, and, if Caliper recorded it, how the arm was calibrated
then. A policy knows poses only as numbers. After a new calibration the same numbers are
other poses, and it will be off by the difference: the card says by how much (F018).

It also has the pictures. **Did a camera move since training?**, under the policy's cameras,
lays the first one over what each camera sees now. Where a table's edge or the arm's base is
double, the camera was moved: put it back until it is not. No number tells of this, and a small shift
is easily overlooked. A camera on the arm sees the same only with the arm where it was then.

It looks at the dataset in the **Record** card, at the folder the checkpoint names, and in
LeRobot's cache, and believes one only if its training numbers agree with the checkpoint's.
One of the same name that has grown since, or only could have, is used for the rate, and you
are asked for the units.

## Running

Hold **Run**. The arm goes slowly to where the policy starts, then does what it says.
Let go, and it stops where it is and holds.

- **Speed** is the most a joint turns. A policy that asks for more goes the same way,
  slower.
- **Actions a second** must be what the dataset was recorded at: at another rate the same
  motion is played too fast or too slowly. The checkpoint does not say, but
  [its dataset](#its-dataset) does. Where that is not at hand, check this yourself.
- **Looks again after** is how many of an answer's actions are done before it looks
  again. Fewer reacts sooner; the next answer is asked for while this one is still played.
  [How long it thinks](#how-long-it-thinks) matters here.
- **Surface** is how far below the table's surface it may send the arm. Pressing on the
  table is part of many tasks.

Every answer is checked as a path before any of it is sent: the arm against itself and
against the table. It is played up to the last pose that is clear, and the card says what
was in the way. Each goal is checked once more for contact just before it is sent, and so is
the straight way to it: between two answers the arm passes beside both paths, and a gripper
that holds a thing is more open than the policy says. Then the same limits as for a jog
hold: soft limits, speed, the latch on a joint that cannot follow, **Stop**.

If a camera stops giving pictures, the hold ends within about a tenth of a second, also in the
middle of an answer.

When you let go, the card says how it went, and only what went another way than the
policy meant:

*20.0 s: 6 answers, the slowest 0.21 s · 2.0 s behind it: it asked for more than the speed
allows · gripper was for 4.0 s where it never was in training*

The last kind is worth looking at first. A policy knows only what it saw, and an arm that
has drifted out of it is lost.

A policy can also fail quietly: it answers in time and the arm just stands. After ten
seconds the card tells that apart from one that works, by how far the arm went against how
far its joints were spread in training. Usual reasons are training that collapsed to one
pose, and a camera that sees something else than in training.

**[Trials](trials.md)** counts each hold as a try, together with a fingerprint of the
policy's files: two checkpoints of one name are not the same policy.

### How long it thinks

The next answer is asked for while the arm still plays the last one, so it goes on without a
stop. That works as long as thinking takes less than about half of what an answer lasts.
From then on the arm stands after each answer. The card says for how long once the policy
is loaded, before anything runs. Measured, one answer with two 640×480 cameras (Diffusion)
or its own (the others):

| Policy | Where | An answer takes | and is | The arm stands after it |
|---|---|---|---|---|
| ACT | GTX 1080 Ti | 0.02 s | 3.3 s of motion | not at all |
| SmolVLA | Apple GPU (mps) | 0.25 s | 1.7 s | not at all |
| SmolVLA | the same Mac's CPU | 1.9 s | 1.7 s | 1.9 s |
| Diffusion, 100 steps | GTX 1080 Ti | 2.2 s | 0.5 s | 2.0 s |
| Diffusion, 100 steps | RTX 5090 | 0.44 s | 0.5 s | 0.2 s |
| Diffusion, DDIM with 10 steps | GTX 1080 Ti | 0.23 s | 0.5 s | hardly |

LeRobot saves a Diffusion policy with 100 denoising steps unless told otherwise. Fewer are
two lines in the checkpoint's `config.json`, without training it anew:
`"noise_scheduler_type": "DDIM"` and `"num_inference_steps": 10`. Diffusion also needs
`pip install 'lerobot[diffusion]'`; it is given two looks, one action apart, as in training.

## Taking over

Connect a [leader arm](leader.md), and press `F` while the policy runs. The policy stops,
and the arm goes to the leader and follows it. With *Every run is a take* on in
**[Record](recording.md)** it all goes into one take, until Follow is off: the policy's
part, and how you got it out of trouble. Such corrections are the most useful
demonstrations there are. The dataset keeps
[who drove when](recording.md#who-drove).

## What is checked

```sh
caliper policy check path/to/pretrained_model          # --json for programs
```

An **error** keeps it from running. With an arm connected, Studio compares with that
arm's limits, where it stands, and the cameras.

| Code | What it says |
|---|---|
| F001, F002 | made for another robot, or for the joints in another order |
| F003, F004 | needs what an arm with cameras does not have, or more than one moment at a time |
| F005–F008 | a camera it was trained with is missing, is not used, was empty in training too, or has another size and it does not resize |
| F009 | its joints are in degrees or in −100…100, and the numbers do not tell which: LeRobot changed that in 0.4.4 |
| F010 | a joint that never moved in training: a small change there is blown up into a large one |
| F011 | in training it was sent further than this arm goes |
| F012 | the arm stands where the policy never was |
| F013, F014 | its files with training numbers disagree, or are missing: a base model |
| F015, F017 | an adapter without its base model, or no weights |
| F016 | nothing says how many actions a second it was trained at |
| F018 | the arm was calibrated anew since [its dataset](#its-dataset) was recorded |
| F019 | a joint that did not follow in training: it never read what it was sent |

## What does not run yet

- Policies that look at depth, or at a simulation's state, and policies other than
  Diffusion that look at several past moments (`n_obs_steps` over 1).
- Processors that need code from outside LeRobot. A checkpoint is read as data: weights as
  safetensors, never pickle.
- `temporal_ensemble_coeff` is not applied: an answer is played as it came.
- Arms other than the SO-101.

ACT and SmolVLA have been run with real weights, and gave LeRobot's own numbers: an answer
of SmolVLA takes 0.25 s on an M-series Mac. Diffusion Policy with one moment and relative
actions were compared in the same way with made-up weights. Other kinds that LeRobot can
load (π0.5, GR00T, X-VLA, …) are read and checked, and nothing keeps them from running, but
none of them has been run here.

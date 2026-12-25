# Recording demonstrations

Caliper records an SO-101 and its cameras into a
[LeRobotDataset v3.0](https://github.com/huggingface/lerobot): the folder opens
in LeRobot as it is, with nothing to convert. In Studio it is the **Record**
card; in Rust it is the crate `caliper-record`.

> Tried on Linux with two real USB cameras (640×480, 30 a second each) and a
> simulated arm, and with the virtual arm in Studio. A physical SO-101 has not
> been recorded with it yet, nor has a real camera been opened on macOS.

## In Studio

1. Connect the arm in the **Arm** card. It needs its calibration.
2. Open the **Record** card (top right), tick the cameras, and give each the
   name it should have in the dataset (`front`, `wrist`). The picture shows what
   it sees.
3. **New…** for a new dataset, **Go on with…** for one recorded before, then
   **Open**.
4. Say what the task is. **Record a take** (or `R`), move the arm, **End the
   take** (`R` again).
5. The card says whether the take is good. **Keep** (`K`) makes it an episode;
   **Throw away** (`X`) deletes it.

*Every run is a take* records each Run in Motion, of a plan or of a
[policy](policies.md), from its start until the arm is at rest. When you take over from a
policy at the leader, the take goes on until Follow is off.

**Replay** runs an episode of the open dataset again: the newest, or the number you
type. It moves nothing by itself. The episode becomes a plan for the arm, shown in
Motion as the see-through arm, and its path is checked for collisions; then **Plan to
its start** and hold **Run** (the way there is checked too, and the episode loads itself
again once the arm is there), and hold **Run** once more. On that way the gripper goes
back too, if the episode used it: it opens, and lets go of what it holds. What is run is `action`, what the servos were
sent, as LeRobot's own replay does, to within 0.25° (the flicker between neighbouring
servo steps is left out). It goes at the jog speed at most, and the card says how much
slower than it was recorded that is. A gripper that was used in the episode closes on
things again, with the session's **Grip**; one that was not is left alone. An
episode that goes more than 1° past a soft limit is refused (a gripper that closes
past its limit only stops there), and so is one whose path does not pass the check. The
path is checked with the gripper held open by a thing as well: if that holds it further
open than the way on is clear with, the run stops there, still holding it, and says so.
With *Every run is a take* on, a replay is
recorded, under the episode's own task: the same motion with other things on the
table.

> Replay has been tried on the virtual arm only.

The card also says when a camera gave too few pictures, so that many rows show the same
one twice (many cameras slow down in the dark), and, on going on with a dataset, when a
camera has the name another one had. A camera that is unplugged comes back by itself; into
an open dataset only from the USB socket it was in (Linux), since cheap cameras of one
make often share a serial number.

A take is **bad** when the arm or a camera went silent, when Stop or a latch ended
the motion, or when the disk did not keep up. The card says which, and when. A
bad take can only be kept by pressing **Keep anyway**.

After each episode the [dataset doctor](./doctors.md) looks at the dataset, and
the card shows what it finds, while there is still time to record again.

## What a row means

Rows lie on an even grid (30 a second in Studio). At its time `t` a row holds:

| Column | What it is |
|---|---|
| `observation.state` | the newest reading of the arm, not later than `t` |
| `observation.images.<name>` | the newest picture of each camera, not later than `t` |
| `action` | the first goal *sent* after that reading, as the servos got it: after every limit, in their own steps |
| `caliper.requested` | what was asked for, before the limits |
| `caliper.timing` | which sitting and take it was, and how old the reading, the goal and each picture were, in ms |

Angles are LeRobot's: degrees for the five body joints, 0 to 100 for the gripper.
LeRobot gives a policy the features whose names begin with `observation` or
`action`, so it never sees the two `caliper.` columns.

Nothing old is quietly repeated. One picture lost now and then is counted and
shown. If a camera shows nothing new for longer than 2.5 of its pictures (83 ms at
30 a second), or the arm for longer than 50 ms, the take is bad.

## What is on the disk

```text
pick-cube/            the dataset: only whole episodes
pick-cube.takes/      takes not decided on, one folder each
```

A take is written to its own folder while it is recorded. It becomes an episode
once its videos are finished and on the disk, and only then does its folder go.
If the program or the computer dies, every episode still opens, and the take that
was running is there the next time, marked as cut off.

`meta/caliper_sessions.json` keeps what each sitting was recorded with: the
calibration, the servos' settings, the cameras and their sizes. Going on with a
dataset under another calibration or camera size is refused, and the message says
what differs: such data would teach a policy two different arms.

### Who drove

`meta/caliper_drivers.json` says for each take who asked for its actions, and from which
row on: `"leader"`, `"jog"`, `"plan"`, or `"policy"` with its name, its fingerprint and
how it was run; null while nobody did, as before a policy's first answer. It is a file
of its own, not a column, so a dataset looks to LeRobot as it always did, and one begun
without it can be gone on with. To find the rows a person corrected:

<!-- snippet-setup
import json, tempfile
from pathlib import Path
root = Path(tempfile.mkdtemp())
(root / "meta").mkdir()
(root / "meta/caliper_drivers.json").write_text(json.dumps([{"session": 0, "take": 7, "drivers": [
    {"row": 0, "driver": None}, {"row": 2, "driver": {"by": "policy", "name": "act"}},
    {"row": 122, "driver": {"by": "leader"}}]}]))
frame = {"caliper.timing": [0.0, 7.0, 3.1, 5.0], "frame_index": 130}
-->
```python
import json
from pathlib import Path

takes = json.loads((Path(root) / "meta/caliper_drivers.json").read_text())
drivers = {(t["session"], t["take"]): t["drivers"] for t in takes}

def who_drove(frame):
    """Of a frame as LeRobotDataset gives it: "leader", "policy", …, or None for nobody."""
    session, take = (int(n) for n in frame["caliper.timing"][:2])
    row = int(frame["frame_index"])
    driver = [d["driver"] for d in drivers[session, take] if d["row"] <= row][-1]
    return driver and driver["by"]

assert who_drove(frame) == "leader"
```

Video is AV1, LeRobot's default. Encoding runs after the take, on a few threads:
about 60 to 90 pictures a second at 640×480 on an M-series Mac, two to three times
as fast as one camera makes them; on an older 12-thread PC a take with two cameras
took about as long to save as to record. Takes wait their turn meanwhile. To measure your own computer:

```sh
cargo run --release -p caliper-record --example encode_speed -- FOLDER_OF_JPEGS 640 480
```

## Cameras

Linux (V4L2) and macOS (AVFoundation). Two cameras of the same model with the same
serial number are told apart by the USB port they are in. macOS asks once whether
the app may use the camera; on Linux your user must be in the group `video`.

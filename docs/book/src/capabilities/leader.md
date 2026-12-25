# Following a leader arm

A second SO-101, moved by hand, leads the first: that is how most demonstrations
are made. In Studio it is the **Leader** part of the **Arm** card.

> Tried with the virtual arms only. No physical leader or follower has been moved
> with it yet: keep a hand on the power switch the first time.

## What you need

- The arm that follows, connected, with its calibration.
- The leader on a serial port of its own, with **its own** LeRobot calibration file
  (`lerobot-calibrate` made it, or Caliper's **Calibrate** with that arm connected).
  The two calibrations are what makes the same pose mean the same thing on both.

The leader is only ever read. Caliper writes nothing to it: no torque, no setting, no
calibration. A leader whose torque is on (another program left it so) is refused,
since it would hold against your hand.

## Following

1. **Connect leader.** Nothing moves.
2. **Torque on** for the arm.
3. **Follow** (or `F`). The arm first goes to the leader's pose at the jog speed, and
   the card says how far it still has to go and in which joint. Once all joints are
   within 5° it follows, at up to the speed on the slider.
4. `F` again, or **Switch Follow off**: the arm stops where it is and holds.

`F` switches Follow off from anywhere in the app. It never switches it on behind a
dialog or while you type.

**Stop** works as always. Following also ends, the arm holding where it is, when the
leader is silent for 0.15 s, its torque comes on, the window is gone, or a joint
cannot follow. To go on, switch Follow on again; the arm goes to the leader slowly
first, as at the start.

## The gripper

A gripper closes on things, so its goal is never more than **Grip** past where it is:
5° unless you change it. More squeezes harder, and warms the motor. Too much, and the
servo's own overload alarm ends it. The same number holds for a run of a plan that
drives the gripper, and for a [replayed episode](./recording.md).

## Recording it

Open the **Record** card as for any other motion. While the arm follows:

- `action` is what the servos of the *following* arm were sent, after every limit.
- `caliper.requested` is the leader's own pose. LeRobot records this as the action;
  Caliper keeps it beside what was really sent.
- The leader's calibration and settings are kept with the session.
- A leader lost during a take makes the take bad, and the card says so.

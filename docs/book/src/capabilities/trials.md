# Trials: how often does it work?

"It worked when I tried it" is one try. In Studio the **Trials** card counts: each
Run of a plan, or of a [policy](policies.md), on the arm is a try, you say whether it worked, and the card says
what so many tries can tell.

> Tried with the virtual arm. What it counts on a real one is up to your eyes.

1. In **Motion**, with the arm connected, open **Trials** (top right), say what is
   tried ("cube to bowl, slow") and press **Count**.
2. Hold **Run**. The try begins with the first motion of a plan, and ends when the
   plan is done, or with what stopped it: Stop, a latch, the arm unplugged, the
   plan put away. Letting go of Run and going on is the same try.
   A policy does not know when it is done, so each hold of its Run is a try of its own,
   from when it moves the arm.
3. Say how it went: **Worked** (`Y`), **Did not** (`N`), or **Leave out** for one
   that was not fair (the cube was not in its place). What is left out stays in
   the list, and how many there are is said. Any try can be judged again later.
4. **Same plan again** loads the same path once more. Off its start, the Run bar
   offers **Plan to its start**: the way back is planned and checked like any plan,
   and you hold Run for it (straight back, the arm could meet what the plan went
   around). Once the arm is there, the plan loads itself; let go, and hold Run for
   it. The way back is not a try. It opens the gripper again if the plan began
   with it open, and lets go of what it holds.

## What the numbers mean

*14 of 20 worked: 70 %. As far as 20 tries can tell, it works 48 % to 86 % of the
time.* The second sentence is the one to go by: about 95 times out of 100 the true
rate is in such a range (Wilson's interval). Ten out of ten still leaves room for a
routine that fails one time in four.

**Compare with…** puts two series side by side and says how often, at most, two
*equally good* ones would end up this far apart (the exact chance, at the shared rate
where it is largest). Up to 5 % is called "hardly chance". Above that it is not
settled, and only more tries settle it. 14 of 20 against 18 of 20 is not settled:
equally good ones get that far apart up to 27 % of the time.

The test knows nothing of what else changed. Tries of one kind in the morning and
of the other in the evening also compare the light. Go back and forth between the
two instead.

The card says so when the tries of a series were *not all alike*: another path, another
policy, another way to run it, or another speed. Such a rate is one of a mixture.

## Where they are kept

In `trials.json` in the app's data folder, saved at every change. If it cannot be
saved the card says so and offers **Save again**. A damaged file is set aside, not
written over, and a second Caliper that is open cannot write over the first one's
tries. **Save CSV** writes
one series as a table: when each try began, how long it took, how it ended, the
verdict, the plan with a fingerprint of its path, and the speed (or speeds, if it was
changed on the way).

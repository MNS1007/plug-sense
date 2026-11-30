# plug-sense v4: pick the plug, check the grip, then plug in

Written 2026-11-30. Replaces v3 (`PLAN-v3.md`) because the setup changed: the camera angle moved and
the plug is no longer tied to the gripper. The arm must pick the plug from the table, line it up and
plug it in. Send to RoboDock (Celine Wang, cc Zinny Weli) moves from Dec 1 to **Wed Dec 3**.
Nothing below has run on the arm yet.

## The idea

With a loose plug, every grasp is different: off centre, tilted, or missed. A policy that pushes
with a bad grasp jams a tilted plug into the port, and pushing harder cannot fix a bad grip;
re-grasping can. This is the same risk a charging robot has when it takes the connector from its
holster.

- **ACT does all the moving**: pick, line up, plug in. Trained on new demonstrations.
- **A grip check** runs when the gripper closes, before anything goes near the port:
  - gripper position: closed all the way means it missed (free, no learning)
  - a small image classifier on the wrist camera: is the plug held straight? (learned, labelled by hand)
- **Bad grip**: open, go back to the start pose, and ACT picks again. It never pushes with a bad grip.
- **Good grip**: ACT goes on to plug in, under the guard from v3 (recalibrated on the new setup).
- **Display lit**: done. Dark after a guard stop: back off and retry (v3). Still failing: I take over,
  and the fix is saved as a correction for retraining.

The grip check is shadowed first (it only writes down what it would have done) and its thresholds come
from recorded data, like the guard.

## Measured, against plain ACT (same checkpoint, same plug starts, interleaved)

- Success (display lit) per condition, Wilson 95% intervals.
- **Pushes made with a bad grip.** Ground truth is my label on the wrist frame saved at every close, in
  both conditions, not the classifier judging itself.
- Re-grasps, and how often a re-grasp then succeeded.
- Where each failure happened: pick, grip, line-up, plug-in.

## Blockers (answers needed before steps 5 onward)

1. Can the front camera still see the power bank's display? If not, there is no success check.
2. Where does the plug start: one spot or anywhere in an area? Is the cable attached and loose?
3. Hours at the arm over the next two days.
4. Does the bank stay at one mark, or move between marks as in v3? (Plan below assumes one mark first.)

## Steps

| # | Step | Who | Status |
|---|---|---|---|
| 1 | This plan | Claude | done |
| 2 | `record`: teleop demos into a LeRobot dataset, plus servo load, gripper traces, the wrist frame at each close, and display-checked success | Claude | code |
| 3 | `grip`: closure check calibrated from recordings; labelling tool; classifier train and eval (split by episode) | Claude | code |
| 4 | Grip gate in the run loop: pause at close, check, re-grasp from the start pose, shadow mode | Claude | code |
| 5 | Setup: new camera angle, display box, `loop check` | Nithin | |
| 6 | Record about 60 demos with the plug starting at varied spots, including some deliberately bad grips that are re-grasped | Nithin | |
| 7 | Label the close frames (good / tilted / missed); train the grip classifier; recalibrate the guard from the new loads | both | |
| 8 | Train ACT on Modal overnight | Claude starts it, Nithin runs the command | |
| 9 | Shadow run: grip check and guard only log | Nithin | |
| 10 | 15 attempts plain ACT and 15 with the grip check, interleaved | Nithin | |
| 11 | Report, plots, a clip (bad grip, re-grasp, plug in), results page, message draft | Claude | |
| 12 | Send | Nithin | Wed Dec 3 |

## Design decisions

- **Re-grasp from the start pose**, not mid-air: ACT restarted with an empty hand above the table is
  outside what it was shown. Open, go to start, reset ACT, pick again. The demos must include picks
  from wherever a dropped plug lands.
- **Reset between attempts is by hand**: unplug, drop the plug in the pickup area.
- **The bank finder** (`locate.py`) can merge the loose plug and cable with the bank. Either keep the
  bank at one mark with a fixed display box, or set the work-area box to exclude the pickup area.
- **What carries over from v3**: the guard (new limits), display check, stop/check/back-off,
  takeovers saved as corrections, Wilson intervals, plots.

## Limitations (in the write-up)

- USB-C on a desk, not a CCS or NACS connector on a car; no cable weight.
- Small numbers of attempts; one plug, one bank.
- The grip classifier is trained on my labels from one setup.
- No claim of a new method: the value is the stage check and the numbers.

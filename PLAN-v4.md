# plug-sense v4: pick the plug, check the grip, then plug in

Written 2026-11-30. Replaces v3 (`PLAN-v3.md`) because the setup changed: the camera angle moved and
the plug is no longer tied to the gripper. The arm must pick the plug from the table, line it up and
plug it in. Send to RoboDock (Celine Wang, cc Zinny Weli) moves from Dec 1 to **Wed Dec 2**.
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
2. ~~Where does the plug start?~~ Answered 11-30: USB-A end stays in the USB hub; the C end lies flat
   on the table, not hanging. The hub must not move between demos (the cable's reach sets the pickup area).
3. ~~Hours~~ Answered 11-30: as many as needed; Wednesday (Dec 2) is fixed.
4. Does the bank stay at one mark, or move between marks as in v3? (Plan below assumes one mark first.)

## What a re-grasp actually does

- The check runs when the jaws close and settle, while the plug is still on the table. A bad grip
  opens the jaws there, so the plug drops a few mm, not from a height.
- The arm goes back to the start pose, ACT is reset, and ACT picks again from what the cameras see.
- The classifier only says good or bad. It does not tell the arm which way to turn. The correction
  comes from ACT seeing the plug again.
- Risk: ACT gives the same output for the same picture. If letting go barely moves the plug, the
  second grasp can repeat the first mistake. Two things handle this:
  - demos must cover many plug angles and cable curves, including the plug lying where a bad grasp
    left it (ordinary good picks, kept in the dataset);
  - after 2 bad re-grasps I take over, and that fix is saved as a correction for retraining.
- Measured: how often a re-grasp repeats the bad grip. If it is high, the next step is a learned
  fix, not a scripted nudge.
- The flat C end needs a wrist turn between pick and plug-in, and the cable can twist the plug in the
  jaws after a good grasp. Both show up as line-up failures in the report.

## Steps

| # | Step | Who | Status |
|---|---|---|---|
| 1 | This plan | Claude | done |
| 2 | `record`: teleop demos into a LeRobot dataset, plus servo load, gripper traces, the wrist frame at each close, and display-checked success | Claude | done (untested on arm) |
| 3 | `grip`: closure check calibrated from recordings; labelling tool; classifier train and eval (split by episode) | Claude | done (tested on drawn pictures) |
| 4 | Grip gate in the run loop: pause at close, check, re-grasp from the start pose, shadow mode | Claude | done (untested on arm) |
| 5 | Setup: new camera angle, display box, `loop check` | Nithin | |
| 6 | Record about 60 demos that light the display, plug starting at P0, P1, P3 only. Separately, about 40 deliberate bad closes (tilted, or about 10 on nothing): hold still, press Enter, answer N, so they stay out of ACT's data | Nithin | |
| 7 | Label the close frames (good / tilted / missed); train the grip classifier; recalibrate the guard from the new loads | both | |
| 8 | Train ACT on Modal overnight | Claude starts it, Nithin runs the command | |
| 9 | Shadow run: grip check and guard only log | Nithin | |
| 10 | 15 attempts plain ACT and 15 with the grip check, interleaved | Nithin | |
| 11 | Report, plots, a clip (bad grip, re-grasp, plug in), results page, message draft | Claude | |
| 12 | Send | Nithin | Wed Dec 2 |

## Commands (Nithin runs these; conda env `lerobot`, in ~/developer/plug-sense)

```
# 5-6: record demos (asks for the display box the first time; --no-display if the camera cannot see it)
python -m plugsense.record --name plug_pick --episodes 60

# 7: label the wrist picture at every close, then the two checks and the guard
python -m plugsense.grip label data/v4/record/plug_pick          # g good, t tilted, m missed
python -m plugsense.grip closure data/v4/record/plug_pick        # saves data/v4/grip.json only if a miss and a hold are clearly apart
# look at a few data/v4/record/plug_pick/ep*/close*.jpg first: if the plug is small in the picture,
# pass the box around the jaws, e.g. --crop 400,300,900,720
python -m plugsense.grip train data/v4/record/plug_pick          # outputs/grip/, prints accuracy on held-out episodes
python -m plugsense.guard calibrate data/v4/record/plug_pick     # new limits into data/guard.json

# 8: ACT on Modal
modal run --detach train_act_modal.py --dataset plug_pick --steps 20000
modal volume ls plug-sense                                       # find act_plug_pick_<run>
mkdir -p outputs/act_pick && modal volume get plug-sense act_plug_pick_<run>/checkpoints/020000/pretrained_model outputs/act_pick/

# 9: shadow: guard and grip check only write down what they would do
python -m plugsense.loop run --tag v4 --round 0 --box fixed --base plug_pick --policy outputs/act_pick/pretrained_model \
    --guard shadow --grip shadow --positions P0 --per-position 3 --policy-seconds 60

# 10: plain ACT vs the grip check, interleaved (each position once per mode)
python -m plugsense.loop run --tag v4 --round 1 --box fixed --base plug_pick --policy outputs/act_pick/pretrained_model \
    --grip compare --per-position 3 --per-held-out 3 --policy-seconds 60        # 15 positions x 2 modes = 30 attempts
python -m plugsense.grip label data/loop/v4round1                # my labels on every close, both modes
python -m plugsense.loop report data/loop/v4round1               # by_grip_mode: lit, re-grasps, pushes with a bad grip
```

Positions P0..P4 are now tape marks for where the plug starts. P2 and P4 stay held out.

## Design decisions

- **Let go before moving**: at the end of every demo and attempt the gripper opens where it is before
  the arm moves, so a plug still in the port is never pulled.
- **The guard waits for a grasp**: picking presses on the table and stands still, which is normal, so
  only the load ceiling applies until a grasp the arm goes on from; then side and press are armed.
- **Bad-grip pushes** count an attempt once: its last grasp that pressed (load above the press level)
  was labelled bad. A bad grasp ACT dropped and re-picked by itself before pressing does not count.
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

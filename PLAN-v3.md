# plug-sense v3: a learned policy made safe to run, improving from its own outcomes

**Superseded by [PLAN-v4.md](PLAN-v4.md) on 2026-11-30:** the setup changed (new camera angle, the plug is no longer tied to the gripper). The guard and the loop carry over.

Written 2026-11-28. The result goes to RoboDock (Celine Wang, cc Zinny Weli) on Tue 2026-12-01.
The code is written and unit-tested, and the ACT inference path was checked offline on the trained
checkpoint. Nothing has run on the arm yet. All numbers below are targets to measure, not results.

## The idea

A learned policy (ACT) does the plug-in. It looks at both cameras and decides every move, so it can
adapt to where the port actually is. Nothing is replayed. Deterministic code adds only what a
stochastic policy lacks before it can be deployed:

1. **A safety envelope** (`plugsense/guard.py`): it stops the arm pressing when the load exceeds
   anything seen in the logged pushes, when the plug is forced sideways, or when the arm presses
   without moving for too long. It never steers.
2. **An outcome check**: the power bank's display, read by the front camera, as in v1.
3. **A rule for when to ask a person**: after two guard stops, or 40 s, I take over with the leader arm.

Then it learns in rounds. ACT's own display-confirmed successes, plus my corrections (which start
from where ACT got stuck), are added to its training data, and it is retrained. Each round is
measured on parking positions it was never trained on.

This is not a new method: learning from corrections (DAgger, HG-DAgger) and keeping only
successful runs (filtered behaviour cloning) are known. The point is to show a stochastic policy
made safe to run on real hardware, improving from verified outcomes, with honest numbers.

## What one attempt looks like (`python -m plugsense.loop run`)

1. The arm goes to ACT's start pose. I place the bank at the tape mark the run asks for.
2. The front camera finds the bank by its outline (`plugsense/locate.py`), so the display box
   follows the bank to any mark.
3. ACT moves the arm at 30 Hz. It looks again every 30 steps (1 s). One look takes about 0.18 s
   on the M2 with two 720p images once warmed up (`loop check`; the first look is slower, about
   0.45 s), and the arm holds still during it.
4. Every tick the guard checks servo load and motion.
   - **Stop:** the arm holds where it is, so the push force goes away, and the display is watched for 1.5 s.
   - **Lit:** done, ACT plugged it in.
   - **Dark:** the arm backs off to where it was 0.8 s before it got stuck (not before the stop,
     which would be the same stuck pose), and ACT tries again from there with a fresh look.
   A lit display counts only after it has stayed lit for 1 s with the arm held still, so a flash of glare is not a success.
5. After 2 stops, or 40 s, or when I press Enter, the arm stops pushing and I take over with the leader arm
   (matched within 5 degrees first) and seat the plug.
   That part is saved as its own episode: a correction that starts where ACT got stuck.
6. The plug is pulled out (the taught pull-out, used only to reset, not as part of the task), and
   the next attempt starts.

Every attempt is recorded into the LeRobot dataset `plug_rollout<N>`, with servo signals, guard
events and before/after photos under `data/loop/round<N>/`. The training set is a separate dataset, `plug_train<N>`.

## What the logged data says about the guard

Over the 49 logged pushes (`python -m plugsense.guard check`), peak load does not separate a latch
from a jam. Pushes that lit the display and pushes that stayed dark reached the same loads on every
joint: summed peaks had a median of 680 for lit and 616 for dark. So the guard cannot be a single force
threshold. It limits time spent pressing while stalled. A plug that has stopped moving is either
already in or stuck, and pressing longer helps neither.

Calibrated limits (`data/guard.json`):
- Ceiling per joint: pan 185, lift 581, elbow 414, wrist 352. That is the highest seen in any
  logged push, none of which damaged the port, plus 10%.
- Side load: pan above 176.
- Pressing: summed load above 379 with under 6 counts of motion for more than 1.5 s.

The logged pushes were short replays, so the guard rarely had a reason to stop them. Its job is ACT,
which in v1 could keep pressing until a 90 s timeout.

## Rounds

- **Positions:** tape marks P0 to P4. P0 is where the 50 demonstrations were recorded, P1/P2 are
  ±2 cm along x, and P3/P4 are ±2 cm along y with about 10 degrees of rotation.
  **P2 and P4 are held out**: never trained on, used only to measure.
- **Shadow run first:** 3 attempts at P0 with `--guard shadow`. The guard only writes down where it
  would have stopped. The limits come from slow replayed pushes, so this checks they do not trip on
  ACT's normal moves (for example in free air) before the guard is allowed to act.
- **Round 0:** the current ACT (`outputs/act_stiff`, 50 demonstrations, 20k steps). 3 attempts at each
  training position (P0, P1, P3) and 6 at each held-out position (P2, P4), 21 attempts in all. Held-out
  attempts only measure, so they get more.
- **Build:** `python -m plugsense.loop build --round 1 --rounds data/loop/round0` writes `plug_train1`.
  It contains the 50 demonstrations, plus round 0 attempts ACT finished without a single guard stop,
  plus my corrections that lit, from P0, P1 and P3 only.
- **Train** on Modal, then download the checkpoint.
- **Round 1:** the same 21 attempts with the new checkpoint, then round 2 if time allows.
- With 12 held-out attempts per round, the intervals will be wide. Report them as they are, and add
  held-out attempts if two rounds look close.

## Measured per round

- ACT alone (no takeover) on held-out positions, with Wilson 95% intervals; the same on trained positions.
- Guard stops by reason, and takeovers.
- Median seconds to latch.
- Peak summed load per attempt: how hard the port was pressed.
- Corrections recorded, and how many lit.

## Commands (Nithin runs these; conda env `lerobot`, in ~/developer/plug-sense)

```
python -m plugsense.loop setup           # once: work area EMPTY; arm goes to ACT's start pose, then drag the work-area box
python -m plugsense.guard calibrate      # once (already done on the logged pushes)
python -m plugsense.loop check           # offline: files, checkpoint, time per look; no camera, no motor
python -m plugsense.loop locate          # bank at P0 and at P4: the measured pose should barely jitter
python -m plugsense.loop run --round 0 --policy outputs/act_stiff/pretrained_model --guard shadow --positions P0 --per-position 3
python -m plugsense.loop report data/loop/round0       # check shadow_would_stop and loop_hz in data/loop/round0/episodes.jsonl
python -m plugsense.guard headroom data/loop/round0    # how close each attempt came to each limit; suggests looser limits only from lit attempts
python -m plugsense.loop run --round 0 --policy outputs/act_stiff/pretrained_model
python -m plugsense.loop build --round 1 --rounds data/loop/round0 --dry-run   # look first
python -m plugsense.loop build --round 1 --rounds data/loop/round0
modal run --detach train_act_modal.py --dataset plug_train1 --steps 20000
modal volume ls plug-sense                              # find act_plug_train1_<run>
mkdir -p outputs/act_train1 && modal volume get plug-sense act_plug_train1_<run>/checkpoints/020000/pretrained_model outputs/act_train1/
python -m plugsense.loop run --round 1 --policy outputs/act_train1/pretrained_model
python -m plugsense.loop report data/loop/round0 data/loop/round1
python -m plugsense.loop plot data/loop/round0 data/loop/round1 --episode 4   # data/loop/plots/rounds.png and ep004.png
```

On the first attempt, drag a box around the display once; it is saved and then follows the bank.
Running the same `run` command again continues a round where it stopped.

## Risks, and how they will show

- **Round 0 ACT may fail most attempts away from P0.** That is expected: it is what the
  corrections teach. If it also fails at P0, check the setup against v1 before anything else.
- **Too few new episodes to move ACT.** Round 0 adds at most about 12 episodes to 50. If round 1
  does not improve on held-out positions, record more corrections at P1/P3 before retraining.
- **Back-off goes the wrong way** if the arm was stopped mid-approach; then the next stop hands over to me.
- **Guard limits too tight for ACT** (it moves differently from the replays): the shadow run shows this
  before the guard acts. Loosen `data/guard.json` only from what the shadow run logged:
  `guard headroom` suggests limits from attempts that lit (stopping those would have been wrong), never from dark ones.
- **The display box drifts** at rotated marks; check the `a###-before.jpg` photos.
- **The think pauses** (about 0.18 s each second) make attempts slower; `--replan-steps` trades speed for how often ACT looks.
  At 0.18 s a look, `--replan-steps 15` (a look every 0.5 s) is affordable if ACT reacts too slowly at the port.

## Limitations (in the write-up)

- The bank on a table stands in for a car, and the plug is USB-C, not CCS or NACS, with no cable weight.
- The person correcting is in the room.
- The display stands in for the charger reporting a session.
- The guard limits come from 49 replayed pushes, not from a force sensor.
- Small numbers of attempts.
- No claim of a new method, or of any rate beyond what was measured.

## Schedule

| When | Arm (Nithin) | Off-arm (Claude) |
|---|---|---|
| Sat Nov 28 | tape marks, `loop setup`, shadow run (3 at P0), round 0 (21 attempts) | done: guard, loop, build, tests |
| Sun Nov 29 | build and train round 1 on Modal; round 1 (21 attempts) | report and plots; draft the page |
| Mon Nov 30 | round 2 if time; record a clip of a guard stop, back-off and recovery | page, README, limitations; draft the message |
| Tue Dec 1 | send | |

## Questions for Celine (in the message, not assumptions)

- What does their arm sense at the port today: force, current, or the charger's own handshake?
- When a plug-in fails in a depot, who recovers it, and how is that recorded?
- How much does parking vary, and do they retrain from field failures?

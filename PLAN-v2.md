# plug-sense v2: plug in anywhere in the parking window, and know at contact

Written 2026-11-17. Send results to RoboDock (Celine Wang) on Tue 2026-12-01.
Nothing in v2 has been run yet. Numbers below are targets to measure, not claims.

## What v1 showed and left open

v1 (README): ACT alone latched 7/20; ACT plus the display check and taught replay latched 15/20.

- **One port pose.** The retry replays one taught motion, so it only works where it was taught.
  A charging robot meets a car parked slightly differently every time.
- **Slow verdict.** The display is read for up to 4 s after each attempt. A retry costs about 60 s.
- **No cause.** A failure is "not latched". Whether the plug missed or jammed is not used, although
  servo loads and contact audio are logged.

## The three questions

1. **Position.** Across a 5-position parking window, does front-camera alignment plus a push keep
   working where the taught replay fails?
2. **Speed.** Can servo load, insertion depth and contact audio call SEATED / JAMMED / MISSED within
   about 0.5 s of contact, checked against the display?
3. **Safety.** How often does the system say "latched" when the display stays dark? Report this
   false-latch rate on its own. For a charger it is the failure that matters most.

## Rig

- Power bank on the heavy plate, port up, display facing the front camera (as in v1).
- **5 marked positions**: P0 = the taught spot; P1/P2 = ±2 cm along x; P3/P4 = ±2 cm along y
  with the plate rotated about 10 degrees. Mark them with tape so every trial is repeatable.
- The plug stays fixed rigidly to the jaw (the loose zip tie did not work in v1).
- Before each trial: the display is dark, the arm is at the start pose, and the position is written in the log.

## Methods compared

| Name | What it does |
|---|---|
| A. v1 harness | ACT, display check, taught replay on a miss (unchanged v1 code) |
| B. align + push | fine net (`plugsense/fine.py`, front-camera crop) corrects the hover pose, then a straight push |
| C. B + contact verdict | B, with the contact classifier deciding at contact and a retry chosen by cause |

Retry by cause (C): MISSED leads to looking again (the fine net) and re-aligning. JAMMED leads to a 3 mm back-out
and a small spiral before pushing again. SEATED leads to a display check that confirms it.

## Trials

| Block | Trials | Purpose |
|---|---|---|
| Baseline A | 5 per position x 5 = 25 | where v1 breaks |
| B | 5 per position x 5 = 25 | value of alignment |
| C | 10 per position x 5 = 50 | full system, with confidence intervals |
| Classifier data | every push from all blocks, plus the 50 logged pushes in data/ | train and test the contact classifier |

Every attempt is logged with attempt_log's format (signals.csv, audio.wav, meta.json), plus
`position`, `method`, `verdict_at_contact`, `verdict_time_s`, `display_latched`, `time_to_latch_s`.

The contact classifier starts from the 50 labelled pushes already in data/ (35 seated, 8 jammed,
7 overrun). There are no MISSED examples yet, so misses come from positions P1 to P4.
Validation is leave-one-position-out, so the classifier is never tested on the position it was trained on.

## Report (Dec 1)

- Latch rate by method and position, with Wilson 95% intervals.
- Time to latch: median and 90th percentile.
- Contact verdict versus display: confusion matrix, the false-latch rate, and how many seconds
  earlier than the display the verdict came.
- A 30 s clip: one off-position attempt that v1 fails and C recovers.
- Limitations, written as plainly as in v1.

Not claimed: a new method (visual alignment for insertion is known: InsertionNet, EasyInsert),
millimetre accuracy, or any rate beyond what was measured.

## Schedule

| When | Arm work (Nithin) | Off-arm work (Claude) |
|---|---|---|
| Wed-Fri Nov 18-20 | (Almond PR 1 week) | position logging, trial runner for A/B/C, classifier v0 on the 50 pushes |
| Sat-Sun Nov 22-23 | mark positions, block A (25), start B | analysis script, Wilson intervals, plots |
| Tue-Wed Nov 24-25 | finish B, collect fine-net data at P1-P4 | retrain the fine net, classifier on new pushes |
| Thu Nov 26 | Thanksgiving | |
| Fri-Sun Nov 27-29 | block C (50) | retry by cause, report generation |
| Mon Nov 30 | re-run anything that broke | results page, clip cut, Dec 1 message draft |

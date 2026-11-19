# Teach stack: vision and handoff

Written 2026-11-19. This file starts a separate working session. Read it fully, then
PLAN-narrated.md, PLAN-v2.md and README.md in this repo, then the market scan at
~/developer/reports/Egocentric robot teaching wearables.md.

## The thesis

Teach a robot by doing the task once while talking. Build a stack where every layer is shaped by
the others, so no single piece is an add-on:

1. **Smart capture (device).** Don't record everything. Speech, gaze and hand motion decide what
   matters: full detail around key moments (talking, looking closely, hands slowing near an
   object), a light summary the rest of the time.
2. **Task-aware compression (on device).** Compress for the robot, not for human eyes. A small
   encoder turns video, gaze and audio into compact latent tokens plus structure (keyframes, hand
   and object poses, gaze fixations, transcript, step boundaries). Raw video never leaves the
   device. That solves battery, heat, bandwidth and privacy, the problems that sank camera glasses.
3. **Cloud side.** Decode to frames only when a human needs to look. Otherwise train and run
   inference directly on the tokens, as world models and robot policies already do internally
   (for example NVIDIA's Cosmos tokenizer).
4. **Lesson compiler.** Turn the compact stream into a lesson: steps, intent, success checks,
   failure checks, recovery branches. Export to LeRobot.
5. **Robot runtime.** Run the lesson, verify each step with the cell's sensors, recover on failure,
   and let the worker re-teach by voice when something goes wrong in production.

What's easy to copy: a mic, a camera, an LLM prompt. What's hard: reliability across real tasks
and real speech, the self-recovering runtime, deployment data, and a stack whose layers fit only
each other.

## The order of work (each step produces what the next needs)

| Step | Output | Why it comes first |
|---|---|---|
| 1. Narration experiment (PLAN-narrated.md) | recorded teaching sessions; the first honest score of narration vs VLM captions | decides whether voice carries the lesson at all |
| 2. Benchmark | sessions plus a bandwidth budget; scored on step-boundary error, success-check accuracy, robot success | agents can only discover against a fast, honest score |
| 3. Compression search | the encoder that keeps the lesson at the smallest size, found by a multi-agent search against the benchmark | becomes the device spec |
| 4. Device | a clip-on built around the winning signals and encoder; cheap gaze if gaze matters, a wrist force/EMG sensor if force matters | only build hardware for signals proven to matter |

Kill or pivot points: if narration does not beat captions (step 1), stop and write it up. If the
benchmark shows a signal adds nothing, drop it from the device.

## First tasks for the new session (start Fri 2026-11-20)

All off-arm. Nithin runs anything that moves the arm.

1. **Narrated recorder** in `plugsense/`: teleop recording that writes a LeRobot dataset (front
   cam index 0, wrist cam index 1) plus the head camera (iPhone, index 2), the voice mic, the
   contact mic and servo signals, all on one wall-clock time base. Reuse `attempt_log.Mic`
   (it already cuts audio by wall-clock time) and the teleop loops in `gate.py` / `collect.py`.
   Store each episode's wall-clock start.
2. **Sync check**: a script that plots voice, contact audio, servo load and frame times for one
   episode, so a pilot recording can be checked by eye.
3. **Narration to lesson**: Whisper with word timestamps, then an LLM prompt that outputs the
   lesson JSON (schema in PLAN-narrated.md).
4. **Captions to lesson**: a VLM captions the demo video (full quality and downscaled to 720p/30),
   then the same LLM prompt outputs the same schema.
5. **Hand-labelling tool** for step boundaries on held-out demos.
6. Then: the executive (runs a lesson), the rollout runner with randomized arm order, and the
   analysis script (Wilson intervals).

## Rig facts (as of 2026-11-07; verify)

- Ports: leader /dev/tty.usbmodem5B790499721, follower /dev/tty.usbmodem5B790502351.
- Conda: `conda activate /Users/mns/anaconda3/envs/lerobot` (LeRobot editable from
  ~/developer/Safe_Robots/lerobot).
- Cameras: 0 = C920 front 640x480@30; 1 = wrist, 1280x720@60 only (fps must match exactly);
  2 = iPhone; 3 = FaceTime.
- Always pass `--robot.max_relative_target=10` (float 10.0 in Python).
- Mac is an M2 with 16GB: train on Modal (`train_act_modal.py`), not locally.

## Working rules

- Commit as MNS1007, no co-author or Claude trailer. Small commits.
- For anything that moves the arm, write the command for Nithin to run; don't run it.
- Write results plainly: no overclaiming, no em dashes in anything he sends out.
- Don't publish, post or push anywhere public without his OK.

## Schedule anchors

- Thu 2026-11-26 Thanksgiving. Rollouts Fri-Sun Nov 27-29. RoboDock send Tue Dec 1.
- The month's experiment ends Dec 17. Almond PRs run in a separate session.

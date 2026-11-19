# Narrated teaching: does the teacher's voice beat a machine's caption?

Written 2026-11-19. Start Fri 2026-11-20. Nothing here has been run yet; numbers are targets.
Background: reports/Egocentric robot teaching wearables.md (market scan, 2026-11-19).

## The question

When you teach the arm by teleop and talk while you do it, does your narration give the robot
something a vision-language model's captions of the same video do not?

The control is **VLM captions, not plain video**. Machine captions already add about 5 points of
success for free (Kim et al., arXiv 2605.17077, May 2026). Narration only matters commercially if it
beats that.

What narration can carry that video cannot:
- **success conditions you feel or hear**: "push until it clicks", "the display lights up";
- **recovery knowledge**: "if it binds, back out a little and rotate";
- **step boundaries and intent**: "now line it up", "now push".

## What this tests, and what it does not

All arms share the same low-level motions: the v1 ACT policy for the insertion, plus recovery
motions recorded during the narrated demos. The arms differ only in the **lesson**: where steps
start and end, how each step's success or failure is checked, and which recovery runs on which
failure. So this tests narration as a source of task structure. It does not test whether narration
helps a policy learn motor skills directly. That would come later, if this works.

## Arms

| Arm | Lesson comes from | At run time |
|---|---|---|
| **V** | none | v1 ACT alone (v1 measured 7/20 at the taught spot) |
| **CAP** | a VLM captions the demo videos (front, wrist, head cam); an LLM turns the captions into a lesson | executive runs the lesson: steps, checks, recoveries |
| **NAR** | your narration (Whisper, word timestamps); the same LLM prompt turns it into a lesson | same executive, same code |
| **NAR+GAZE** | NAR plus where you looked | phase 2 only, if NAR beats CAP |

A lesson is one JSON file per task: steps with start/end times in the demos, intent, a success check
and a failure check per step, and a map from failure type to recovery segment.

Checks may use what the rig already measures: the display (`plugsense/display.py`), servo load and
position, contact audio, and camera frames through a VLM. Both arms get the same menu. If the
narration says "click" and the lesson uses the contact mic, that is the advantage being measured.
The VLM captioner sees video only, because that is what captioning is.

The head camera (iPhone on a head mount) is never used by the robot at run time; the policy sees only
the front and wrist cameras. It feeds only the CAP captioner, so a sharper head camera helps the
baseline, not narration. Captions are made twice: from the full-quality head video, and from a copy
downscaled to 720p/30 like a glasses camera (the Meta toolkit streams at most 720p/30). The rollouts use
the full-quality lesson, the strongest baseline. The two lessons are compared offline, to see how much a
glasses-grade camera loses.

Ground truth for every rollout: the power bank display, read automatically, as in v1.

## Shopping list

You can start tomorrow without buying anything (see the pilot below). For the real runs:

| Item | Why | Rough cost |
|---|---|---|
| Phone head mount (head strap with phone clip) | the iPhone becomes the head camera; it is already OpenCV index 2, so it records in sync with the arm cameras | $15-25 |
| Clip-on USB lavalier mic | clean voice track, separate from the contact mic; servo noise drowns the laptop mic | $20-30 |
| Painter's tape | marks the 5 positions (shared with v2) | have it or $5 |
| Modal GPU credit | Whisper large, VLM captioning, any retraining | about $20-50 |

Do not buy an eye tracker. Gaze is phase 2, and only if NAR beats CAP. Then borrow one from a UMD
HCI or eye-tracking lab (Pupil Labs Neon is about EUR 6,000), or use head direction from the head
camera as a cheap proxy first.

## Recording protocol

Same rig and positions as PLAN-v2.md (P0 taught spot, P1/P2 ±2 cm in x, P3/P4 ±2 cm in y with a
10 degree turn).

- **20 narrated training demos** by teleop: 4 per position. In about half of them, cause a real
  bind or miss on purpose and recover from it while saying what you are doing.
- **Narrate naturally.** Say what you are about to do, how you know it worked, and what you do when
  it does not. Do not read a script, and do not pad it for the experiment.
- **Record** each demo with: front and wrist cameras, the head camera, the voice mic, the contact mic,
  servo signals, and one wall-clock time base for everything.
- **5 held-out demos**, never used for lessons, with step boundaries labelled by hand afterwards.
  These measure how far each source's step boundaries land from the truth.

## Rollouts

| Block | Rollouts | Purpose |
|---|---|---|
| NAR vs CAP | 40 each: 8 per position, order randomized by script | the confirmatory test |
| V | 20: 4 per position | baseline, exploratory |
| Teaching time | each demo | wall-clock minutes per lesson |

That is 100 rollouts, about 3 hours of arm time. Plug-sense v2's 100 trials run on the same days and
the same rig.

Measures:
- latch rate (from the display);
- recovery rate: of the rollouts where the first attempt failed, the share that latched after a
  recovery;
- false-latch rate: the executive says done but the display stays dark;
- step-boundary error in ms on the held-out demos;
- time to latch.
Report each with Wilson 95% intervals.

## Decision rules, set before running

With 40 rollouts per arm, only a difference of about 30 points shows up reliably.

- **NAR beats CAP by about 30 points or more on recovery rate:** narration is worth building on. Go
  to phase 2: gaze, a second task with look-alike parts, the write-up, and the public post.
- **NAR leads by 10-25 points:** inconclusive. Run about 95 rollouts per arm before deciding.
- **No lead:** narration adds nothing over captions here. Write that up honestly. It is still a
  result, and still worth sending.

## Schedule (shared with PLAN-v2 and the Almond PRs)

| When | You (arm) | Me (off arm) |
|---|---|---|
| Fri Nov 20 | Send the Almond email in the morning. Order the mount and mic. Evening pilot: 3 narrated demos with the laptop mic and the iPhone on a stand | narrated recorder (LeRobot dataset plus voice, head cam, contact mic, one clock); transcript-to-lesson and caption-to-lesson pipelines |
| Sat-Sun Nov 21-22 | tape positions; v2 block A (25); 20 narrated demos and 5 held-out | check sync on the pilot; label held-out boundaries tool; build both lessons |
| Mon-Tue Nov 23-24 | v2 block B (25); 5 dry-run rollouts per arm | executive (runs a lesson: checks, recoveries); rollout runner with randomized arm order |
| Wed Nov 25 | (Almond PR 2 goes out) | fix whatever the dry runs broke |
| Thu Nov 26 | Thanksgiving | |
| Fri-Sun Nov 27-29 | v2 block C (50); NAR vs CAP (80); V (20) | analysis script, plots, Wilson intervals |
| Mon Nov 30 | re-run anything broken | results page; Dec 1 RoboDock draft |
| Dec 1-6 | phase 2 if NAR wins: gaze proxy, second task | write-up |
| Dec 7-17 | | public post; sends to Shiraz, Dream Labs, Intelligence Factory |

## Not claimed

That narration improves low-level motor learning; that anything generalizes beyond this task and
this rig; any rate beyond what is measured. Narrated and language-annotated demonstrations have prior
work (Tung et al. 2018, Kim et al. 2026). What is new here is the head-to-head against VLM captions
on recovery, on a real arm.

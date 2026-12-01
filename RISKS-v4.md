# plug-sense v4: risks, how each is caught, and what happens next

Written 2026-12-01. Nothing here has run on the arm. Every detector below is a design, not a result.

Rules the whole list follows:
- ACT does all the moving. Code only detects, stops, clears (open the jaws, a short lift), resets ACT and
  hands back, or calls me. No scripted fix-up motions.
- Every detector's threshold comes from recordings, and it is scored against my labels, never against
  itself.
- About 30 real attempts support ONE comparison. So only one intervention is A/B tested on the arm; every
  other detector runs in shadow (logs what it would have done) and is scored offline from the same runs.

Tags: **build** = before the send, **shadow** = logged and scored offline, **next** = limitation, after the send.

## Risk 0: the baseline might not work at all

ACT may not manage pick, turn and insert from about 60 demos, whatever we bolt around it.
- **Response:** record and train first. Let the failures we actually see re-rank this list. **build**
- **Measured:** ACT-alone lit rate, and the stage where each failure happened (see "stage labels").

## Pick

| Risk | Signal | Response | False alarm costs | Tag |
|---|---|---|---|---|
| Close on nothing | gripper position after settling: jaws close past the empty threshold | open, lift 4 cm, reset ACT, pick again from here | one extra pick | build |
| Close on the cable, not the plug body | **gripper as a caliper**: the cable (about 3-4 mm) closes further than the plug body (about 6-7 mm), so one number separates nothing / cable / body. Thresholds only if the labelled groups are clearly apart | same as a miss | one extra pick | build (thresholds from pilot) |
| Grasp too far back, tilted, or the tip covered | wrist classifier at the close (labels: good / tilted / too far back / cable / missed) | same as a miss | one extra pick | shadow first, build if it beats the caliper alone |
| Plug pushed away by the jaws while approaching | none needed: ACT sees the new pose and is memoryless | ACT continues | - | covered by demos that include nudged plugs |
| Plug lies somewhere ACT never saw (edge of reach, under its own cable) | front camera: plug outside the pickup area seen in demos | ask me to move it; not counted as a policy failure | a wasted attempt | next |

## Lift and turn (the wrist turn so the plug points down)

| Risk | Signal | Response | False alarm costs | Tag |
|---|---|---|---|---|
| Plug drops (cable drag, weak grip) | gripper position closes further, gripper load drops | open, lift, reset ACT, pick again from here | one extra pick | build |
| Plug twists or slides in the jaws but is still held | **in-hand change**: the wrist camera is fixed to the jaws, so a held plug that has not moved looks the same in the jaw region the whole carry, however the arm moves. Compare the jaw-region crop now against the crop taken at grasp time (features from the grip classifier's backbone). Threshold from good carries in the demos | put the plug down, release, re-pick from here | one extra pick | shadow (needs the wrist view check below) |
| The cable wraps around the wrist on the turn | in-hand change, or the guard's load ceiling | stop, takeover | - | demos always turn the same direction |

**Check before building the in-hand detector:** hold the plug turned tip-down and look at the wrist view
(`python -m plugsense.cameras`). If the jaws and plug are not in view in that pose, this detector is dropped.

## Line up over the port

| Risk | Signal | Response | False alarm costs | Tag |
|---|---|---|---|---|
| Misaligned beyond the port's chamfer, because ACT plays 30 steps (1 s) blind between looks | - | **replan by stage**: long chunks in free space, short chunks (about 10 steps) once a good grasp is near the port. Inference is 0.18 s, so this is affordable | slower approach | build (one config value), not A/B tested |
| The wrist camera faces sideways after the turn and cannot see the port | check above | front camera only; it cannot judge depth along its own line of sight. Fix: a small mirror beside the bank gives the front camera a second angle | - | next, if the view check fails |
| Wrong port (the bank has several on top) | display stays dark | normal retry | - | demos only use one port |

## Plug in

| Risk | Signal | Response | False alarm costs | Tag |
|---|---|---|---|---|
| Jam (tilted entry) | guard: pressing while stalled (v3) | back off to 0.8 s before the stall, ACT again | a short delay | build (v3, recalibrated) |
| Plug pushed back into the jaws on contact | in-hand change (the exposed metal tip gets shorter) | lift, put down, re-pick | one extra pick | shadow |
| Plug slips while partly in the port | in-hand change, or the gripper position during the push | **do not open** (it would leave the plug stuck at an angle): takeover | my time | build |
| Seated but the display stays dark (bank asleep or full) | display check misses it | I label the wrist frame at the end: seated or not. Two success signals, electrical and visual | a false failure in the numbers | build (label only) |
| Pushing too hard | guard ceiling | stop | - | build (v3) |

## Release and reset

| Risk | Signal | Response | Tag |
|---|---|---|---|
| Pulling the plug out while leaving | - | open the jaws in place, then move up along the plug (already in `record` and `loop`) | build (done) |
| My resets are too similar, so the demos are narrow | - | place the plug from a list of marked spots and angles, logged per attempt | build (a printed sheet) |
| Self-reset: the arm unplugs and drops the plug somewhere new | - | a second learned skill | next |

## Retrying: the ladder

On a miss, drop or slip, the arm does not always go home:
1. **From here:** open, lift 4 cm, reset ACT, continue. ACT has no memory, so it does not know it is retrying.
   It only works if the demos include picks that start mid-air (the recovery demos).
2. **From home,** after 2 failures from here.
3. **Me,** after 2 failures from home. My fix is saved as a correction for the next round.

Plus a time limit per attempt, so it never loops forever.

**Training it:** recovery demos start AFTER a drop, never with it. In normal teleop, let the plug fall,
then start a new recording from where the arm is (`record --from-here`) and pick it up again. About
20 of these beside about 50 normal demos. If retrying from here fails a lot, use 3-4 saved poses instead
(fewer, fixed states are easier to cover with demos).

**The one A/B on the arm:** plain ACT vs ACT with the ladder, interleaved. Measured: lit rate (Wilson
95%), and **time to success**: retrying from here should be clearly faster than going home.

## Across the whole system

| Risk | Response | Tag |
|---|---|---|
| Detector data: slips and bad grips are rare in good teleop | record them on purpose in separate sessions, kept OUT of ACT's dataset. Staged slips may not look like real ones: report that | build |
| The front camera gets bumped (ACT fails silently) | at the start of each attempt, line up the frame against the saved background on fixed things (the plate, the bank); stop if it moved more than a few pixels | build |
| Servos overheat in long sessions | read each servo's temperature; pause above 55 C | build |
| Plug and port wear over hundreds of insertions | log an insertion count | build (a counter) |
| Failure breakdown needs hand labelling | **stage labels from signals**: from the gripper state, the guard being armed and the display, each tick is pick / carry / line-up / plug-in, so every failure gets its stage for free. Spot-check against video | build |
| Few attempts, noisy numbers | interleave conditions, Wilson intervals, report counts not just rates | build (v3) |

## Limitations (in the write-up)

- USB-C is reversible, which removes a whole class of failure a keyed car connector has.
- One plug, one bank, one desk, my labels.
- The cable is light; a car cable's weight would change the drop risk entirely.

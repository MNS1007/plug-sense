# plug-sense v3: a depot that learns its fleet

Written 2026-11-27. The result goes to RoboDock (Celine Wang, cc Zinny Weli) on Tue 2026-12-01.
The code is written and unit-tested on a simulated arm (`plugsense/fleet.py`, `plugsense/locate.py`).
Nothing has run on the arm yet. All numbers below are targets to measure, not results.

This replaces PLAN-v2.md, which never ran. It keeps v2's five parking positions and its
false-latch count.

## The idea

A robotaxi depot charges the same vehicles every day. Each car parks a little differently, and
a new one shows up now and then. A charging robot should need a human once per vehicle at most.
After that it should remember the vehicle and plug in by itself wherever it is parked.

Everything runs on the desk with the SO-101 pair and the v1 power bank. No cars, no markers.

| Depot | Desk |
|---|---|
| a vehicle | the power bank resting on one prop: `flat` on the plate, `tilt` on a book, `raised` on a box; `tilt2` (tilted the other way) is held back |
| parking differently | the prop and bank placed at tape marks P0 to P4 |
| fleet system says which car arrived | the visit sequence names the vehicle |
| remote operator | Nithin with the leader arm |
| charger reports a session | the bank's display, read by the front camera |

## How a visit works (`python -m plugsense.fleet run`)

1. **Find the bank.** The front camera compares the work area with a saved picture of it empty.
   The largest changed region is the bank and its prop; its centre and angle are the parking pose.
2. **New vehicle?** Drag a box around its display once, then teach the plug-in and pull-out with
   the leader arm. That is one intervention. The taught push is saved for that vehicle.
3. **Known vehicle.** Predict a joint offset for where it is parked now, from all its earlier lit
   seats. A map from parking pose to offset is fitted across every vehicle, with one intercept per
   vehicle, so what one vehicle taught about moving along the plate helps the others.
4. **Push** the vehicle's taught motion shifted by that offset (v1's trimmed replay), then a
   spiral of pan and elbow nudges: 5 pushes by default. The display decides each one.
5. **Ask for help** if all 5 stay dark: seat it with the leader arm. One intervention.
6. **Remember.** Every lit seat, taught, automatic or helped, is added to the vehicle's memory.

The `fixed` method is the baseline: the same taught push per vehicle, no offset, no help, nothing learned.

The headline is interventions per visit and time to latch as visits go on, plus how often the
push's depth check said "seated" while the display stayed dark.

## Props

- The follower and leader arms, the v1 power bank with the plug fixed rigidly to the jaw.
- Tape for P0 to P4. P0 is where each vehicle is taught; P1/P2 are ±2 cm along x; P3/P4 are
  ±2 cm along y with about 10 degrees of rotation.
- A book and a small box as props. Mark where the bank sits on each prop with tape, so the same
  vehicle always looks the same.
- The display must face the front camera on every prop.

## Commands (Nithin runs these; conda env `lerobot`)

```
cd ~/developer/plug-sense
python -m plugsense.fleet setup                 # arm at start, work area empty; drag the work-area box
python -m plugsense.fleet locate --frames 60    # G1: bank on the plate, prints jitter and PASS/FAIL
python -m plugsense.fleet sequence --out data/fleet/seq1.json
python -m plugsense.fleet run --sequence data/fleet/seq1.json --method memory --mic-device 1
python -m plugsense.fleet run --sequence data/fleet/seq1.json --method fixed --mic-device 1
python -m plugsense.fleet report data/fleet/runs/<memory run> data/fleet/runs/<fixed run>
```

A stopped run continues with `--run data/fleet/runs/<run>`. Each push is saved with servo signals,
audio and a photo, as in v1.

## Gates

| Gate | Test | Pass | If it fails |
|---|---|---|---|
| G1 locate | `fleet locate`, 60 frames, each prop | jitter under 1.5 px and 0.5 degrees | tighten the work area, raise `--frames`, check lighting or shadows from the arm |
| G2 revisit | visits 1 to 3 teach each vehicle at P0; then `flat` at P0 again twice | lit on the first push | check the bank sits on its tape marks, then the replay as in v1 |
| G3 offset | the first P1 to P4 visits | some latch by themselves; misses go to help | that is the expected start of the curve; after 3 to 4 seats per vehicle the map should carry it |

## Schedule

| When | Arm work (Nithin) | Off-arm work (Claude) |
|---|---|---|
| Fri Nov 27 | tape marks, props, `setup`, G1 on each prop | done: locate, memory, runner, report, tests |
| Sat Nov 28 | memory run on seq1 (30 visits), then fixed on seq1 | report and plots; draft the page. **Sendable by Saturday night.** |
| Sun Nov 29 | second sequence (`--seed 2`) with memory, continuing the same memory file | Wilson intervals by position; the false-latch table |
| Mon Nov 30 | record a 30-second clip: `tilt2` needs help once, then plugs in alone at a new spot | page, README section, limitations; draft the message |
| Tue Dec 1 | send | |

## Report (Dec 1)

- Interventions so far and seconds to latch against visit number, memory against fixed.
- Latching without help, by position, with Wilson 95% intervals.
- `tilt2`: its first visit compared with its later ones.
- Depth check against the display: how many pushes looked seated but stayed dark.
- Limitations, written plainly: the bank on a table stands in for a car, the plug is USB-C not
  CCS/NACS, there is no cable weight, the "remote operator" is in the room, the parking pose comes
  from a fixed camera and a known empty background, and there is one power bank.

Not claimed: a new method, millimetre accuracy, or any rate beyond what was measured.

## Questions for Celine (in the message, not assumptions)

- How do they find the port today, and how much does parking vary in a depot?
- When a plug-in fails, who handles it, and what does one intervention cost them?
- Do they see the same vehicles every day, so a memory per vehicle is worth having?

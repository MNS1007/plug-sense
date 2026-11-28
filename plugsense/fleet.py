"""A depot that learns its fleet: remember each vehicle, plug in wherever it parks, ask for help only once.

  python -m plugsense.fleet setup                          # save the empty work area (once, and after moving the camera)
  python -m plugsense.fleet locate --frames 60             # G1: how steady is the bank's measured pose?
  python -m plugsense.fleet sequence --out data/fleet/seq1.json
  python -m plugsense.fleet run --sequence data/fleet/seq1.json --method memory --mic-device 1
  python -m plugsense.fleet run --sequence data/fleet/seq1.json --method fixed --mic-device 1
  python -m plugsense.fleet report data/fleet/runs/<run> [<run> ...]

A "vehicle" is the power bank resting on one prop (flat on the plate, tilted on a book, raised
on a box), and each one is taught once. A "parking position" is one of the tape marks P0 to P4.

For each visit the front camera finds the bank by its outline (plugsense.locate). Then:

  memory  Unknown vehicle: you teach it once with the leader arm (one intervention).
          Known vehicle: its taught push is shifted by a joint offset predicted from where it
          is parked now, tried with a small spiral of nudges, and checked on the display.
          If every try stays dark, you seat the plug with the leader arm (one intervention).
          Every lit seat, taught, automatic or helped, is added to the vehicle's memory.
  fixed   The same taught push for each vehicle with no parking offset and no help: the
          baseline. It needs the vehicles taught first by a memory run.

Offsets are in encoder counts, like everything else in plugsense. The map from parking pose
to offset is fitted from all seats together, with one intercept per vehicle, so a vehicle
seen once already benefits from what the others taught about moving along the plate.
KEEP A HAND NEAR THE POWER SWITCH.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path

import cv2
import numpy as np

from plugsense import display, locate
from plugsense.arm import ARM, ELBOW, PAN

logging.getLogger("lerobot.robots.utils").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parent.parent / "data" / "fleet"
TWIST = ARM.index("wrist_roll")
SCALE = np.array([20.0, 20.0, 5.0])   # pixels, pixels, degrees: one unit of each costs the same in the fit
RIDGE = 0.05                          # only keeps the fit stable; a larger value shrinks the map with few seats
MAX_SHIFT = 120.0                     # counts; a larger prediction is clipped and flagged
POSITIONS = ["P0", "P1", "P2", "P3", "P4"]


# ---------------------------------------------------------------- memory

class Memory:
    """data/fleet/memory.json: per vehicle, its display box, its taught push and every lit seat."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.d = json.loads(self.path.read_text()) if self.path.exists() else {"vehicles": {}}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.d, indent=1))

    def known(self, name: str) -> bool:
        return name in self.d["vehicles"]

    def taught(self, name: str) -> bool:
        """The vehicle has been taught: it has at least one seat (the display box alone is not enough)."""
        return self.known(name) and bool(self.vehicle(name)["seats"])

    def vehicle(self, name: str) -> dict:
        return self.d["vehicles"][name]

    def skill_path(self, name: str) -> Path:
        return self.path.parent / "skills" / f"{name}.json"

    def add_vehicle(self, name: str, pose: locate.Pose, box_offset) -> None:
        """box_offset: the display box relative to the bank's centre, (dx0, dy0, dx1, dy1) in pixels."""
        self.d["vehicles"][name] = {"ref": pose.as_dict(), "box": [float(v) for v in box_offset], "seats": []}

    def add_seat(self, name: str, pose: locate.Pose, shift, source: str, visit: int, lit: bool) -> None:
        shift = np.asarray(shift, float).copy()
        shift[TWIST] = 0.0
        self.vehicle(name)["seats"].append({"pose": pose.as_dict(), "shift": shift.round(1).tolist(),
                                            "source": source, "visit": visit, "lit": bool(lit)})

    def features(self, name: str, pose: locate.Pose) -> np.ndarray:
        ref = self.vehicle(name)["ref"]
        return np.array([pose.x - ref["x"], pose.y - ref["y"], locate.wrap(pose.angle - ref["angle"])]) / SCALE

    def _seats(self, name: str):
        seats = [s for s in self.vehicle(name)["seats"] if s["lit"]]
        X = np.array([self.features(name, locate.Pose(**s["pose"])) for s in seats]).reshape(-1, 3)
        Y = np.array([s["shift"] for s in seats], float).reshape(-1, len(ARM))
        return X, Y

    def slope(self) -> np.ndarray:
        """3 x 5 map from scaled parking pose to joint offset, shared by all vehicles.

        Each vehicle's seats are centred on their own mean, which removes its intercept, and the
        rest is a ridge fit. With too few seats the map is zero: offsets come from the nearest memory alone.
        """
        xs, ys = [], []
        for name in self.d["vehicles"]:
            X, Y = self._seats(name)
            if len(X) >= 2:
                xs.append(X - X.mean(0))
                ys.append(Y - Y.mean(0))
        if not xs:
            return np.zeros((3, len(ARM)))
        X, Y = np.vstack(xs), np.vstack(ys)
        if len(X) < 3:
            return np.zeros((3, len(ARM)))
        J = np.linalg.solve(X.T @ X + RIDGE * np.eye(3), X.T @ Y)
        J[:, TWIST] = 0.0
        return J

    def predict(self, name: str, pose: locate.Pose) -> tuple[np.ndarray | None, bool]:
        """Joint offset for the taught push of this vehicle parked at pose. Returns (offset, clipped)."""
        X, Y = self._seats(name)
        if not len(X):
            return None, False
        J = self.slope()
        intercept = (Y - X @ J).mean(0)
        shift = self.features(name, pose) @ J + intercept
        shift[TWIST] = 0.0
        clipped = bool(np.abs(shift).max() > MAX_SHIFT)
        return np.clip(shift, -MAX_SHIFT, MAX_SHIFT), clipped


def place_box(box_offset, pose: locate.Pose, shape) -> tuple[int, int, int, int]:
    """The vehicle's display box moved with the bank's centre, kept inside the picture."""
    h, w = shape[:2]
    dx0, dy0, dx1, dy1 = box_offset
    x0, x1 = int(np.clip(pose.x + dx0, 0, w - 2)), int(np.clip(pose.x + dx1, 1, w - 1))
    y0, y1 = int(np.clip(pose.y + dy0, 0, h - 2)), int(np.clip(pose.y + dy1, 1, h - 1))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def spiral(steps: list[float]) -> list[np.ndarray]:
    """Nudges for successive tries: none, then pan and elbow both ways at each step size."""
    out = [np.zeros(len(ARM))]
    for s in steps:
        for j, sign in ((PAN, 1), (PAN, -1), (ELBOW, 1), (ELBOW, -1)):
            off = np.zeros(len(ARM))
            off[j] = sign * s
            out.append(off)
    return out


# ---------------------------------------------------------------- one visit

def run_visit(memory: Memory, v: dict, pose: locate.Pose, method: str, trial, ask_help, teach_new) -> dict:
    """Decide what to do for one visit and record it. The hardware is behind three callables:

    trial(shift) -> retry.run_trial result for the vehicle's taught push shifted by `shift`
    ask_help()   -> {"shift", "lit"} after you seated the plug with the leader arm, or None
    teach_new()  -> {"lit"} after you taught this vehicle from scratch, or None
    """
    name, rec = v["vehicle"], {"visit": v["visit"], "vehicle": v["vehicle"], "position": v["position"],
                               "method": method, "pose": pose.as_dict(), "interventions": 0}
    t0 = time.monotonic()
    if not memory.taught(name):
        if method != "memory":
            raise SystemExit(f"vehicle '{name}' was never taught. Run the memory method first.")
        taught = teach_new()
        rec.update(source="taught", interventions=1, latched=bool(taught and taught["lit"]), shift=[0.0] * len(ARM))
        if taught:
            memory.add_seat(name, pose, np.zeros(len(ARM)), "taught", v["visit"], taught["lit"])
        rec["seconds"] = round(time.monotonic() - t0, 1)
        return rec

    if method == "memory":
        shift, clipped = memory.predict(name, pose)
        if shift is None:
            shift, clipped = np.zeros(len(ARM)), False
    else:
        shift, clipped = np.zeros(len(ARM)), False
    rec.update(shift=shift.round(1).tolist(), clipped=clipped)
    t = trial(shift)
    rec.update(pushes=t["pushes"], lit_on=t["lit_on"])
    if t["lit_on"]:
        used = np.asarray(t["pushes"][-1]["offset"], float)  # the predicted shift plus the nudge that worked
        rec.update(source="auto", latched=True)
        if method == "memory":
            memory.add_seat(name, pose, used, "auto", v["visit"], True)
    elif method == "memory":
        helped = ask_help()
        rec.update(source="help", interventions=1, latched=bool(helped and helped["lit"]))
        if helped:
            memory.add_seat(name, pose, helped["shift"], "help", v["visit"], helped["lit"])
    else:
        rec.update(source="none", latched=False)
    rec["seconds"] = round(time.monotonic() - t0, 1)
    return rec


# ---------------------------------------------------------------- visit sequence

def make_sequence(vehicles: list[str], visits: int, new: str | None, new_at: int, seed: int) -> list[dict]:
    """Each vehicle first appears at P0 (where it is taught), then random vehicles and positions.
    The held-out vehicle `new` appears first at visit new_at, then joins the random draw."""
    rng = random.Random(seed)
    seq = [{"vehicle": n, "position": "P0"} for n in vehicles]
    while len(seq) < visits:
        k = len(seq) + 1
        pool = vehicles + ([new] if new and k > new_at else [])
        seq.append({"vehicle": new, "position": rng.choice(POSITIONS)} if new and k == new_at
                   else {"vehicle": rng.choice(pool), "position": rng.choice(POSITIONS)})
    return [{"visit": i + 1, **s} for i, s in enumerate(seq[:visits])]


# ---------------------------------------------------------------- report

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(max(0.0, mid - half), 3), round(min(1.0, mid + half), 3)


def summarize(visits: list[dict]) -> dict:
    """Numbers for one run. Taught visits are counted apart: they are the one-off cost of a new vehicle."""
    later = [v for v in visits if v["source"] != "taught"]
    auto = [v for v in later if v["source"] == "auto"]
    times = sorted(v["seconds"] for v in later if v["latched"])
    pushes = [p for v in later for p in v.get("pushes", [])]
    seated_dark = sum(1 for p in pushes if p.get("outcome") == "seated" and not p["lit"])
    half = len(later) // 2
    by_pos = {}
    for pos in POSITIONS:
        vs = [v for v in later if v["position"] == pos]
        k = sum(v["source"] == "auto" for v in vs)
        by_pos[pos] = {"auto": k, "visits": len(vs), "wilson95": wilson(k, len(vs))}
    return {
        "visits": len(visits), "taught": len(visits) - len(later),
        "later_visits": len(later), "auto_latched": len(auto), "auto_wilson95": wilson(len(auto), len(later)),
        "interventions_after_teaching": sum(v["interventions"] for v in later),
        "interventions_first_half": sum(v["interventions"] for v in later[:half]),
        "interventions_second_half": sum(v["interventions"] for v in later[half:]),
        "seconds_median": round(float(np.median(times)), 1) if times else None,
        "seconds_p90": round(float(np.percentile(times, 90)), 1) if times else None,
        "pushes": len(pushes),
        "verdict_seated_but_dark": seated_dark,
        "verdict_vs_display": {f"{o}/{'lit' if lit else 'dark'}": sum(1 for p in pushes if p.get("outcome") == o and p["lit"] == lit)
                               for o in ("seated", "jammed", "overrun") for lit in (True, False)},
        "by_position": by_pos,
    }


def load_run(folder: Path) -> list[dict]:
    path = Path(folder) / "visits.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def plot(runs: dict[str, list[dict]], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for label, visits in runs.items():
        n = [v["visit"] for v in visits]
        a.step(n, np.cumsum([v["interventions"] for v in visits]), where="post", label=label)
        b.plot(n, [v["seconds"] if v["latched"] else np.nan for v in visits], "o-", ms=3, label=label)
    a.set_ylabel("interventions so far")
    b.set_ylabel("seconds to latch")
    b.set_xlabel("visit")
    a.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)


# ---------------------------------------------------------------- hardware

def pick_box(frame, title: str):
    """Drag a box around the power bank's display, then press Enter."""
    print(f"{title}: drag a box around the display, then press Enter (c cancels).")
    x, y, w, h = cv2.selectROI(title, frame, showCrosshair=False)
    cv2.destroyWindow(title)
    cv2.waitKey(1)
    return None if w == 0 or h == 0 else (x, y, x + w, y + h)


def load_setup():
    meta = ROOT / "setup.json"
    if not meta.exists():
        raise SystemExit("Run `python -m plugsense.fleet setup` first.")
    d = json.loads(meta.read_text())
    return cv2.imread(str(ROOT / "background.jpg")), tuple(d["area"])


def grab(cam, n: int) -> list:
    frames = []
    for _ in range(n):
        f = cam.fresh(timeout=2.0)
        if f is not None:
            frames.append(f)
    return frames


def cmd_setup(a):
    from plugsense.cameras import Camera
    cam = Camera(a.front, 1280, 720, name="front")
    try:
        input("Arm at the start pose, NOTHING in the work area (bank and props off the plate). Press Enter.")
        frames = grab(cam, 15)
        bg = np.median(np.stack(frames), axis=0).astype(np.uint8)
        area = pick_box(bg, "work area")
        if area is None:
            print("No area chosen; nothing saved.")
            return
        ROOT.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ROOT / "background.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 97])
        (ROOT / "setup.json").write_text(json.dumps({"area": area, "front": a.front}))
        print(f"saved {ROOT / 'background.jpg'} and the work area {area}")
    finally:
        cam.close()


def cmd_locate(a):
    from plugsense.cameras import Camera
    bg, area = load_setup()
    cam = Camera(a.front, 1280, 720, name="front")
    try:
        input("Put the bank (on its prop) in the work area, arm at the start pose. Press Enter.")
        frames = grab(cam, a.frames)
        pose, spread = locate.steady(frames, bg, area)
        print("pose:", pose.as_dict() if pose else None)
        print("spread:", spread)
        if pose:
            f = frames[-1].copy()
            box = cv2.boxPoints(((pose.x, pose.y), (pose.length, pose.width), pose.angle)).astype(int)
            cv2.drawContours(f, [box], 0, (0, 255, 0), 2)
            cv2.rectangle(f, area[:2], area[2:], (255, 0, 0), 1)
            out = ROOT / "locate_check.jpg"
            cv2.imwrite(str(out), f)
            print(f"outline drawn on {out}")
            ok = spread["x_std_px"] < 1.5 and spread["y_std_px"] < 1.5 and spread["angle_std_deg"] < 0.5
            print("G1", "PASS" if ok else "FAIL: average more frames (--frames) or tighten the work area")
    finally:
        cam.close()


def cmd_sequence(a):
    vehicles = [s.strip() for s in a.vehicles.split(",") if s.strip()]
    seq = make_sequence(vehicles, a.visits, a.new or None, a.new_at, a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(seq, indent=1))
    for v in seq:
        print(f"{v['visit']:>3}  {v['vehicle']:<10} {v['position']}")
    print(f"saved {out}")


def cmd_report(a):
    runs = {Path(r).name + " " + (load_run(r)[0]["method"] if load_run(r) else ""): load_run(r) for r in a.runs}
    for label, visits in runs.items():
        print(f"\n== {label}")
        print(json.dumps(summarize(visits), indent=1))
    out = Path(a.runs[0]) / "fleet_plot.png"
    plot(runs, out)
    print(f"\nplot: {out}")


def cmd_run(a):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    from plugsense import demo, retry
    from plugsense.arm import Arm
    from plugsense.attempt_log import FOLLOWER_PORT, LEADER_PORT, Mic
    from plugsense.cameras import Camera
    from plugsense.gate import save_push

    bg, area = load_setup()
    seq = json.loads(Path(a.sequence).read_text())
    memory = Memory(Path(a.memory))
    run = Path(a.run) if a.run else ROOT / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}-{a.method}"
    run.mkdir(parents=True, exist_ok=True)
    done = {v["visit"] for v in load_run(run)}
    (run / "run.json").write_text(json.dumps({"sequence": str(a.sequence), "method": a.method, "memory": str(a.memory),
                                              "tries": a.tries, "spiral": a.spiral, "note": a.note}, indent=1))
    nudges = spiral([float(s) for s in a.spiral.split(",") if s.strip()])

    robot = SO101Follower(SO101FollowerConfig(port=FOLLOWER_PORT, id="follower", max_relative_target=10.0))
    leader = SO101Leader(SO101LeaderConfig(port=LEADER_PORT, id="leader"))
    robot.connect()
    leader.connect()
    arm = Arm.from_robot(robot)
    cam = Camera(a.front, 1280, 720, name="front")
    mic = Mic(int(a.mic_device) if a.mic_device and a.mic_device.isdigit() else a.mic_device) if a.mic_device else None
    home = None
    try:
        home = demo.get_home(robot, leader, arm)
        for v in seq:
            if v["visit"] in done:
                continue
            arm.sync_goal()
            arm.goto(home, speed=300.0)
            input(f"\nVisit {v['visit']}/{len(seq)}: put vehicle '{v['vehicle']}' at {v['position']}. Display dark? Press Enter.")
            pose, spread = locate.steady(grab(cam, 10), bg, area)
            while pose is None:
                input("  Could not find the bank in the work area. Check it is inside the box and press Enter.")
                pose, spread = locate.steady(grab(cam, 10), bg, area)
            name = v["vehicle"]
            frame = cam.fresh(timeout=2.0)
            cv2.imwrite(str(run / f"v{v['visit']:02d}-before.jpg"), frame)

            if not memory.known(name):
                box = None
                while box is None:
                    box = pick_box(frame, f"display of {name}")
                memory.add_vehicle(name, pose, (box[0] - pose.x, box[1] - pose.y, box[2] - pose.x, box[3] - pose.y))
            vbox = place_box(memory.vehicle(name)["box"], pose, frame.shape)

            def read_share():
                return display.share(cam.fresh(timeout=2.0), vbox)

            def wait_dark(limit=15.0) -> bool:
                t0 = time.monotonic()
                while read_share() >= display.LIT_SHARE / 2:
                    if time.monotonic() - t0 > limit:
                        return False
                    time.sleep(0.5)
                return True

            def lit_within(dark, seconds=4.0) -> bool:
                t0 = time.monotonic()
                while time.monotonic() - t0 < seconds:
                    if read_share() - dark >= display.LIT_SHARE:
                        return True
                    time.sleep(0.2)
                return False

            skill_file = memory.skill_path(name)

            def teach_new():
                dark, seen = read_share(), {}
                print(f"  New vehicle '{name}': teach it once with the leader arm.")
                skill = demo.teach(robot, leader, arm, home, on_seated=lambda: seen.update(lit=lit_within(dark)))
                if skill is None:
                    return None
                skill_file.parent.mkdir(parents=True, exist_ok=True)
                skill.save(skill_file)
                demo.save_taught(skill, skill_file.with_suffix(".taught.json"))
                input("  Lower the leader arm onto the desk. Press Enter.")
                arm.sync_goal()
                print(f"  display while seated: {'LIT' if seen.get('lit') else 'dark'}")
                return {"lit": bool(seen.get("lit"))}

            skill = demo.Skill.load(skill_file) if skill_file.exists() else None

            def pull(offset, was_lit):
                arm.replay(skill.pull, offset)
                if was_lit and not wait_dark():
                    arm.relax()
                    input("  The display is still lit, so the plug seems to be in. Pull it out by hand, then press Enter. ")
                    arm.sync_goal()
                    wait_dark()

            def on_push(r):
                tag = f"v{v['visit']:02d}-try{r['attempt']}"
                cv2.imwrite(str(run / f"{tag}.jpg"), cam.fresh(timeout=2.0))
                print(f"  {tag}: display {'LIT ' if r['lit'] else 'dark'}, depth {r['frac']:.2f} ({r['outcome']})")
                save_push(run / tag, dict(r), {"visit": v["visit"], "vehicle": name, "position": v["position"]}, mic)

            def trial(shift):
                wait_dark()
                print(f"  offset {dict(zip(ARM, np.round(shift).astype(int).tolist()))}")
                outcomes = []  # run_trial keeps only a few fields per push; the depth verdict is added back here
                t = retry.run_trial(arm, skill, home, read_share, pull, nudges, a.tries, shift,
                                    lambda r: (outcomes.append(r["outcome"]), on_push(r)))
                for p, o in zip(t["pushes"], outcomes):
                    p["outcome"] = o
                return t

            def ask_help():
                print("  Out of tries. Seat the plug with the leader arm (this counts as one intervention).")
                arm.sync_goal()
                arm.goto(home, speed=300.0)
                dark = read_share()
                if not demo.wait_for_match(robot, leader):
                    return None
                demo.teleop(robot, leader, arm, "  You have control. SEAT the plug, press Enter while it is seated.")
                seated = arm.pos()
                lit = lit_within(dark)
                print(f"  display: {'LIT' if lit else 'dark'}")
                demo.teleop(robot, leader, arm, "  Now pull the plug out and lift clear of the port. Press Enter.")
                input("  Lower the leader arm onto the desk. Press Enter.")
                arm.sync_goal()
                return {"shift": (seated - skill.seat).tolist(), "lit": lit}

            rec = run_visit(memory, v, pose, a.method, trial, ask_help, teach_new)
            rec["pose_spread"] = spread
            if a.method == "memory":
                memory.save()
            with open(run / "visits.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  -> {rec['source']}, latched {rec['latched']}, {rec['seconds']} s, interventions {rec['interventions']}")
    except KeyboardInterrupt:
        print("\nstopped (rerun with --run to continue where it stopped)")
    finally:
        visits = load_run(run)
        if visits:
            print("\n" + json.dumps(summarize(visits), indent=1))
        print(f"saved under {run}")
        try:
            arm.sync_goal()
            if home is not None and input("\nReturn to the start pose first? [Y/n] ").strip().lower() != "n":
                input("Make sure the plug is out of the port (pull it by hand if needed), then press Enter.")
                arm.sync_goal()
                arm.goto(home, speed=200.0)
            input("HOLD THE FOLLOWER ARM with your hand, then press Enter. The motors will let go.")
        except (EOFError, KeyboardInterrupt):
            pass
        cam.close()
        if mic:
            mic.close()
        leader.disconnect()
        robot.disconnect()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("--front", type=int, default=0)
    s = sub.add_parser("locate")
    s.add_argument("--front", type=int, default=0)
    s.add_argument("--frames", type=int, default=60)
    s = sub.add_parser("sequence")
    s.add_argument("--vehicles", default="flat,tilt,raised")
    s.add_argument("--new", default="tilt2", help="held-out vehicle, first seen at --new-at ('' for none)")
    s.add_argument("--new-at", type=int, default=21)
    s.add_argument("--visits", type=int, default=30)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--out", default=str(ROOT / "seq1.json"))
    s = sub.add_parser("run")
    s.add_argument("--sequence", required=True)
    s.add_argument("--method", choices=["memory", "fixed"], default="memory")
    s.add_argument("--memory", default=str(ROOT / "memory.json"))
    s.add_argument("--run", default="", help="an earlier run folder to continue")
    s.add_argument("--tries", type=int, default=5, help="pushes per visit before asking for help")
    s.add_argument("--spiral", default="4", help="nudge sizes in counts, e.g. 4,8")
    s.add_argument("--front", type=int, default=0)
    s.add_argument("--mic-device", default=None)
    s.add_argument("--note", default="")
    s = sub.add_parser("report")
    s.add_argument("runs", nargs="+")
    a = ap.parse_args()
    {"setup": cmd_setup, "locate": cmd_locate, "sequence": cmd_sequence, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

"""Learning rounds: ACT plugs in, the guard stops it forcing the port, you step in only when it is stuck.

  python -m plugsense.loop setup                       # once: arm to ACT's start pose, then a picture of the empty work area
  python -m plugsense.guard calibrate                  # once: safety limits from the logged pushes
  python -m plugsense.loop check                       # offline: files, checkpoint, look time (no camera, no motor)
  python -m plugsense.loop run --round 0 --policy outputs/act_stiff/pretrained_model --guard shadow --positions P0 --per-position 3
  python -m plugsense.loop run --round 0 --policy outputs/act_stiff/pretrained_model
  python -m plugsense.loop report data/loop/round0 [data/loop/round1 ...]
  python -m plugsense.loop plot data/loop/round0 [data/loop/round1 ...] [--episode 4]
  python -m plugsense.loop build --round 1 --rounds data/loop/round0
  modal run --detach train_act_modal.py --dataset plug_train1 --steps 20000

One attempt, every control tick at 30 Hz:
  ACT sees both cameras and the joints and moves the arm. Nothing is replayed.
  The guard (plugsense.guard) watches servo load and motion. When the arm presses too hard,
  pushes sideways, or presses without moving for too long, the supervisor holds the arm still
  (the push force goes away) and watches the display.
    lit for 1 s -> done: ACT plugged it in
    still dark  -> back off to where the arm was before it got stuck, and ACT tries again with a fresh look
  After --max-stops stops, or --policy-seconds, or when you press Enter, you take over with the
  leader arm and seat it. That part is saved as its own episode: a correction that starts where ACT got stuck.
  With --guard shadow the guard only writes down where it would have stopped, and never acts.

v4 (--box fixed, loose plug), with --grip on (plugsense.recover):
  a bad grasp (missed, on the cable, tilted) or a drop while carrying -> retry from here (open the
  jaws, a short move toward the start pose, ACT again), then from the start pose, then the person.
  A drop right after pressing may leave the plug in the port: the jaws stay shut and the person takes over.
  After a good grasp ACT looks again every --replan-near steps. In the other grip modes all of this
  is only written down. Every attempt records its stage (pick / carry / insert) tick by tick.

The front camera reads the display; the box follows the bank (plugsense.locate), so the bank
can sit at any of the tape marks P0 to P4. Held-out positions are never trained on.

Attempts are recorded into the LeRobot dataset plug_rollout<N> (~/.cache/huggingface/lerobot/local),
with servo signals and guard events under data/loop/round<N>/. `build` writes the training set
plug_train<N>: the base demonstrations, plus attempts ACT finished by itself without a single
stop, plus your corrections that lit the display, from training positions only.
KEEP A HAND NEAR THE POWER SWITCH.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import queue
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from plugsense import display
from plugsense.guard import Guard, Limits

logging.getLogger("lerobot.robots.utils").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parent.parent / "data" / "loop"
LEROBOT_DATA = Path.home() / ".cache/huggingface/lerobot/local"
TASK = "Insert the USB-C plug into the port"
POSITIONS = ["P0", "P1", "P2", "P3", "P4"]
HELD_OUT = ["P2", "P4"]
HZ = 30.0


# ---------------------------------------------------------------- the supervisor (no hardware)

class Supervisor:
    """Decides, every tick, who moves the arm. update() returns one of:

    policy    let ACT move
    hold      keep the arm still (after a guard stop, or while checking that a lit display stays lit)
    backoff   move back to where the arm was before it got stuck
    success   the display has stayed lit for confirm_s
    takeover  hand over to the person (too many stops, or out of time)
    """

    def __init__(self, guard: Guard, t0: float, limit_s: float = 40.0, max_stops: int = 2,
                 check_s: float = 1.5, backoff_s: float = 0.8, confirm_s: float = 1.0, shadow: bool = False):
        self.guard, self.t0, self.limit_s, self.max_stops = guard, t0, limit_s, max_stops
        self.check_s, self.backoff_s, self.confirm_s, self.shadow = check_s, backoff_s, confirm_s, shadow
        self.state, self.since = "policy", t0
        self.lit_since: float | None = None
        self.stops: list[dict] = []
        self.takeover_reason: str | None = None

    def real_stops(self) -> list[dict]:
        return [s for s in self.stops if not s.get("shadow")]

    def update(self, t: float, pos, load, lit: bool) -> str:
        if self.state in ("success", "takeover"):
            return self.state
        if lit:
            # one bright frame could be glare or the arm passing; it has to stay lit, with the arm still
            if self.lit_since is None:
                self.lit_since = t
            if t - self.lit_since >= self.confirm_s:
                self.state = "success"
                return "success"
            return "hold"
        self.lit_since = None
        if self.state == "policy":
            why = self.guard.update(t, pos, load)
            if why:
                start = self.guard.stall_start if why == "press" and self.guard.stall_start is not None else t
                stop = {"t": round(t - self.t0, 2), "reason": why, "load": [round(float(v)) for v in np.abs(load)[:4]],
                        "back_from": start}
                if self.shadow:
                    stop["shadow"] = True
                    self.stops.append(stop)
                    self.guard.reset()
                else:
                    self.stops.append(stop)
                    self.state, self.since = "hold", t
                    return "hold"
            if t - self.t0 > self.limit_s:
                self.takeover_reason = "time"
                self.state = "takeover"
                return "takeover"
            return "policy"
        if self.state == "hold":
            if t - self.since < self.check_s:
                return "hold"
            if len(self.real_stops()) >= self.max_stops:
                self.takeover_reason = "stops"
                self.state = "takeover"
                return "takeover"
            self.state, self.since = "backoff", t
            return "backoff"
        if self.state == "backoff":
            if t - self.since < self.backoff_s:
                return "backoff"
            self.guard.reset()
            self.state = "policy"
            return "policy"
        return self.state


def grip_decision(grip_pos: float, p_good: float | None, closure, threshold: float = 0.5, caliper=None) -> str:
    """At a settled close: "missed" if the gripper closed as far as it does on nothing, "cable" if it
    closed as far as it does on the cable (the caliper, when calibrated), "tilted" if the wrist
    classifier does not think the plug is held straight, else "ok". A check that is not calibrated or
    trained yet is skipped, never guessed."""
    if caliper is not None:
        read = caliper.read(grip_pos)
        if read != "body":
            return read
    elif closure is not None and not closure.holding(grip_pos):
        return "missed"
    if p_good is not None and p_good < threshold:
        return "tilted"
    return "ok"


def with_grip_modes(order: list[str], mode: str, seed: int) -> list[list[str]]:
    """[position, grip mode] per attempt. "compare" runs every position once with the grip check off
    (plain ACT) and once with it on, shuffled together, so both see the same plug starts and the same hour."""
    if mode != "compare":
        return [[p, mode] for p in order]
    pairs = [[p, m] for p in order for m in ("off", "on")]
    random.Random(seed).shuffle(pairs)
    return pairs


def back_target(history: list, t_from: float, back_s: float):
    """The pose the arm had back_s seconds before t_from (history: (t, pose) oldest first)."""
    if not history:
        return None
    earlier = [p for t, p in history if t <= t_from - back_s]
    return earlier[-1] if earlier else history[0][1]


class Lines:
    """The only reader of the terminal, so Enter is never swallowed by a leftover reader."""

    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in sys.stdin:
            self.q.put(line.strip())
        self.q.put("q")

    def drain(self) -> None:
        while not self.q.empty():
            self.q.get_nowait()

    def pressed(self) -> bool:
        """Has Enter been pressed since the last drain? Does not wait."""
        try:
            self.q.get_nowait()
            return True
        except queue.Empty:
            return False

    def ask(self, prompt: str) -> str:
        self.drain()
        print(prompt, end=" ", flush=True)
        return self.q.get()


# ---------------------------------------------------------------- choosing training data and reporting

def load_episodes(folder: Path) -> list[dict]:
    path = Path(folder) / "episodes.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def keep_for_training(episodes: list[dict]) -> list[int]:
    """Dataset episodes to learn from: attempts ACT finished by itself without one real guard stop,
    and the person's corrections that lit the display. Never from a held-out position."""
    def clean(e):
        return not [s for s in e["stops"] if not s.get("shadow")]
    # an attempt with a re-grasp has a scripted move to the start pose in it, which ACT should not copy
    return [e["episode_index"] for e in episodes
            if not e["held_out"] and e["lit"] and (e["part"] == "correction" or (e["part"] == "policy" and clean(e) and not e.get("regrasps")))]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(max(0.0, mid - half), 3), round(min(1.0, mid + half), 3)


def summarize(episodes: list[dict]) -> dict:
    """One row per attempt: did ACT finish it alone, how often did the guard stop it, did the person step in."""
    attempts = [e for e in episodes if e["part"] == "policy"]
    out = {}
    for name, group in (("held_out", [e for e in attempts if e["held_out"]]), ("trained", [e for e in attempts if not e["held_out"]])):
        k = sum(e["lit"] for e in group)
        times = [e["seconds"] for e in group if e["lit"]]
        real = [s for e in group for s in e["stops"] if not s.get("shadow")]
        shadow = [s for e in group for s in e["stops"] if s.get("shadow")]
        out[name] = {
            "attempts": len(group), "act_alone": k, "act_alone_wilson95": wilson(k, len(group)),
            "takeovers": sum(e.get("takeover") is not None for e in group),
            "guard_stops": len(real),
            "stops_by_reason": {r: sum(s["reason"] == r for s in real) for r in ("ceiling", "side", "press")},
            "shadow_would_stop": {r: sum(s["reason"] == r for s in shadow) for r in ("ceiling", "side", "press")},
            "seconds_median_when_lit": round(float(np.median(times)), 1) if times else None,
            "peak_load_sum_median": round(float(np.median([e["peak_load_sum"] for e in group]))) if group else None,
            "by_position": {p: f"{sum(e['lit'] for e in group if e['position'] == p)}/{sum(e['position'] == p for e in group)}"
                            for p in POSITIONS if any(e["position"] == p for e in group)},
        }
    modes = sorted({e.get("grip_mode", "off") for e in attempts})
    if len(modes) > 1 or modes != ["off"]:
        out["by_grip_mode"] = {}
        for m in modes:
            g = [e for e in attempts if e.get("grip_mode", "off") == m]
            k = sum(e["lit"] for e in g)
            times = [e["seconds"] for e in g if e["lit"]]
            ev = [x for e in g for x in e.get("events", [])]
            out["by_grip_mode"][m] = {"attempts": len(g), "lit": k, "lit_wilson95": wilson(k, len(g)),
                                      "seconds_to_lit_median": round(float(np.median(times)), 1) if times else None,
                                      "regrasps": sum(e.get("regrasps", 0) for e in g),
                                      "retries_by_rung": {r: sum(x["rung"] == r for x in ev) for r in ("here", "home", "person", "shadow")},
                                      "events_by_kind": {kd: sum(x["kind"] == kd for x in ev) for kd in sorted({x["kind"] for x in ev})},
                                      "lit_after_a_retry": sum(e["lit"] for e in g if e.get("regrasps")),
                                      "pushes_with_bad_grip": bad_grip_pushes(g)}
    failed = [e for e in attempts if not e["lit"] and e.get("end_stage")]
    if failed:
        out["failed_at_stage"] = {st: sum(e["end_stage"] == st for e in failed) for st in ("pick", "carry", "insert")}
    corr = [e for e in episodes if e["part"] == "correction"]
    out["corrections"] = {"episodes": len(corr), "lit": sum(e["lit"] for e in corr)}
    out["kept_for_training"] = len(keep_for_training(episodes))
    return out


def bad_grip_pushes(attempts: list[dict]) -> int | None:
    """Attempts that pushed with a bad grip: the last grasp the arm went on from and then pressed with
    (summed load above the guard's press level) was labelled bad. A bad grasp that ACT let go of and
    re-picked by itself before pressing does not count. The labels are mine, from `grip label`, not the
    classifier's: it cannot be its own judge. None until every such grasp is labelled."""
    pushed = [[c for c in e.get("grip", []) if c["went_on"] and c.get("pressed")] for e in attempts]
    last = [p[-1] for p in pushed if p]
    if any(c.get("label") is None for c in last):
        return None
    return sum(c["label"] != "good" for c in last)


def attach_labels(folder: Path, episodes: list[dict]) -> list[dict]:
    path = Path(folder) / "labels.json"
    labels = json.loads(path.read_text()) if path.exists() else {}
    for e in episodes:
        for c in e.get("grip", []):
            c["label"] = labels.get(c["image"])
    return episodes


def make_order(positions: list[str], per_position: int, seed: int, held_out=(), per_held_out: int | None = None) -> list[str]:
    """Held-out positions get more attempts: they only measure, and the numbers there are what matter."""
    n = lambda p: per_held_out if per_held_out and p in held_out else per_position
    order = [p for p in positions for _ in range(n(p))]
    random.Random(seed).shuffle(order)
    return order


def build_commands(round_: int, base: str, sources: list, dry: bool, data: Path = LEROBOT_DATA) -> list[list[str]]:
    """sources: (rollout dataset name, episode indices to keep). Writes plug_train<round>."""
    cmds = []

    def run(cmd):
        cmds.append(cmd)
        print(" ".join(cmd))
        if not dry:
            subprocess.run(cmd, check=True)

    parts = [base]
    for name, keep in sources:
        info = json.loads((data / name / "meta" / "info.json").read_text())
        drop = [i for i in range(info["total_episodes"]) if i not in keep]
        print(f"{name}: keep {len(keep)} of {info['total_episodes']} episodes {keep}")
        if not keep:
            continue
        filtered = name
        if drop:
            filtered = f"{name}_kept"
            run(["lerobot-edit-dataset", f"--repo_id=local/{name}", f"--root={data / name}",
                 f"--new_repo_id=local/{filtered}", f"--new_root={data / filtered}",
                 "--operation.type=delete_episodes", f"--operation.episode_indices={json.dumps(drop)}"])
        parts.append(filtered)
    out = f"plug_train{round_}"
    run(["lerobot-edit-dataset", f"--new_repo_id=local/{out}", f"--new_root={data / out}", "--operation.type=merge",
         f"--operation.repo_ids={json.dumps(['local/' + p for p in parts])}",
         f"--operation.roots={json.dumps([str(data / p) for p in parts])}"])
    print(f"\nnext: modal run --detach train_act_modal.py --dataset {out} --steps 20000")
    return cmds


# ---------------------------------------------------------------- hardware

def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def act_start_pose(base: str):
    from plugsense.harness import demo_start_pose
    return demo_start_pose(base)


def to_pose(robot, target: dict, seconds: float = 2.5) -> None:
    now = robot.get_observation()
    n = max(1, int(seconds * HZ))
    for k in range(1, n + 1):
        f = k / n
        robot.send_action({key: now[key] + f * (target[key] - now[key]) for key in target})
        time.sleep(1 / HZ)
    time.sleep(0.3)


def cmd_setup(a):
    """The background picture must show the arm where it will be when the bank is found: at ACT's start pose."""
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    from plugsense import locate
    from plugsense.attempt_log import FOLLOWER_PORT

    start = act_start_pose(a.base)
    input("Plug out and clear, bank and props OFF the work area. The arm moves to ACT's start pose. Press Enter.")
    robot = SO101Follower(SO101FollowerConfig(port=FOLLOWER_PORT, id="follower", max_relative_target=10.0, disable_torque_on_disconnect=False))
    robot.connect()
    to_pose(robot, start)
    robot.disconnect()  # the motors keep holding the pose
    locate.save_background(a)


def cmd_run(a):
    import cv2
    import torch
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.common.control_utils import predict_action
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.utils import make_robot_action
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
    from lerobot.utils.constants import ACTION, OBS_STR
    from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

    from plugsense import demo, locate
    from plugsense.arm import Arm
    from plugsense.attempt_log import FOLLOWER_PORT, LEADER_PORT
    from plugsense.retry import LAST_TAUGHT

    from plugsense import grip as gripcheck

    lines = Lines()
    folder = ROOT / f"{a.tag}round{a.round}"
    folder.mkdir(parents=True, exist_ok=True)
    held_out = [p.strip() for p in a.held_out.split(",") if p.strip()]
    order_file = folder / f"order-{a.guard}-grip_{a.grip}.json"
    if not order_file.exists():
        positions = make_order([p.strip() for p in a.positions.split(",")], a.per_position, a.round + 100, held_out, a.per_held_out)
        order_file.write_text(json.dumps(with_grip_modes(positions, a.grip, a.round + 200)))
    order = json.loads(order_file.read_text())
    done = len([e for e in load_episodes(folder) if e["part"] == "policy" and e.get("guard") == a.guard
                and e.get("grip_run", "off") == a.grip])
    (folder / f"run-{a.guard}-grip_{a.grip}.json").write_text(json.dumps(vars(a), indent=1))
    name = f"plug_{a.tag}rollout{a.round}"
    (folder / "run.json").write_text(json.dumps({"round": a.round, "dataset": name}))

    fixed_box = a.box == "fixed"
    if fixed_box:
        from plugsense.record import BOX as FIXED_BOX
        if not FIXED_BOX.exists():
            raise SystemExit(f"no fixed display box: run `python -m plugsense.record` once (it asks for the box), or use --box locate")
    else:
        bg, area = locate.load_setup()
    box_file = ROOT / "display_box.json"
    limits = Limits.load()
    if fixed_box:
        from plugsense.record import load_start, release_and_return
        start = load_start()
        if start is None:
            raise SystemExit("no start pose: `python -m plugsense.record` teaches it before the first demo")
    else:
        start = act_start_pose(a.base)
    pull_skill = None
    if not fixed_box and LAST_TAUGHT.exists():  # v3: the plug was fixed in the gripper, so the taught pull-out applies
        raw = json.loads(LAST_TAUGHT.read_text())
        unpack = lambda rows: [(t, np.array(c, float), np.array(p, float)) for t, c, p in rows]
        pull_skill = demo.build_skill(unpack(raw["down"]), unpack(raw["up"]))

    from plugsense import recover
    closure = gripcheck.Closure.load()
    caliper = recover.Caliper.load()
    classifier = gripcheck.GripClassifier(gripcheck.MODEL, a.device) if (gripcheck.MODEL / "model.pt").exists() else None
    embed = classifier.embed if classifier else recover.tiny    # for the in-hand check (shadow only)
    if a.grip in ("on", "compare", "shadow") and closure is None and caliper is None and classifier is None:
        raise SystemExit("--grip needs a check: `python -m plugsense.grip closure ...` or `python -m plugsense.grip train ...` first")
    print(f"grip check: closure {'on' if closure else 'not calibrated'}, caliper {'on' if caliper else 'not calibrated'}, "
          f"classifier {'loaded' if classifier else 'not trained'}")

    cams = {"front": OpenCVCameraConfig(index_or_path=a.front, width=1280, height=720, fps=30),
            "wrist": OpenCVCameraConfig(index_or_path=a.wrist, width=1280, height=720, fps=60)}
    robot = SO101Follower(SO101FollowerConfig(port=FOLLOWER_PORT, id="follower", max_relative_target=10.0, cameras=cams))
    leader = SO101Leader(SO101LeaderConfig(port=LEADER_PORT, id="leader"))
    robot.connect()
    leader.connect()
    arm = Arm.from_robot(robot)
    motors = list(robot.bus.motors)
    keys = [f"{m}.pos" for m in motors]

    features = {**hw_to_dataset_features(robot.action_features, ACTION), **hw_to_dataset_features(robot.observation_features, OBS_STR)}
    repo, root = f"local/{name}", LEROBOT_DATA / name
    kw = dict(image_writer_threads=8, batch_encoding_size=1)
    dataset = (LeRobotDataset.resume(repo, root=root, **kw) if (root / "meta" / "info.json").exists()
               else LeRobotDataset.create(repo, int(HZ), root=root, robot_type=robot.name, features=features, use_videos=True, **kw))

    dev = torch.device(a.device)
    policy = ACTPolicy.from_pretrained(a.policy).to(dev)
    policy.eval()
    # One look takes about 0.45 s on the M2 (two 720p images). ACT was trained to plan 100 steps (3.3 s);
    # using only the first replan_steps of each plan makes it look again that often.
    policy.config.n_action_steps = a.replan_steps
    pre, post = make_pre_post_processors(policy.config, pretrained_path=a.policy,
                                         preprocessor_overrides={"device_processor": {"device": a.device}})

    def obs_now():
        return robot.get_observation()

    def bgr(obs):
        return cv2.cvtColor(obs["front"], cv2.COLOR_RGB2BGR)

    last_sent: dict = {}

    def still_here(obs) -> dict:
        """The measured arm pose as a command, so the arm holds where it is and nothing pushes.
        The gripper keeps its last command: its measured position would loosen the squeeze on the plug."""
        cmd = {k: obs[k] for k in keys}
        if "gripper.pos" in last_sent:
            cmd["gripper.pos"] = last_sent["gripper.pos"]
        return cmd

    def find_box():
        if fixed_box:
            frame = bgr(obs_now())
            return tuple(json.loads(FIXED_BOX.read_text())["box"]), None, frame
        frames = [bgr(obs_now()) for _ in range(8)]
        pose, _ = locate.steady(frames, bg, area)
        if pose is None:
            return None, None, frames[-1]
        if not box_file.exists():
            box = locate.pick_box(frames[-1], "display")
            if box is None:
                return None, pose, frames[-1]
            box_file.write_text(json.dumps({"offset": [box[0] - pose.x, box[1] - pose.y, box[2] - pose.x, box[3] - pose.y]}))
        offset = json.loads(box_file.read_text())["offset"]
        return locate.place_box(offset, pose, frames[-1].shape), pose, frames[-1]

    def save_part(part: str, position: str, rows: list, extra: dict) -> dict:
        index = dataset.meta.total_episodes
        dataset.save_episode()
        rec = {"episode_index": index, "part": part, "position": position, "held_out": position in held_out,
               "round": a.round, "policy": a.policy, "guard": a.guard, **extra}
        side = folder / f"ep{index:03d}"
        side.mkdir(exist_ok=True)
        write_rows(side / "signals.csv", rows)
        (side / "meta.json").write_text(json.dumps(rec, indent=1))
        with open(folder / "episodes.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    def tick_signals(t, source, obs):
        pos, load = arm.pos(), arm.load()
        return pos, load, {"t": t, "source": source, "cmd": "", **{f"pos_{m}": v for m, v in zip(motors, pos)},
                           **{f"load_{m}": v for m, v in zip(motors, load)}}

    def pull_out(lit_now, box):
        """Not part of the task: get the plug out for the next attempt (your taught pull-out, started from here)."""
        if fixed_box:
            release_and_return(robot, start)   # let go first, so the arm never pulls on a plug in the port
            if lit_now:
                lines.ask("  Unplug by hand and put the plug back in the pickup area, then press Enter.")
            return
        if not lit_now:
            return
        if pull_skill is None or isinstance(pull_skill, str):
            lines.ask("  Pull the plug out by hand, then press Enter.")
            return
        arm.sync_goal()
        shift = arm.pos() - pull_skill.seat
        shift[-1] = 0.0
        arm.replay(pull_skill.pull, shift)
        t0 = time.monotonic()
        while display.share(bgr(obs_now()), box) >= display.LIT_SHARE / 2 and time.monotonic() - t0 < 15:
            time.sleep(0.5)
        if display.share(bgr(obs_now()), box) >= display.LIT_SHARE / 2:
            arm.relax()
            lines.ask("  The display is still lit. Pull the plug out by hand, then press Enter.")
        arm.sync_goal()

    def check_grip(i: int, k: int, mode: str) -> dict:
        """The settled close: save the wrist picture (for my labels, in every mode), run the checks."""
        obs = obs_now()
        image = f"a{i:03d}-{a.grip}-close{k}.jpg"
        cv2.imwrite(str(folder / image), bgr(obs["wrist"]))
        g_pos = float(obs["gripper.pos"])
        p_good = classifier.p_good(obs["wrist"]) if classifier else None
        decision = gripcheck_decision(g_pos, p_good)
        c = {"image": image, "episode": i, "k": k, "grip_pos": round(g_pos, 1),
             "p_good": None if p_good is None else round(p_good, 3), "decision": decision, "grip_mode": mode,
             "went_on": not (mode == "on" and decision != "ok"), "pressed": False}
        with open(folder / "closes.jsonl", "a") as f:
            f.write(json.dumps(c) + "\n")
        print(f"  close {k}: gripper {c['grip_pos']}, p(good) {c['p_good']}: {decision}"
              + ("" if c["went_on"] else " -> re-grasp"))
        return c

    gripcheck_decision = lambda g_pos, p_good: grip_decision(g_pos, p_good, closure, a.grip_threshold, caliper)

    def clear(rung: str) -> None:
        """Before ACT picks again. Not recorded as something for ACT to copy.
        here: open the jaws where the arm is (the plug drops a few mm), then a short move part of the way
              toward the start pose, and ACT continues from there (it has no memory, so it does not know
              it is a retry; works only if the demos include picks that start mid-air).
        home: open the jaws where the arm is, then all the way to the start pose."""
        if rung == "home" or not fixed_box:
            release_and_return(robot, start)
            return
        here = still_here(obs_now())
        here["gripper.pos"] = start["gripper.pos"]
        for _ in range(int(0.6 * HZ)):
            robot.send_action(here)
            time.sleep(1 / HZ)
        to_pose(robot, recover.clear_pose(here, start, a.clear_frac), seconds=1.0)

    def setup_checks(i: int, frame) -> None:
        """At the start pose, before each attempt: has the front camera moved, are the servos hot."""
        if recover.FRONT_REF.exists():
            shift = recover.camera_shift(cv2.imread(str(recover.FRONT_REF)), frame)
            if shift > a.max_shift_px:
                lines.ask(f"  The front camera moved about {shift:.0f} px since the demos. ACT will see a different picture. "
                          "Put it back (compare with data/v4/front_ref.jpg), then press Enter.")
        try:
            temps = robot.bus.sync_read("Present_Temperature")
        except Exception:  # noqa: BLE001
            temps = {}
        hot = recover.hot_motors(temps, a.temp_limit)
        while hot:
            lines.ask(f"  Servos hot: {hot} C (limit {a.temp_limit}). Let them cool a few minutes, then press Enter.")
            hot = recover.hot_motors(robot.bus.sync_read("Present_Temperature"), a.temp_limit)

    try:
        for i in range(done, len(order)):
            position, mode = order[i]
            lines.ask(f"\nAttempt {i + 1}/{len(order)} ({a.guard} guard, grip check {mode}): plug OUT, "
                      f"{'lying in the pickup area at ' + position if fixed_box else 'bank at ' + position}"
                      f"{' (held out)' if position in held_out else ''}, display dark. The arm moves to the start pose. Press Enter.")
            arm.sync_goal()
            if fixed_box:
                release_and_return(robot, start)
            else:
                to_pose(robot, start)
            box, pose, frame = find_box()
            while box is None:
                lines.ask("  Could not find the bank or its display box. Check it is inside the work area, then press Enter.")
                box, pose, frame = find_box()
            cv2.imwrite(str(folder / f"a{i:03d}-before.jpg"), frame)
            dark = display.share(frame, box)
            if fixed_box:
                setup_checks(i, frame)

            policy.reset()
            last_sent.clear()
            # v4: the side and press rules wait until a grasp the arm goes on from (picking presses on the table)
            sup = Supervisor(Guard(limits, armed=not fixed_box), time.monotonic(), a.policy_seconds, a.max_stops, shadow=a.guard == "shadow")
            history, rows, held, back = [], [], None, None
            peak, outcome = 0.0, None
            watcher, grip_log, regrasps = gripcheck.CloseWatcher(), [], 0
            act = mode == "on"          # checks decide only in "on"; otherwise they write down what they would do
            ladder, stage, events = recover.Ladder(a.retry_here, a.retry_home), recover.Stage(), []
            slip, inhand, last_press = None, None, None
            policy.config.n_action_steps = a.replan_steps

            def go_on_from_grasp(obs):
                nonlocal slip, inhand
                sup.guard.armed = True
                stage.grasped()
                slip = recover.SlipWatch(float(obs["gripper.pos"]), caliper)
                inhand = recover.InHand(embed, obs["wrist"])
                if a.replan_near and a.replan_near != a.replan_steps:
                    policy.config.n_action_steps = a.replan_near   # look more often near the port
                    policy.reset()

            def retry(kind: str, t: float) -> bool:
                """A bad grasp or a drop. Returns False when it is the person's turn."""
                nonlocal watcher, history, held, back, slip, inhand, regrasps
                rung = ladder.next()
                events.append({"t": round(t - sup.t0, 2), "kind": kind, "stage": stage.now, "rung": rung})
                print(f"  {kind} -> {'person' if rung == 'person' else 'retry from ' + rung}")
                if rung == "person":
                    sup.state, sup.takeover_reason = "takeover", kind
                    return False
                regrasps += 1
                clear(rung)
                policy.config.n_action_steps = a.replan_steps
                policy.reset()
                last_sent.clear()
                watcher = gripcheck.CloseWatcher()
                sup.guard.reset()
                sup.guard.armed = not fixed_box
                stage.retry()
                slip = inhand = None
                history, held, back = [], None, None
                return True
            lines.drain()
            print("  ACT has the arm. Press Enter to take over at any time.")
            while True:
                t = time.monotonic()
                obs = obs_now()
                lit = display.share(bgr(obs), box) - dark >= display.LIT_SHARE
                pos, load, row = tick_signals(t, "policy", obs)
                peak = max(peak, float(np.abs(load[:4]).sum()))
                if lines.pressed():
                    sup.state, sup.takeover_reason = "takeover", "person"
                cmd = sup.update(t, pos, load, lit)
                row["cmd"] = cmd
                g_pos = float(obs["gripper.pos"])
                pressing = float(np.abs(load[:4]).sum()) > limits.press
                if pressing:
                    stage.pressed()
                    if stage.now == "insert":
                        last_press = t
                row.update({"stage": stage.now, "grip_pos": round(g_pos, 1)})
                if inhand is not None and len(rows) % 10 == 0:
                    row["inhand"] = round(inhand.distance(obs["wrist"]), 4)
                if cmd == "policy" and slip is not None and slip.update(t, g_pos):
                    stuck = recover.in_port(last_press, t)
                    kind = "slip_in_port" if stuck else "dropped"
                    if not act:
                        events.append({"t": round(t - sup.t0, 2), "kind": kind, "stage": stage.now, "rung": "shadow"})
                        print(f"  would act: {kind}")
                    elif stuck:
                        # opening would leave the plug stuck at an angle in the port
                        events.append({"t": round(t - sup.t0, 2), "kind": kind, "stage": stage.now, "rung": "person"})
                        sup.state, sup.takeover_reason = "takeover", kind
                        cmd = row["cmd"] = "takeover"
                    else:
                        row["cmd"] = "retry"
                        rows.append(row)
                        if retry(kind, t):
                            continue
                        cmd = "takeover"
                frame_obs = build_dataset_frame(dataset.features, obs, prefix=OBS_STR)
                current = still_here(obs)
                if cmd == "policy":
                    held = back = None
                    action = predict_action(frame_obs, policy, dev, pre, post, False, TASK, robot.robot_type)
                    sent = robot.send_action(make_robot_action(action, dataset.features))
                    if watcher.update(t, float(sent.get("gripper.pos", 100.0))):
                        c = check_grip(i, len(grip_log), mode)
                        grip_log.append(c)
                        if c["went_on"]:
                            go_on_from_grasp(obs)
                        else:
                            row["cmd"] = "regrasp"
                            rows.append(row)
                            retry(c["decision"], t)
                            continue
                elif cmd == "hold":
                    held = held or current
                    sent = robot.send_action(held)
                elif cmd == "backoff":
                    if back is None:
                        back = back_target(history, sup.real_stops()[-1]["back_from"], a.backoff_s) or current
                        policy.reset()  # the next look starts a fresh plan from the backed-off pose
                    sent = robot.send_action(back)
                else:
                    robot.send_action(current)  # stop pushing before anything slow (saving, handing over)
                    outcome = cmd
                    break
                if grip_log and grip_log[-1]["went_on"] and float(np.abs(load[:4]).sum()) > limits.press:
                    grip_log[-1]["pressed"] = True   # this grasp reached the port and pushed
                last_sent.update(sent)
                dataset.add_frame({**frame_obs, **build_dataset_frame(dataset.features, sent, prefix=ACTION), "task": TASK})
                history.append((t, current))
                history = history[-int(5 * HZ):]
                rows.append(row)
                time.sleep(max(0.0, 1 / HZ - (time.monotonic() - t)))

            seconds = round(time.monotonic() - sup.t0, 1)
            cv2.imwrite(str(folder / f"a{i:03d}-after.jpg"), bgr(obs_now()))
            rec = save_part("policy", position, rows, {
                "lit": outcome == "success", "seconds": seconds, "stops": sup.stops, "peak_load_sum": round(peak),
                "takeover": sup.takeover_reason if outcome == "takeover" else None, "bank_pose": pose.as_dict() if pose else None,
                "grip_mode": mode, "grip_run": a.grip, "regrasps": regrasps, "grip": grip_log,
                "events": events, "ladder": ladder.used, "end_stage": stage.now,
                "loop_hz": round(len(rows) / max(seconds, 1e-6), 1)})
            print(f"  ACT: {'LIT' if rec['lit'] else 'dark'} after {seconds} s at {rec['loop_hz']} Hz, "
                  f"guard {'would stop' if a.guard == 'shadow' else 'stops'}: {[s['reason'] for s in sup.stops]}"
                  + (f", takeover ({sup.takeover_reason})" if rec["takeover"] else ""))

            lit_now = rec["lit"]
            if lit_now:
                recover.count_insertion()
            if outcome == "takeover":
                arm.sync_goal()
                print("  Your turn. Bring the leader arm to the follower's pose (within 5 degrees), then seat the plug.")
                if demo.wait_for_match(robot, leader, tolerance=5.0):
                    rows, t_c, lit_since = [], time.monotonic(), None
                    lines.drain()
                    print("  You have control. The episode ends once the display has been lit for 1 s, or press Enter.")
                    while not lines.pressed():
                        t = time.monotonic()
                        obs = obs_now()
                        if display.share(bgr(obs), box) - dark >= display.LIT_SHARE:
                            lit_since = lit_since or t
                            if t - lit_since >= 1.0:
                                break
                        else:
                            lit_since = None
                        _, _, row = tick_signals(t, "person", obs)
                        row["cmd"] = "teleop"
                        sent = robot.send_action(leader.get_action())
                        last_sent.update(sent)
                        dataset.add_frame({**build_dataset_frame(dataset.features, obs, prefix=OBS_STR),
                                           **build_dataset_frame(dataset.features, sent, prefix=ACTION), "task": TASK})
                        rows.append(row)
                        time.sleep(max(0.0, 1 / HZ - (time.monotonic() - t)))
                    robot.send_action(still_here(obs_now()))
                    c = save_part("correction", position, rows, {"lit": lit_since is not None, "seconds": round(time.monotonic() - t_c, 1),
                                                                 "stops": [], "peak_load_sum": None, "takeover": None, "after": rec["episode_index"]})
                    lit_now = c["lit"]
                    print(f"  correction saved: {'LIT' if c['lit'] else 'dark'}. Lower the leader arm onto the desk.")
                    time.sleep(1.0)
                else:
                    robot.send_action(still_here(obs_now()))
            pull_out(lit_now, box)
    except KeyboardInterrupt:
        print("\nstopped; run the same command again to continue")
        try:
            robot.send_action(still_here(obs_now()))
            dataset.clear_episode_buffer()
        except Exception:  # noqa: BLE001
            pass
    finally:
        print(json.dumps(summarize(load_episodes(folder)), indent=1))
        try:
            dataset.finalize()
        except Exception as e:  # noqa: BLE001
            print(f"dataset finalize: {e}")
        try:
            input("HOLD THE FOLLOWER ARM with your hand, then press Enter. The motors will let go.")
        except (EOFError, KeyboardInterrupt):
            pass
        leader.disconnect()
        robot.disconnect()


def cmd_locate(a):
    from plugsense import locate
    locate.check_locate(a)


def cmd_check(a):
    """Before sitting at the arm: files, the checkpoint, and how long one look takes. Opens no camera
    and moves no motor."""
    import torch

    from plugsense import locate
    from plugsense.guard import CONFIG
    from plugsense.retry import LAST_TAUGHT

    results = []

    def item(name, ok, detail=""):
        results.append(ok)
        print(f"  [{'ok' if ok else ('--' if ok is None else 'FAIL')}] {name}{': ' + detail if detail else ''}")

    print("files")
    item("work-area picture (loop setup)", (locate.ROOT / "setup.json").exists() and (locate.ROOT / "background.jpg").exists(),
         "" if (locate.ROOT / "setup.json").exists() else "run `python -m plugsense.loop setup`")
    item("guard limits", CONFIG.exists(), str(CONFIG) if CONFIG.exists() else "defaults will be used; `python -m plugsense.guard calibrate`")
    item("taught pull-out (resets between attempts)", True if LAST_TAUGHT.exists() else None,
         "" if LAST_TAUGHT.exists() else "missing: you will pull the plug out by hand")
    item("display box", True if (ROOT / "display_box.json").exists() else None,
         "" if (ROOT / "display_box.json").exists() else "you drag it on the first attempt")
    held = {p.strip() for p in a.held_out.split(",")}
    item("held-out positions", held <= set(POSITIONS), ", ".join(sorted(held)))

    print("policy")
    try:
        from lerobot.common.control_utils import predict_action
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors
        dev = torch.device(a.device)
        policy = ACTPolicy.from_pretrained(a.policy).to(dev)
        policy.eval()
        feats = policy.config.input_features
        cams = sorted(k.split(".")[-1] for k in feats if "images" in k)
        item("checkpoint loads", True, f"{a.policy}, cameras {cams}")
        item("cameras are front and wrist", cams == ["front", "wrist"], "loop run opens exactly these two")
        start = act_start_pose(a.base)
        item(f"start pose from {a.base}", len(start) == 6, ", ".join(f"{k.split('.')[0]} {v:.0f}" for k, v in start.items()))
        policy.config.n_action_steps = a.replan_steps
        pre, post = make_pre_post_processors(policy.config, pretrained_path=a.policy,
                                             preprocessor_overrides={"device_processor": {"device": a.device}})
        frame = {k: (np.zeros((f.shape[1], f.shape[2], 3), np.uint8) if "images" in k else np.zeros(f.shape, np.float32))
                 for k, f in feats.items()}
        looks = []
        for _ in range(4):
            policy.reset()
            t = time.monotonic()
            action = predict_action(frame, policy, dev, pre, post, False, TASK, "so_follower")
            looks.append(time.monotonic() - t)
        look = float(np.median(looks[1:]))
        item("one look", look < 0.8, f"{look:.2f} s (median of 3, after warm-up); the arm holds still this long every {a.replan_steps / HZ:.1f} s")
        item("action size", tuple(action.shape)[-1] == 6, str(tuple(action.shape)))
    except Exception as e:  # noqa: BLE001
        item("policy", False, f"{type(e).__name__}: {e}")

    bad = [r for r in results if r is False]
    print("\nready for `loop run`" if not bad else f"\n{len(bad)} to fix before `loop run`")


def cmd_report(a):
    for r in a.rounds:
        print(f"\n== {Path(r).name}")
        print(json.dumps(summarize(attach_labels(Path(r), load_episodes(Path(r)))), indent=1))


def cmd_plot(a):
    from plugsense import plots
    out = Path(a.out)
    print(plots.plot_rounds([Path(r) for r in a.rounds], out / "rounds.png"))
    for ep in a.episode or []:
        print(plots.plot_attempt(Path(a.rounds[0]), ep, out / f"ep{ep:03d}.png"))


def cmd_build(a):
    """The next round's training set: base demonstrations + kept episodes of every earlier round."""
    sources = [(json.loads((Path(r) / "run.json").read_text())["dataset"], keep_for_training(load_episodes(Path(r)))) for r in a.rounds]
    build_commands(a.round, a.base, sources, a.dry_run)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("--base", default="plug_act_stiff")
    s.add_argument("--front", type=int, default=0)
    s = sub.add_parser("run")
    s.add_argument("--round", type=int, required=True)
    s.add_argument("--policy", required=True, help="pretrained_model folder of the ACT to run")
    s.add_argument("--base", default="plug_act_stiff", help="dataset the first ACT was trained on (its start pose is used)")
    s.add_argument("--guard", choices=["on", "shadow"], default="on", help="shadow: only log where the guard would stop")
    s.add_argument("--positions", default=",".join(POSITIONS))
    s.add_argument("--held-out", default=",".join(HELD_OUT))
    s.add_argument("--per-position", type=int, default=3, help="attempts at each training position")
    s.add_argument("--per-held-out", type=int, default=6, help="attempts at each held-out position")
    s.add_argument("--policy-seconds", type=float, default=40.0)
    s.add_argument("--max-stops", type=int, default=2)
    s.add_argument("--replan-steps", type=int, default=30, help="ACT looks again after this many of its planned steps (30 = 1 s)")
    s.add_argument("--backoff-s", type=float, default=0.8, help="back off to where the arm was this long before it got stuck")
    s.add_argument("--front", type=int, default=0)
    s.add_argument("--wrist", type=int, default=1)
    s.add_argument("--device", default="mps")
    s.add_argument("--grip", choices=["off", "shadow", "on", "compare"], default="off",
                   help="check the grip at each close: off (plain ACT; close pictures still saved), shadow (check, never act), "
                        "on (re-grasp on a bad grip), compare (each position once off and once on, interleaved)")
    s.add_argument("--grip-threshold", type=float, default=0.5, help="classifier p(good) below this is a bad grip")
    s.add_argument("--retry-here", type=int, default=2, help="bad grasp or drop: retries from where the arm is (short clear move)")
    s.add_argument("--retry-home", type=int, default=2, help="then retries from the start pose, then the person")
    s.add_argument("--clear-frac", type=float, default=0.3, help="the clear move goes this share of the way to the start pose")
    s.add_argument("--replan-near", type=int, default=10, help="after a grasp ACT goes on from, look again every this many steps")
    s.add_argument("--max-shift-px", type=float, default=8.0, help="front camera moved more than this since the demos: stop and ask")
    s.add_argument("--temp-limit", type=float, default=55.0, help="pause when a servo is hotter than this (C)")
    s.add_argument("--box", choices=["locate", "fixed"], default="locate",
                   help="fixed: the bank stays put and the display box saved by plugsense.record is used (v4)")
    s.add_argument("--tag", default="", help="prefix for the round folder and rollout dataset, e.g. v4 -> data/loop/v4round0, plug_v4rollout0")
    s = sub.add_parser("locate", help="the bank sits still at a mark: how steady is its measured pose")
    s.add_argument("--front", type=int, default=0)
    s.add_argument("--frames", type=int, default=60)
    s = sub.add_parser("check", help="offline: files, checkpoint and look time; no camera, no motor")
    s.add_argument("--policy", default="outputs/act_stiff/pretrained_model")
    s.add_argument("--base", default="plug_act_stiff")
    s.add_argument("--held-out", default=",".join(HELD_OUT))
    s.add_argument("--replan-steps", type=int, default=30)
    s.add_argument("--device", default="mps")
    s = sub.add_parser("report")
    s.add_argument("rounds", nargs="+")
    s = sub.add_parser("plot")
    s.add_argument("rounds", nargs="+")
    s.add_argument("--episode", type=int, action="append", help="also plot this attempt of the first round over time")
    s.add_argument("--out", default=str(ROOT / "plots"))
    s = sub.add_parser("build")
    s.add_argument("--round", type=int, required=True, help="the round this training set is for")
    s.add_argument("--base", default="plug_act_stiff")
    s.add_argument("--rounds", nargs="+", required=True, help="earlier round folders to take episodes from")
    s.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    {"setup": cmd_setup, "locate": cmd_locate, "check": cmd_check, "run": cmd_run, "report": cmd_report, "plot": cmd_plot, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()

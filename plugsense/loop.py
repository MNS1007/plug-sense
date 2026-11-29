"""Learning rounds: ACT plugs in, the guard stops it forcing the port, you step in only when it is stuck.

  python -m plugsense.fleet setup                      # once: picture of the empty work area (reused here)
  python -m plugsense.guard calibrate                  # once: safety limits from the logged pushes
  python -m plugsense.loop run --round 0 --policy outputs/act_stiff/pretrained_model --base plug_act_stiff
  python -m plugsense.loop report data/loop/round0 [data/loop/round1 ...]
  python -m plugsense.loop build --round 1 --base plug_act_stiff --rounds data/loop/round0
  modal run --detach train_act_modal.py --dataset plug_round1 --steps 20000

One attempt, every control tick at 30 Hz:
  ACT sees both cameras and the joints and moves the arm. Nothing is replayed.
  The guard (plugsense.guard) watches servo load and motion. When the arm presses too hard,
  pushes sideways, or presses without moving for too long, the supervisor holds the arm still
  (the push force goes away) and watches the display.
    lit   -> done: ACT plugged it in
    dark  -> back off along the path ACT just came down, then ACT tries again from there
  After --max-stops stops, or --policy-seconds, you take over with the leader arm and seat
  it. That part is saved as its own episode, a correction that starts where ACT got stuck.

The front camera reads the display; the box follows the bank (plugsense.locate), so the
bank can sit at any of the tape marks P0 to P4. Held-out positions are never trained on.

Every attempt is recorded into a LeRobot dataset (~/.cache/huggingface/lerobot/local/plug_round<N>),
with servo signals and guard events alongside, under data/loop/round<N>/.
`build` makes the next training set: the base demonstrations, plus every attempt ACT finished
by itself and every correction you made, from training positions only.
KEEP A HAND NEAR THE POWER SWITCH. Press Enter at any time to take over.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import subprocess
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
    hold      keep the arm where it was when the guard stopped it (no push force)
    backoff   move back to where the arm was `backoff_s` before the stop
    success   the display lit
    takeover  hand over to the person (too many stops, or out of time)
    """

    def __init__(self, guard: Guard, t0: float, limit_s: float = 40.0, max_stops: int = 2,
                 check_s: float = 1.5, backoff_s: float = 0.8):
        self.guard, self.t0, self.limit_s, self.max_stops = guard, t0, limit_s, max_stops
        self.check_s, self.backoff_s = check_s, backoff_s
        self.state, self.since = "policy", t0
        self.stops: list[dict] = []
        self.takeover_reason: str | None = None

    def update(self, t: float, pos, load, lit: bool) -> str:
        if lit:
            self.state = "success"
            return "success"
        if self.state == "policy":
            why = self.guard.update(t, pos, load)
            if why:
                self.stops.append({"t": round(t - self.t0, 2), "reason": why, "load": [round(float(v)) for v in np.abs(load)[:4]]})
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
            if len(self.stops) >= self.max_stops:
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


def back_target(history: list, t_stop: float, back_s: float):
    """The joint pose the arm had back_s seconds before it was stopped (history: (t, pose) oldest first)."""
    earlier = [p for t, p in history if t <= t_stop - back_s]
    return earlier[-1] if earlier else history[0][1]


# ---------------------------------------------------------------- choosing training data and reporting

def load_episodes(folder: Path) -> list[dict]:
    path = Path(folder) / "episodes.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def keep_for_training(episodes: list[dict]) -> list[int]:
    """Dataset episodes to learn from: ACT's own successes and the person's corrections,
    never from a held-out position, never a failed or stopped-short part."""
    return [e["episode_index"] for e in episodes
            if not e["held_out"] and e["lit"] and e["part"] in ("policy", "correction")]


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
        out[name] = {
            "attempts": len(group), "act_alone": k, "act_alone_wilson95": wilson(k, len(group)),
            "takeovers": sum(e.get("takeover") is not None for e in group),
            "guard_stops": sum(len(e["stops"]) for e in group),
            "stops_by_reason": {r: sum(s["reason"] == r for e in group for s in e["stops"]) for r in ("ceiling", "side", "press")},
            "seconds_median_when_lit": round(float(np.median(times)), 1) if times else None,
            "peak_load_sum_median": round(float(np.median([e["peak_load_sum"] for e in group]))) if group else None,
            "by_position": {p: f"{sum(e['lit'] for e in group if e['position'] == p)}/{sum(e['position'] == p for e in group)}"
                            for p in POSITIONS if any(e["position"] == p for e in group)},
        }
    corr = [e for e in episodes if e["part"] == "correction"]
    out["corrections"] = {"episodes": len(corr), "lit": sum(e["lit"] for e in corr)}
    return out


def make_order(positions: list[str], per_position: int, seed: int) -> list[str]:
    order = [p for p in positions for _ in range(per_position)]
    random.Random(seed).shuffle(order)
    return order


# ---------------------------------------------------------------- hardware

def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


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

    from plugsense import demo, fleet, locate
    from plugsense.arm import Arm
    from plugsense.attempt_log import FOLLOWER_PORT, LEADER_PORT
    from plugsense.harness import demo_start_pose
    from plugsense.retry import LAST_TAUGHT

    folder = ROOT / f"round{a.round}"
    folder.mkdir(parents=True, exist_ok=True)
    held_out = [p.strip() for p in a.held_out.split(",") if p.strip()]
    order_file = folder / "order.json"
    if not order_file.exists():
        order_file.write_text(json.dumps(make_order([p.strip() for p in a.positions.split(",")], a.per_position, a.round + 100)))
    order = json.loads(order_file.read_text())
    done = len([e for e in load_episodes(folder) if e["part"] == "policy"])
    (folder / "run.json").write_text(json.dumps(vars(a), indent=1))

    bg, area = fleet.load_setup()
    box_file = ROOT / "display_box.json"
    limits = Limits.load()
    start = demo_start_pose(a.base)
    raw = json.loads(LAST_TAUGHT.read_text())
    unpack = lambda rows: [(t, np.array(c, float), np.array(p, float)) for t, c, p in rows]
    pull_skill = demo.build_skill(unpack(raw["down"]), unpack(raw["up"]))  # only to pull the plug back out between attempts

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
    repo, root = f"local/plug_round{a.round}", LEROBOT_DATA / f"plug_round{a.round}"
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

    def to_pose(target: dict, seconds: float = 2.5):
        now = obs_now()
        n = max(1, int(seconds * HZ))
        for k in range(1, n + 1):
            f = k / n
            robot.send_action({key: now[key] + f * (target[key] - now[key]) for key in target})
            time.sleep(1 / HZ)
        time.sleep(0.3)

    def find_box():
        frames = [bgr(obs_now()) for _ in range(8)]
        pose, spread = locate.steady(frames, bg, area)
        if pose is None:
            return None, None, frames[-1]
        if not box_file.exists():
            box = fleet.pick_box(frames[-1], "display")
            if box is None:
                return None, pose, frames[-1]
            box_file.write_text(json.dumps({"offset": [box[0] - pose.x, box[1] - pose.y, box[2] - pose.x, box[3] - pose.y]}))
        offset = json.loads(box_file.read_text())["offset"]
        return fleet.place_box(offset, pose, frames[-1].shape), pose, frames[-1]

    def save_part(part: str, position: str, rows: list, extra: dict) -> dict:
        index = dataset.meta.total_episodes
        dataset.save_episode()
        rec = {"episode_index": index, "part": part, "position": position, "held_out": position in held_out,
               "round": a.round, "policy": a.policy, **extra}
        side = folder / f"ep{index:03d}"
        side.mkdir(exist_ok=True)
        write_rows(side / "signals.csv", rows)
        (side / "meta.json").write_text(json.dumps(rec, indent=1))
        with open(folder / "episodes.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    def tick_signals(t, source, cmd, obs):
        pos, load = arm.pos(), arm.load()
        return pos, load, {"t": t, "source": source, "cmd": cmd, **{f"pos_{m}": v for m, v in zip(motors, pos)},
                           **{f"load_{m}": v for m, v in zip(motors, load)}}

    def pull_out(lit_now):
        """Not part of the task: get the plug out for the next attempt (your taught pull-out, started from here)."""
        if isinstance(pull_skill, str):
            input("  Pull the plug out by hand, then press Enter.")
            return
        arm.sync_goal()
        shift = arm.pos() - pull_skill.seat
        shift[-1] = 0.0
        if lit_now:
            arm.replay(pull_skill.pull, shift)
        t0 = time.monotonic()
        while display.share(bgr(obs_now()), box) >= display.LIT_SHARE / 2 and time.monotonic() - t0 < 15:
            time.sleep(0.5)
        if display.share(bgr(obs_now()), box) >= display.LIT_SHARE / 2:
            arm.relax()
            input("  The display is still lit. Pull the plug out by hand, then press Enter.")
        arm.sync_goal()

    try:
        for i in range(done, len(order)):
            position = order[i]
            arm.sync_goal()
            to_pose(start)
            input(f"\nAttempt {i + 1}/{len(order)}: put the bank at {position}{' (held out)' if position in held_out else ''}, display dark. Press Enter.")
            box, pose, frame = find_box()
            while box is None:
                input("  Could not find the bank or its display box. Check it is inside the work area, then press Enter.")
                box, pose, frame = find_box()
            cv2.imwrite(str(folder / f"a{i:03d}-before.jpg"), frame)
            dark = display.share(frame, box)

            policy.reset()
            sup = Supervisor(Guard(limits), time.monotonic(), a.policy_seconds, a.max_stops)
            history, rows, held, back = [], [], None, None
            peak = 0.0
            enter = demo.enter_pressed()
            outcome = None
            while True:
                t = time.monotonic()
                obs = obs_now()
                lit = display.share(bgr(obs), box) - dark >= display.LIT_SHARE
                pos, load, row = tick_signals(t, "policy", sup.state, obs)
                peak = max(peak, float(np.abs(load[:4]).sum()))
                cmd = sup.update(t, pos, load, lit) if not enter.is_set() else "takeover"
                if enter.is_set() and sup.takeover_reason is None:
                    sup.takeover_reason = "person"
                row["cmd"] = cmd
                frame_obs = build_dataset_frame(dataset.features, obs, prefix=OBS_STR)
                current = {k: obs[k] for k in keys}
                if cmd == "policy":
                    held = back = None
                    action = predict_action(frame_obs, policy, dev, pre, post, False, TASK, robot.robot_type)
                    sent = robot.send_action(make_robot_action(action, dataset.features))
                elif cmd == "hold":
                    held = held or current
                    sent = robot.send_action(held)
                elif cmd == "backoff":
                    if back is None:
                        back = back_target(history, sup.t0 + sup.stops[-1]["t"], a.backoff_s)
                        policy.reset()  # the next look starts a fresh plan from the backed-off pose
                    sent = robot.send_action(back)
                else:
                    outcome = cmd
                    break
                dataset.add_frame({**frame_obs, **build_dataset_frame(dataset.features, sent, prefix=ACTION), "task": TASK})
                history.append((t, current))
                history = history[-int(5 * HZ):]
                rows.append(row)
                time.sleep(max(0.0, 1 / HZ - (time.monotonic() - t)))

            seconds = round(time.monotonic() - sup.t0, 1)
            if outcome == "success":
                time.sleep(0.5)
            rec = save_part("policy", position, rows, {
                "lit": outcome == "success", "seconds": seconds, "stops": sup.stops, "peak_load_sum": round(peak),
                "takeover": sup.takeover_reason if outcome == "takeover" else None, "bank_pose": pose.as_dict()})
            print(f"  ACT: {'LIT' if rec['lit'] else 'dark'} after {seconds} s, guard stops {[s['reason'] for s in sup.stops]}"
                  + (f", takeover ({sup.takeover_reason})" if rec["takeover"] else ""))

            lit_now = rec["lit"]
            if outcome == "takeover":
                arm.sync_goal()
                print("  Your turn. Take the leader arm and seat the plug from where ACT left it.")
                if demo.wait_for_match(robot, leader):
                    rows, t_c = [], time.monotonic()
                    stop_key = demo.enter_pressed()
                    lit_at = None
                    print("  You have control. The episode ends 1 s after the display lights, or press Enter.")
                    while not stop_key.is_set() and (lit_at is None or time.monotonic() - lit_at < 1.0):
                        t = time.monotonic()
                        obs = obs_now()
                        if lit_at is None and display.share(bgr(obs), box) - dark >= display.LIT_SHARE:
                            lit_at = t
                        _, _, row = tick_signals(t, "person", "teleop", obs)
                        sent = robot.send_action(leader.get_action())
                        dataset.add_frame({**build_dataset_frame(dataset.features, obs, prefix=OBS_STR),
                                           **build_dataset_frame(dataset.features, sent, prefix=ACTION), "task": TASK})
                        rows.append(row)
                        time.sleep(max(0.0, 1 / HZ - (time.monotonic() - t)))
                    c = save_part("correction", position, rows, {"lit": lit_at is not None, "seconds": round(time.monotonic() - t_c, 1),
                                                                 "stops": [], "peak_load_sum": None, "takeover": None, "after": rec["episode_index"]})
                    lit_now = c["lit"]
                    print(f"  correction saved: {'LIT' if c['lit'] else 'dark'}. Lower the leader arm onto the desk.")
                    time.sleep(1.0)
                else:
                    dataset.clear_episode_buffer()
            pull_out(lit_now)
    except KeyboardInterrupt:
        print("\nstopped; run the same command again to continue")
        try:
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


def cmd_report(a):
    rounds = {Path(r).name: load_episodes(Path(r)) for r in a.rounds}
    for name, eps in rounds.items():
        print(f"\n== {name}")
        print(json.dumps(summarize(eps), indent=1))


def cmd_build(a):
    """The next round's training set: base demonstrations + kept episodes of every earlier round."""
    sources = [(f"plug_round{json.loads((Path(r) / 'run.json').read_text())['round']}", keep_for_training(load_episodes(Path(r)))) for r in a.rounds]
    return build_commands(a.round, a.base, sources, a.dry_run)


def build_commands(round_: int, base: str, sources: list, dry: bool, data: Path = LEROBOT_DATA) -> list[list[str]]:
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
    out = f"plug_round{round_}"
    run(["lerobot-edit-dataset", f"--new_repo_id=local/{out}", f"--new_root={data / out}", "--operation.type=merge",
         f"--operation.repo_ids={json.dumps(['local/' + p for p in parts])}",
         f"--operation.roots={json.dumps([str(data / p) for p in parts])}"])
    print(f"\nnext: modal run --detach train_act_modal.py --dataset {out} --steps 20000")
    return cmds


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--round", type=int, required=True)
    s.add_argument("--policy", required=True, help="pretrained_model folder of the ACT to run")
    s.add_argument("--base", default="plug_act_stiff", help="dataset the first ACT was trained on (its start pose is used)")
    s.add_argument("--positions", default=",".join(POSITIONS))
    s.add_argument("--held-out", default=",".join(HELD_OUT))
    s.add_argument("--per-position", type=int, default=4)
    s.add_argument("--policy-seconds", type=float, default=40.0)
    s.add_argument("--max-stops", type=int, default=2)
    s.add_argument("--replan-steps", type=int, default=30, help="ACT looks again after this many of its planned steps (30 = 1 s)")
    s.add_argument("--backoff-s", type=float, default=0.8, help="back off to where the arm was this long before a stop")
    s.add_argument("--front", type=int, default=0)
    s.add_argument("--wrist", type=int, default=1)
    s.add_argument("--device", default="mps")
    s = sub.add_parser("report")
    s.add_argument("rounds", nargs="+")
    s = sub.add_parser("build")
    s.add_argument("--round", type=int, required=True, help="the round this training set is for")
    s.add_argument("--base", default="plug_act_stiff")
    s.add_argument("--rounds", nargs="+", required=True, help="earlier round folders to take episodes from")
    s.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()

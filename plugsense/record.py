"""Record demonstrations of the whole task with the leader arm: pick the loose plug, line it up, plug it in.

  python -m plugsense.record --name plug_pick --episodes 60
  python -m plugsense.record --name plug_pick --episodes 80      # the same name continues the dataset

Like `lerobot-record`, every kept episode goes into the LeRobot dataset local/<name> for training ACT.
Unlike it, each episode also saves what the checks need, under data/v4/record/<name>/:
  ep###/signals.csv   servo positions and loads every tick, and the gripper command (guard and grip thresholds)
  ep###/close<k>.jpg  the wrist picture each time the gripper closes and settles (grip classifier, `grip label`)
  closes.jsonl        one line per close: image, episode, gripper command and measured position
  episodes.jsonl      one line per episode: kept in the dataset or not, lit or not, seconds, closes

Every demo starts from the same start pose (arm raised over the pickup area, gripper OPEN), taught
once on the first run and saved to data/v4/start.json. The arm moves there by itself before each demo,
then you match the leader to it. ACT's runs start from this pose too.

An episode ends once the power bank's display has been lit for 1 s, or when you press Enter. Then the
gripper lets go of the plug where it is and the arm goes back to the start pose; you unplug by hand
and put the plug back in the pickup area.

Only demos that lit the display go into the dataset: ACT copies everything in it.
Bad grips for the grip classifier are separate demos that do NOT go in:
  grab the plug tilted (or close on nothing), hold still a moment, press Enter, answer N.
Their wrist pictures and signals are still saved. Aim for about 40 bad closes, including about 10 on nothing.
Record only with the plug starting at P0, P1 and P3: P2 and P4 are kept for testing.

Recovery demos (--from-here): teach ACT to pick again from wherever a drop left the arm.
  python -m plugsense.record --name plug_pick --episodes 80 --from-here
After an episode that did not light the display (a drop), the arm does NOT go back to the start
pose: the jaws open where they are and the next episode starts there. After one that lit, it goes
back to the start pose as usual. Alternate:
  1. pick and carry, then let the plug fall (open the leader's gripper), press Enter, answer N
     (the drop stays OUT of the dataset; its signals are still saved for the drop detector);
  2. from right there, pick the plug up again and plug it in: kept when the display lights.
About 20 of these next to about 50 normal demos.

The first demo of a session also saves the front camera picture at the start pose
(data/v4/front_ref.jpg); `loop run` compares against it and stops if the camera moved.

KEEP A HAND NEAR THE POWER SWITCH.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from plugsense import display, grip
from plugsense.loop import HZ, LEROBOT_DATA, TASK, Lines, write_rows

ROOT = Path(__file__).resolve().parent.parent / "data" / "v4"
BOX = ROOT / "display_box.json"
START = ROOT / "start.json"


def load_start() -> dict | None:
    return json.loads(START.read_text())["pose"] if START.exists() else None


def release_here(robot, start: dict, seconds: float = 0.6) -> None:
    """Open the gripper where the arm is (to the start pose's opening), nothing else moves."""
    here = {k: v for k, v in robot.get_observation().items() if k.endswith(".pos")}
    here["gripper.pos"] = start["gripper.pos"]
    for _ in range(int(seconds * HZ)):
        robot.send_action(here)
        time.sleep(1 / HZ)


def release_and_return(robot, start: dict, seconds: float = 0.6) -> None:
    """Open the gripper where the arm is, so the plug is let go before anything moves, then go to start."""
    from plugsense.loop import to_pose
    release_here(robot, start, seconds)
    to_pose(robot, start)


def episode_end(lit_since: float | None, t: float, lit: bool, hold_s: float = 1.0) -> tuple[float | None, bool]:
    """The display must stay lit for hold_s; a flicker starts the count again."""
    if not lit:
        return None, False
    lit_since = lit_since if lit_since is not None else t
    return lit_since, t - lit_since >= hold_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="dataset name, e.g. plug_pick")
    ap.add_argument("--episodes", type=int, default=60, help="stop once the dataset has this many kept episodes")
    ap.add_argument("--front", type=int, default=0)
    ap.add_argument("--wrist", type=int, default=1)
    ap.add_argument("--new-box", action="store_true", help="drag the display box again (after moving the bank or camera)")
    ap.add_argument("--new-start", action="store_true", help="teach the start pose again")
    ap.add_argument("--no-display", action="store_true", help="the front camera cannot see the display: end each episode with Enter")
    ap.add_argument("--from-here", action="store_true", help="recovery demos: start each episode where the last one left the arm")
    ap.add_argument("--temp-limit", type=float, default=55.0, help="pause when a servo is hotter than this (C)")
    a = ap.parse_args()

    import cv2
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
    from lerobot.utils.constants import ACTION, OBS_STR
    from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

    from plugsense import demo, locate, recover
    from plugsense.arm import Arm
    from plugsense.attempt_log import FOLLOWER_PORT, LEADER_PORT
    from plugsense.loop import to_pose

    folder = ROOT / "record" / a.name
    folder.mkdir(parents=True, exist_ok=True)
    lines = Lines()
    cams = {"front": OpenCVCameraConfig(index_or_path=a.front, width=1280, height=720, fps=30),
            "wrist": OpenCVCameraConfig(index_or_path=a.wrist, width=1280, height=720, fps=60)}
    robot = SO101Follower(SO101FollowerConfig(port=FOLLOWER_PORT, id="follower", max_relative_target=10.0, cameras=cams))
    leader = SO101Leader(SO101LeaderConfig(port=LEADER_PORT, id="leader"))
    robot.connect()
    leader.connect()
    arm = Arm.from_robot(robot)
    motors = list(robot.bus.motors)

    features = {**hw_to_dataset_features(robot.action_features, ACTION), **hw_to_dataset_features(robot.observation_features, OBS_STR)}
    repo, root = f"local/{a.name}", LEROBOT_DATA / a.name
    kw = dict(image_writer_threads=8, batch_encoding_size=1)
    dataset = (LeRobotDataset.resume(repo, root=root, **kw) if (root / "meta" / "info.json").exists()
               else LeRobotDataset.create(repo, int(HZ), root=root, robot_type=robot.name, features=features, use_videos=True, **kw))

    bgr = lambda rgb: cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    box = None
    if not a.no_display:
        if BOX.exists() and not a.new_box:
            box = tuple(json.loads(BOX.read_text())["box"])
        else:
            lines.ask("Put the bank where it will stay, display dark, plug OUT. Press Enter to drag the display box.")
            box = locate.pick_box(bgr(robot.get_observation()["front"]), "display")
            if box is None:
                raise SystemExit("no box chosen; run again, or use --no-display")
            BOX.parent.mkdir(parents=True, exist_ok=True)
            BOX.write_text(json.dumps({"box": list(box)}))

    start = load_start()
    if start is None or a.new_start:
        lines.ask("Teach the START pose with the leader: arm raised over the pickup area, gripper OPEN. Press Enter to begin.")
        if not demo.wait_for_match(robot, leader, tolerance=5.0):
            raise SystemExit("leader not matched")
        lines.drain()
        print("  Move to the start pose, then press Enter.")
        while not lines.pressed():
            robot.send_action(leader.get_action())
            time.sleep(1 / HZ)
        start = {k: float(v) for k, v in robot.get_observation().items() if k.endswith(".pos")}
        if start["gripper.pos"] < grip.CLOSED_BELOW + 10:
            raise SystemExit(f"the gripper is at {start['gripper.pos']:.0f} in that pose: open it wider and teach again (--new-start)")
        START.write_text(json.dumps({"pose": start}, indent=1))
        print(f"  saved {START}")

    log = folder / "episodes.jsonl"
    n = len(log.read_text().splitlines()) if log.exists() else 0     # side-data episode number, kept or not
    stay = False   # recovery demos: the last episode was a drop, so start the next one where it left the arm
    try:
        while dataset.meta.total_episodes < a.episodes:
            here = stay
            lines.ask(f"\nDemo {n} (dataset has {dataset.meta.total_episodes}/{a.episodes}): "
                      + ("starting where the arm is now (recovery demo). " if here else
                         "plug OUT, lying in the pickup area, display dark. The arm goes to the start pose. ")
                      + "Press Enter.")
            temps = robot.bus.sync_read("Present_Temperature")
            while recover.hot_motors(temps, a.temp_limit):
                lines.ask(f"  Servos hot: {recover.hot_motors(temps, a.temp_limit)} C. Let them cool a few minutes, then press Enter.")
                temps = robot.bus.sync_read("Present_Temperature")
            if not here:
                to_pose(robot, start)
                if not recover.FRONT_REF.exists():
                    cv2.imwrite(str(recover.FRONT_REF), bgr(robot.get_observation()["front"]))
                    print(f"  saved {recover.FRONT_REF} (the camera position ACT will be trained on)")
            if not demo.wait_for_match(robot, leader, tolerance=5.0):
                continue
            dark = display.share(bgr(robot.get_observation()["front"]), box) if box else 0.0
            side = folder / f"ep{n:03d}"
            side.mkdir(exist_ok=True)
            watcher, rows, closes, lit_since, lit = grip.CloseWatcher(), [], [], None, False
            lines.drain()
            print("  Go. " + ("The episode ends once the display has been lit for 1 s, or press Enter." if box else "Press Enter when done."))
            t0 = time.monotonic()
            while not lines.pressed():
                t = time.monotonic()
                obs = robot.get_observation()
                if box:
                    lit_since, lit = episode_end(lit_since, t, display.share(bgr(obs["front"]), box) - dark >= display.LIT_SHARE)
                    if lit:
                        break
                sent = robot.send_action(leader.get_action())
                pos, load = arm.pos(), arm.load()
                g_cmd = float(sent.get("gripper.pos", np.nan))
                rows.append({"t": t, "cmd": "teleop", "gripper_cmd": g_cmd,
                             **{f"pos_{m}": v for m, v in zip(motors, pos)}, **{f"load_{m}": v for m, v in zip(motors, load)}})
                if watcher.update(t, g_cmd):
                    name = f"ep{n:03d}/close{len(closes)}.jpg"
                    cv2.imwrite(str(folder / name), bgr(obs["wrist"]))
                    c = {"image": name, "episode": n, "k": len(closes), "t": round(t - t0, 2),
                         "gripper_cmd": round(g_cmd, 1), "grip_pos": round(float(obs["gripper.pos"]), 1)}
                    closes.append(c)
                    with open(folder / "closes.jsonl", "a") as f:
                        f.write(json.dumps(c) + "\n")
                    print(f"  close {c['k']}: gripper at {c['grip_pos']}")
                dataset.add_frame({**build_dataset_frame(dataset.features, obs, prefix=OBS_STR),
                                   **build_dataset_frame(dataset.features, sent, prefix=ACTION), "task": TASK})
                time.sleep(max(0.0, 1 / HZ - (time.monotonic() - t)))
            stay = a.from_here and not lit
            if stay:
                release_here(robot, start)   # a drop: let go where it is; the next episode picks up from here
            else:
                release_and_return(robot, start)   # let go of the plug before moving, so the port is never pulled
            if lit:
                recover.count_insertion()
            seconds = round(time.monotonic() - t0, 1)
            if box and not lit:
                keep = lines.ask("  The display did not light. Keep it in the dataset anyway? [y/N] ").strip().lower() == "y"
            else:
                keep = lit or lines.ask("  Keep this demo in the dataset? [Y/n] ").strip().lower() != "n"
            index = None
            if keep and rows:
                index = dataset.meta.total_episodes
                dataset.save_episode()
            else:
                dataset.clear_episode_buffer()
            write_rows(side / "signals.csv", rows)
            rec = {"episode": n, "dataset_index": index, "lit": lit if box else None, "seconds": seconds, "closes": len(closes),
                   "from_here": here}
            (side / "meta.json").write_text(json.dumps(rec, indent=1))
            with open(log, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  {'kept' if index is not None else 'not kept'}: {seconds} s, {len(closes)} close(s)"
                  + ("" if not box else f", display {'LIT' if lit else 'dark'}"))
            n += 1
    except KeyboardInterrupt:
        print("\nstopped; run the same command again to continue")
        try:
            dataset.clear_episode_buffer()
        except Exception:  # noqa: BLE001
            pass
    finally:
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


if __name__ == "__main__":
    main()

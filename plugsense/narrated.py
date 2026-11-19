"""Narrated teaching demos: a LeRobot dataset plus head camera, voice, contact mic and servo signals.

  python -m plugsense.narrated --list-devices
  python -m plugsense.narrated --name pilot --voice-mic "MacBook Air" --head 2
  python -m plugsense.narrated --name pilot --no-arm        # cameras and mics only, arms not touched

You teleop with the leader arm the whole time. Between episodes, type a command and press Enter:
  (Enter)     start recording an episode; press Enter again to stop it
  p0 .. p4    the position the power bank is at (saved with every episode)
  h           next episodes are held-out (or back to training)
  q           finish
After each episode, answer:
  (Enter)     save it
  b / m       save it, marked as a bind / miss you caused on purpose
  x           throw it away
Text after the letter is saved as a note, e.g. "b bound on the left, backed out and rotated".
Text alone, without a letter, saves a clean episode with that note.

Start every episode with one clap where the front and head cameras can see your hands,
then speak and teleop as you naturally would. The clap lets the sync check line the streams up.

What goes where (data/narrated/<name>/):
  lerobot/                     the LeRobot dataset: front + wrist video, state, action, same keys,
                               size and task as the v1 ACT data, so the policy sees nothing new
  episodes/<NNN>/meta.json     clock anchor, wall-clock start, position, held-out, notes, devices
  episodes/<NNN>/frames.csv    for each dataset frame: when the tick ran and when each camera captured
  episodes/<NNN>/signals.csv   raw servo registers each tick (attempt_log columns, plus Goal_Position)
  episodes/<NNN>/voice.wav     voice mic, 16 kHz        contact.wav   contact mic, 16 kHz
  episodes/<NNN>/head.mp4      head camera at its own size and rate; head_frames.csv has each frame's time
All times are time.monotonic() seconds (the Mac's mach clock, the same one LeRobot's cameras stamp with).
meta.json holds the matching time.time(), so any of them converts to wall-clock time.

KEEP A HAND NEAR THE POWER SWITCH. The follower copies the leader the whole time this runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import queue
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from plugsense.attempt_log import FOLLOWER_PORT, LEADER_PORT, RATE, Mic

ROOT = Path(__file__).resolve().parent.parent / "data" / "narrated"
TASK = "Insert the USB-C plug into the port"  # the v1 task string, so the dataset can be merged with v1's
REGISTERS = ["Goal_Position", "Present_Position", "Present_Load", "Present_Current"]  # raw counts, as demo.py replays
POSITIONS = ["P0", "P1", "P2", "P3", "P4"]
PRE_ROLL, POST_ROLL = 0.5, 0.5  # seconds of audio kept either side of an episode

logging.getLogger("lerobot.robots.utils").setLevel(logging.ERROR)  # the per-step clamp warnings during teleop


def check_clock() -> None:
    """LeRobot stamps camera frames with perf_counter, attempt_log's Mic with monotonic. They must be one clock."""
    gap = abs(time.monotonic() - time.perf_counter())
    if gap > 1e-3:
        raise SystemExit(f"time.monotonic and time.perf_counter differ by {gap:.3f} s on this machine; the streams would not line up")


def clock_anchor() -> dict:
    """time.time() and time.monotonic() read back to back, to convert any monotonic time to wall clock."""
    m0 = time.monotonic()
    u = time.time()
    m1 = time.monotonic()
    return {"unix": u, "monotonic": (m0 + m1) / 2, "read_gap_s": m1 - m0}


def wall(anchor: dict, t: float) -> float:
    return anchor["unix"] + (t - anchor["monotonic"])


def iso(unix: float) -> str:
    return datetime.fromtimestamp(unix, timezone.utc).astimezone().isoformat(timespec="milliseconds")


# ---------------------------------------------------------------- audio

def find_input(name_or_index: str) -> tuple[int, str]:
    """An input device by index or by part of its name. Names stay put when the USB adapter or iPhone (dis)connects; indices do not."""
    import sounddevice as sd

    devs = [(i, d["name"]) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]
    if name_or_index.isdigit():
        hit = [(i, n) for i, n in devs if i == int(name_or_index)]
    else:
        hit = [(i, n) for i, n in devs if name_or_index.lower() in n.lower()]
    if len(hit) != 1:
        listing = "\n".join(f"  {i}: {n}" for i, n in devs)
        raise SystemExit(f"{'no' if not hit else 'more than one'} input device matches {name_or_index!r}. Inputs:\n{listing}")
    return hit[0]


class StampedMic(Mic):
    """attempt_log.Mic, plus a start time estimated from every block instead of the first one alone."""

    def __init__(self, device: int, label: str, device_name: str):
        self.label, self.device_name, self.overflows = label, device_name, 0
        super().__init__(device)

    def _cb(self, indata, frames, t, status):
        if status.input_overflow:
            self.overflows += 1
        super()._cb(indata, frames, t, status)

    def cut_fitted(self, t_start: float, t_stop: float):
        """Audio between two times, the time of its first sample, and how steady the block times were."""
        snap = self.blocks[: len(self.blocks)]  # the callback keeps appending; work on a fixed copy
        picked = [(t, b) for t, b in snap if t_start <= t <= t_stop + 0.05]
        done = sum(1 for t, _ in snap if t <= t_stop)
        del self.blocks[:done]  # blocks are in time order, so these are the oldest
        return fit_blocks(picked, t_start)


def fit_blocks(picked: list, t_default: float):
    """Each block is stamped when its callback ran, which is never before its last sample was heard and
    sometimes well after (the callback waits for Python while the recorder is busy). So every block
    gives an upper bound on when sample 0 was heard, and the smallest one is the best estimate."""
    if not picked:
        return np.zeros(0, np.int16), t_default, {"blocks": 0}
    times = np.array([t for t, _ in picked])
    ends = np.cumsum([len(b) for _, b in picked]) / RATE   # seconds of audio up to the end of each block
    starts = times - ends                                    # each block's bound on when sample 0 was heard
    t0 = float(starts.min())
    stats = {"blocks": len(picked), "t0_first_block": float(starts[0]),
             "callback_delay_p95_ms": round(float(np.percentile(starts - t0, 95)) * 1e3, 2),
             "callback_delay_max_ms": round(float((starts - t0).max()) * 1e3, 2)}
    windows = np.floor((times - times[0]) / 2.0)
    if windows[-1] >= 4:  # 10 s or more: the slope of the lower envelope is the sound card's clock drift
        lows = [(times[windows == k].mean(), starts[windows == k].min()) for k in np.unique(windows)]
        x, y = np.array(lows).T
        stats["drift_ppm"] = round(float(np.polyfit(x - x[0], y, 1)[0]) * 1e6, 1)
    return np.concatenate([b for _, b in picked]), t0, stats


def write_wav(path: Path, audio: np.ndarray) -> None:
    import wave

    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(audio.astype(np.int16).tobytes())


# ---------------------------------------------------------------- stand-in arms for --no-arm and tests

class FakeArm:
    """Both arms, for running without hardware: the joints sway slowly and the servos report fixed values.
    Cameras are real (or fake) camera objects; nothing moves."""

    def __init__(self, cameras: dict, observation_features: dict, action_features: dict):
        self.cameras = cameras
        self.observation_features, self.action_features = observation_features, action_features
        self.joints = [k for k, v in action_features.items() if v is float]
        self.bus = self
        self.motors = {k.removesuffix(".pos"): None for k in self.joints}
        self.t0 = time.monotonic()

    def connect(self):
        for cam in self.cameras.values():
            if not cam.is_connected:
                cam.connect()

    def disconnect(self):
        for cam in self.cameras.values():
            if cam.is_connected:
                cam.disconnect()

    def get_action(self):
        t = time.monotonic() - self.t0
        return {j: float(10 * np.sin(t + i)) for i, j in enumerate(self.joints)}

    def get_observation(self):
        return {**self.get_action(), **{k: cam.async_read() for k, cam in self.cameras.items()}}

    def send_action(self, action):
        return action

    def sync_read(self, register, motors, normalize=True):
        return {m: 2048 for m in motors}


# ---------------------------------------------------------------- recorder

class Recorder:
    """One control step at a time: follow the leader, and while recording, write a dataset frame and its side data."""

    def __init__(self, robot, leader, dataset, session: Path, mics: dict, head=None, task: str = TASK, cam_info: dict | None = None):
        from lerobot.utils.constants import ACTION, OBS_STR
        from lerobot.utils.feature_utils import build_dataset_frame

        self._frame = lambda obs, act: {**build_dataset_frame(dataset.features, obs, prefix=OBS_STR),
                                        **build_dataset_frame(dataset.features, act, prefix=ACTION), "task": task}
        self.robot, self.leader, self.dataset = robot, leader, dataset
        self.session, self.mics, self.head = session, mics, head
        self.task, self.cam_info = task, cam_info or {}
        self.motors = list(robot.bus.motors)
        self.cams = list(robot.cameras)
        self.recording = False
        self.pending = session / "episodes" / "_pending"
        self.ep: dict | None = None

    def tick(self) -> None:
        t_tick = time.monotonic()
        obs = self.robot.get_observation()
        t_obs = time.monotonic()
        act = self.leader.get_action()
        self.robot.send_action(act)
        if not self.recording:
            return
        cam_t = {k: getattr(self.robot.cameras[k], "latest_timestamp", None) for k in self.cams}
        t_reg0 = time.monotonic()
        raw = {}
        for r in REGISTERS:
            try:
                raw[r] = self.robot.bus.sync_read(r, self.motors, normalize=False)
            except Exception:
                raw[r] = {}
        t_reg1 = time.monotonic()
        self.dataset.add_frame(self._frame(obs, act))
        ep = self.ep
        ep["frames"].append({"frame_index": len(ep["frames"]), "t_tick": t_tick, "t_obs": t_obs,
                             **{f"t_{k}": cam_t[k] for k in self.cams}, "t_signals": (t_reg0 + t_reg1) / 2})
        row = {"t": (t_reg0 + t_reg1) / 2}
        row.update({f"cmd_{m}": act.get(f"{m}.pos") for m in self.motors})
        row.update({f"{r}_{m}": raw[r].get(m) for r in REGISTERS for m in self.motors})
        ep["signals"].append(row)

    def start(self, position: str, held_out: bool) -> None:
        if self.pending.exists():
            shutil.rmtree(self.pending)
        self.pending.mkdir(parents=True)
        anchor = clock_anchor()
        if self.head:
            self.head.start(self.pending / "head.mp4")
        self.ep = {"anchor": anchor, "t_start": time.monotonic(), "position": position, "held_out": held_out,
                   "frames": [], "signals": []}
        self.recording = True

    def stop(self) -> dict:
        """Stop recording. The episode waits in _pending until save() or discard()."""
        self.recording = False
        ep = self.ep
        ep["t_stop"] = time.monotonic()
        ep["head_times"] = self.head.stop() if self.head else []
        ep["head_dropped"] = self.head.dropped if self.head else 0
        dur = ep["t_stop"] - ep["t_start"]
        n = len(ep["frames"])
        ticks = np.diff([f["t_tick"] for f in ep["frames"]]) if n > 1 else np.zeros(0)
        ep["summary"] = {"seconds": round(dur, 2), "frames": n, "loop_hz": round(n / dur, 1) if dur > 0 else 0.0,
                         "late_ticks": int((ticks > 1.5 / self.dataset.fps).sum()),
                         "worst_tick_ms": round(float(ticks.max()) * 1e3, 1) if len(ticks) else None}
        return ep["summary"]

    def save(self, induced: str | None = None, note: str = "") -> int:
        ep, folder = self.ep, self.pending
        index = self.dataset.meta.total_episodes
        meta = {
            "episode_index": index, "dataset_root": str(self.dataset.root), "repo_id": self.dataset.repo_id, "task": self.task,
            "position": ep["position"], "held_out": ep["held_out"], "induced_failure": induced, "note": note,
            "clock": "time.monotonic (mach_absolute_time), seconds", "anchor": ep["anchor"],
            "t_start": ep["t_start"], "t_stop": ep["t_stop"],
            "wall_start_unix": wall(ep["anchor"], ep["t_start"]), "wall_start": iso(wall(ep["anchor"], ep["t_start"])),
            "fps": self.dataset.fps, "motors": self.motors, "registers": REGISTERS, "cameras": self.cam_info,
            **ep["summary"],
        }
        for label, mic in self.mics.items():
            audio, t0, stats = mic.cut_fitted(ep["t_start"] - PRE_ROLL, ep["t_stop"] + POST_ROLL)
            write_wav(folder / f"{label}.wav", audio)
            span = ep["t_stop"] + POST_ROLL - max(t0, ep["t_start"] - PRE_ROLL)
            meta[label] = {"file": f"{label}.wav", "device": mic.device_name, "rate": RATE, "t0": t0,
                           "samples": int(len(audio)), "expected_samples": int(span * RATE),
                           "peak": int(np.abs(audio).max()) if len(audio) else 0, "overflows": mic.overflows, **stats}
            if meta[label]["peak"] >= 32000:
                print(f"  {label} audio clipped: lower its input volume")
        if self.head:
            times = ep["head_times"]
            write_csv(folder / "head_frames.csv", [{"frame_index": i, "t": t} for i, t in enumerate(times)])
            meta["head"] = {"file": "head.mp4", "index": self.head.index, "size": list(self.head.size), "frames": len(times),
                            "fps_measured": round((len(times) - 1) / (times[-1] - times[0]), 2) if len(times) > 1 else None,
                            "dropped": ep["head_dropped"], "encoder": self.head.encoder,
                            "latency": "arrival time only; Continuity Camera delay not subtracted"}
        write_csv(folder / "frames.csv", ep["frames"])
        write_csv(folder / "signals.csv", ep["signals"])
        (folder / "meta.json").write_text(json.dumps(meta, indent=2))
        self.dataset.save_episode()
        if self.dataset.meta.total_episodes != index + 1:
            raise RuntimeError(f"dataset has {self.dataset.meta.total_episodes} episodes after saving episode {index}")
        final = self.session / "episodes" / f"{index:03d}"
        if final.exists():
            raise RuntimeError(f"{final} already exists; the side data no longer matches the dataset")
        folder.rename(final)
        self.ep = None
        return index

    def discard(self) -> None:
        for mic in self.mics.values():
            mic.cut_fitted(self.ep["t_start"] - PRE_ROLL, self.ep["t_stop"] + POST_ROLL)  # frees the audio
        self.dataset.clear_episode_buffer()
        shutil.rmtree(self.pending, ignore_errors=True)
        self.ep = None


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def parse_answer(raw: str) -> tuple[str, str | None, str]:
    """After an episode: ('save' | 'discard', induced failure or None, note)."""
    raw = raw.strip()
    word, _, rest = raw.partition(" ")
    if word.lower() == "x":
        return "discard", None, ""
    if word.lower() in ("b", "m"):
        return "save", {"b": "bind", "m": "miss"}[word.lower()], rest.strip()
    return "save", None, raw


# ---------------------------------------------------------------- setup

def list_devices() -> None:
    import sounddevice as sd

    print("Audio inputs (pass part of the name to --voice-mic / --contact-mic):")
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            print(f"  {i}: {d['name']}")
    print("\nVideo devices (AVFoundation order, which is usually OpenCV's index order; confirm with the check_*.jpg snapshots):")
    out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                         capture_output=True, text=True).stderr
    video = out.split("audio devices")[0]
    for line in video.splitlines():
        if "] [" in line:
            print("  " + line.split("] ", 1)[1])


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip() or None
    except OSError:
        return None


def open_dataset(name: str, features: dict, fps: int, robot_type: str, cameras: int):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = ROOT / name / "lerobot"
    repo_id = f"local/narrated_{name}"
    kw = dict(image_writer_threads=4 * cameras, batch_encoding_size=1)
    if (root / "meta" / "info.json").exists():
        ds = LeRobotDataset.resume(repo_id, root=root, **kw)
        have = {k: v["shape"] for k, v in ds.features.items() if k in features}
        want = {k: tuple(v["shape"]) for k, v in features.items()}
        if {k: tuple(v) for k, v in have.items()} != want or ds.fps != fps:
            raise SystemExit(f"{root} was recorded with different cameras or fps; use another --name")
        print(f"resuming {root}: {ds.meta.total_episodes} episodes so far")
        return ds
    print(f"new dataset at {root}")
    return LeRobotDataset.create(repo_id, fps, root=root, robot_type=robot_type, features=features, use_videos=True, **kw)


def make_arms(a):
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    cams = {"front": OpenCVCameraConfig(index_or_path=a.front, width=1280, height=720, fps=30),
            "wrist": OpenCVCameraConfig(index_or_path=a.wrist, width=1280, height=720, fps=60)}
    robot = SO101Follower(SO101FollowerConfig(port=FOLLOWER_PORT, id="follower", max_relative_target=10.0, cameras=cams))
    info = {k: {"index": c.index_or_path, "width": c.width, "height": c.height, "fps": c.fps} for k, c in cams.items()}
    if a.no_arm:
        fake = FakeArm(robot.cameras, robot.observation_features, robot.action_features)
        return fake, fake, info, robot.name
    return robot, SO101Leader(SO101LeaderConfig(port=LEADER_PORT, id="leader")), info, robot.name


class Lines:
    """Lines typed in the terminal, read in the background so the arm keeps following meanwhile.
    get() is None when nothing was typed, "" for a bare Enter. End of input reads as "q"."""

    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in sys.stdin:
            self.q.put(line.rstrip("\n"))
        self.q.put("q")

    def drain(self) -> None:
        """Forget anything typed while the loop was busy, so a stray Enter does not start an episode."""
        while not self.q.empty():
            if self.q.get_nowait() == "q":
                self.q.put("q")
                return

    def get(self) -> str | None:
        try:
            return self.q.get_nowait()
        except queue.Empty:
            return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="session name; data goes to data/narrated/<name>/ (an existing one is added to)")
    ap.add_argument("--voice-mic", default="MacBook Air Microphone", help="part of the device name, or an index; 'none' for no voice track")
    ap.add_argument("--contact-mic", default="none", help="part of the device name, or an index; 'none' for no contact track")
    ap.add_argument("--front", type=int, default=0)
    ap.add_argument("--wrist", type=int, default=1)
    ap.add_argument("--head", type=int, default=2, help="head camera (iPhone) OpenCV index; -1 for none")
    ap.add_argument("--head-size", default="1920x1080")
    ap.add_argument("--head-encoder", default="videotoolbox", choices=["videotoolbox", "x264"])
    ap.add_argument("--position", default="P0", choices=POSITIONS)
    ap.add_argument("--max-seconds", type=float, default=180.0, help="an episode stops by itself after this long")
    ap.add_argument("--no-arm", action="store_true", help="do not connect the arms: test cameras, mics and files")
    ap.add_argument("--list-devices", action="store_true")
    a = ap.parse_args()
    if a.list_devices:
        return list_devices()
    if not a.name:
        ap.error("--name is required")
    check_clock()

    session = ROOT / a.name
    mics = {}
    for label, want in (("voice", a.voice_mic), ("contact", a.contact_mic)):
        if want.lower() != "none":
            idx, dev_name = find_input(want)
            mics[label] = StampedMic(idx, label, dev_name)
            print(f"{label} mic: {dev_name}")
    if len({m.device_name for m in mics.values()}) < len(mics):
        raise SystemExit("voice and contact mic are the same device; they need separate inputs")

    robot, leader, cam_info, robot_type = make_arms(a)
    from lerobot.utils.feature_utils import hw_to_dataset_features

    features = {**hw_to_dataset_features(robot.action_features, "action"),
                **hw_to_dataset_features(robot.observation_features, "observation")}
    dataset = open_dataset(a.name, features, 30, robot_type, len(robot.cameras))
    head = None
    rec = None
    try:
        robot.connect()
        if leader is not robot:
            leader.connect()
        if a.head >= 0:
            from plugsense.headcam import HeadCam

            hw, hh = (int(v) for v in a.head_size.split("x"))
            head = HeadCam(a.head, hw, hh, encoder=a.head_encoder)
            cam_info["head"] = {"index": a.head, "width": head.size[0], "height": head.size[1]}
            print(f"head camera: {head.size[0]}x{head.size[1]}")
        session.mkdir(parents=True, exist_ok=True)
        snap_cameras(robot, head, session)
        (session / "session.json").write_text(json.dumps(
            {"started": iso(time.time()), "args": vars(a), "cameras": cam_info, "git": git_commit(),
             "mics": {k: m.device_name for k, m in mics.items()}}, indent=2))
        rec = Recorder(robot, leader, dataset, session, mics, head, cam_info=cam_info)
        run(rec, robot, leader, a)
    except KeyboardInterrupt:
        print("\nstopped")
        if rec and (rec.recording or rec.ep):
            if rec.recording:
                rec.stop()
            rec.discard()
            print("the episode in progress was thrown away")
    finally:
        dataset.finalize()
        if head:
            head.close()
        for mic in mics.values():
            mic.close()
        if not a.no_arm:
            try:
                input("\nHOLD THE FOLLOWER ARM with your hand, then press Enter. The motors will let go. ")
            except (EOFError, KeyboardInterrupt):
                pass
        if leader is not robot:
            leader.disconnect()
        robot.disconnect()
        print(f"dataset: {dataset.root}  ({dataset.meta.total_episodes} episodes)")


def snap_cameras(robot, head, session: Path) -> None:
    """One picture from each camera, so you can check that 0 is the front, 1 the wrist and 2 the iPhone."""
    import cv2

    for name, cam in robot.cameras.items():
        frame = cam.async_read()
        cv2.imwrite(str(session / f"check_{name}.jpg"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    if head:
        head.snapshot(session / "check_head.jpg")
    print(f"camera snapshots: {session}/check_*.jpg (look at them once)")


def resync(robot, leader, no_arm: bool) -> None:
    """After a pause the follower is wherever it stopped; wait until the leader is back there so it does not jump."""
    if no_arm:
        return
    from plugsense import demo

    while not demo.wait_for_match(robot, leader):
        pass


def run(rec: Recorder, robot, leader, a) -> None:
    """The control loop at the dataset rate. Typed commands are handled between ticks."""
    lines = Lines()
    position, held_out, asking = a.position, False, False
    period = 1.0 / rec.dataset.fps
    resync(robot, leader, a.no_arm)
    lines.drain()

    def status():
        kind = "HELD-OUT" if held_out else "training"
        print(f"\nnext: episode {rec.dataset.meta.total_episodes} at {position}, {kind}."
              f"  Enter = start | p0-p4 = position | h = held-out on/off | q = quit")

    status()
    deadline = time.monotonic()
    while True:
        rec.tick()
        line = lines.get()
        if rec.recording:
            if line is not None or time.monotonic() - rec.ep["t_start"] > a.max_seconds:
                s = rec.stop()
                print(f"stopped: {s['seconds']} s, {s['frames']} frames at {s['loop_hz']} Hz"
                      + (f", {s['late_ticks']} late ticks (worst {s['worst_tick_ms']} ms)" if s["late_ticks"] else ""))
                if s["loop_hz"] < 0.95 * rec.dataset.fps:
                    print(f"  WARNING: the loop ran below {rec.dataset.fps} Hz, so the dataset's timestamps run slow")
                print("Enter = save | b / m = save, bind / miss caused on purpose | x = throw away   (text after it = a note)")
                asking = True
        elif asking and line is not None:
            what, induced, note = parse_answer(line)
            if what == "discard":
                rec.discard()
                print("thrown away")
            else:
                print("saving (encoding video; the follower holds still) ...", flush=True)
                idx = rec.save(induced, note)
                print(f"saved episode {idx}" + (f" ({induced} on purpose)" if induced else "") + (f": {note}" if note else ""))
            asking = False
            resync(robot, leader, a.no_arm)
            lines.drain()
            status()
            deadline = time.monotonic()
        elif line is not None:
            cmd = line.strip().lower()
            if cmd == "":
                rec.start(position, held_out)
                print(f"RECORDING episode {rec.dataset.meta.total_episodes} at {position}. Clap once, then go. Enter = stop.")
            elif cmd == "q":
                return
            elif cmd in ("p0", "p1", "p2", "p3", "p4"):
                position = cmd.upper()
                status()
            elif cmd == "h":
                held_out = not held_out
                status()
            else:
                print(f"not understood: {line!r}")
        deadline += period
        delay = deadline - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            deadline = time.monotonic()  # fell behind (a save, a resync): start the schedule again from now


if __name__ == "__main__":
    main()

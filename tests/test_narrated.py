"""The narrated recorder end to end with stand-in arms and cameras: dataset and side data stay in step. No hardware."""
import json
import time

import numpy as np

from plugsense import narrated
from plugsense.attempt_log import RATE


class FakeCam:
    is_connected = True

    def __init__(self, h=48, w=64):
        self.h, self.w = h, w
        self.latest_timestamp = None

    def async_read(self):
        self.latest_timestamp = time.perf_counter()
        return np.random.randint(0, 255, (self.h, self.w, 3), np.uint8)


class FakeMic:
    def __init__(self, label):
        self.label, self.device_name, self.overflows, self.blocks = label, f"fake {label}", 0, []

    def feed(self, t_from, t_to, clap_at=None, late=0.0):
        """Quiet 20 ms blocks from t_from, optionally a loud burst starting at clap_at; every 3rd block's callback runs `late` s late."""
        n, rng = RATE // 50, np.random.default_rng(1)
        for k, t in enumerate(np.arange(t_from, t_to, n / RATE)):
            b = rng.normal(0, 30, n)
            if clap_at is not None:
                ts = t + np.arange(n) / RATE
                b[(ts >= clap_at) & (ts < clap_at + 0.03)] = rng.normal(0, 12000, ((ts >= clap_at) & (ts < clap_at + 0.03)).sum())
            self.blocks.append((t + n / RATE + (late if k % 3 else 0.0), b.astype(np.int16)))

    cut_fitted = narrated.StampedMic.cut_fitted


def make(tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.feature_utils import hw_to_dataset_features

    joints = {f"{m}.pos": float for m in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]}
    arm = narrated.FakeArm({"front": FakeCam(), "wrist": FakeCam()}, {**joints, "front": (48, 64, 3), "wrist": (48, 64, 3)}, joints)
    features = {**hw_to_dataset_features(arm.action_features, "action"), **hw_to_dataset_features(arm.observation_features, "observation")}
    ds = LeRobotDataset.create("local/narrated_test", 30, root=tmp_path / "lerobot", robot_type="so_follower", features=features)
    mics = {"voice": FakeMic("voice"), "contact": FakeMic("contact")}
    return narrated.Recorder(arm, arm, ds, tmp_path, mics), mics


def record(rec, mics, n=15, position="P0", clap_after=None):
    rec.start(position, False)
    t0 = rec.ep["t_start"]
    for _ in range(n):
        rec.tick()
    s = rec.stop()
    for m in mics.values():
        m.feed(t0 - 1.0, rec.ep["t_stop"] + 1.0, None if clap_after is None else t0 + clap_after, late=0.012)
    return s


def test_save_discard_save_keeps_indices_aligned(tmp_path):
    rec, mics = make(tmp_path)
    record(rec, mics)
    assert rec.save("bind", "backed out") == 0
    record(rec, mics, n=5)
    rec.discard()
    assert not (tmp_path / "episodes" / "_pending").exists()
    record(rec, mics, n=12, position="P3")
    assert rec.save() == 1
    rec.dataset.finalize()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/narrated_test", root=tmp_path / "lerobot")
    assert ds.meta.total_episodes == 2 and ds.meta.total_frames == 27
    m0 = json.loads((tmp_path / "episodes" / "000" / "meta.json").read_text())
    m1 = json.loads((tmp_path / "episodes" / "001" / "meta.json").read_text())
    assert m0["induced_failure"] == "bind" and m0["note"] == "backed out" and m1["position"] == "P3"
    assert m0["frames"] == 15 and m1["frames"] == 12
    assert abs(m0["wall_start_unix"] - time.time()) < 60
    frames = (tmp_path / "episodes" / "001" / "frames.csv").read_text().splitlines()
    assert len(frames) == 13 and "t_front" in frames[0]
    signals = (tmp_path / "episodes" / "001" / "signals.csv").read_text().splitlines()[0]
    assert "Present_Load_gripper" in signals and "Goal_Position_shoulder_pan" in signals
    # audio: half a second either side of the episode, start time recovered from the block stamps
    v = m0["voice"]
    assert abs(v["t0"] - (m0["t_start"] - narrated.PRE_ROLL)) < 0.03
    assert abs(v["callback_delay_p95_ms"] - 12.0) < 0.5  # the late callbacks are seen, and do not shift t0


def test_fit_blocks_uses_the_least_delayed_block():
    """Callbacks run late, never early: the start time must not be pulled later by delayed blocks."""
    n, rng = RATE // 50, np.random.default_rng(0)
    delays = rng.exponential(0.010, 600)
    delays[::7] = 0.0
    picked = [(0.02 * (i + 1) + d, np.zeros(n, np.int16)) for i, d in enumerate(delays)]
    _, t0, stats = narrated.fit_blocks(picked, 0.0)
    assert abs(t0) < 1e-6 and stats["blocks"] == 600 and abs(stats["drift_ppm"]) < 50


def test_parse_answer():
    assert narrated.parse_answer("") == ("save", None, "")
    assert narrated.parse_answer("x") == ("discard", None, "")
    assert narrated.parse_answer("b bound left, rotated") == ("save", "bind", "bound left, rotated")
    assert narrated.parse_answer("m") == ("save", "miss", "")
    assert narrated.parse_answer("went fine") == ("save", None, "went fine")


def test_features_match_v1_act_data():
    """Same keys and sizes as the data ACT was trained on, so the narrated demos are usable by the same policy."""
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.utils.feature_utils import hw_to_dataset_features

    cams = {"front": OpenCVCameraConfig(index_or_path=0, width=1280, height=720, fps=30),
            "wrist": OpenCVCameraConfig(index_or_path=1, width=1280, height=720, fps=60)}
    robot = SO101Follower(SO101FollowerConfig(port="unused", id="follower", cameras=cams))
    f = {**hw_to_dataset_features(robot.action_features, "action"), **hw_to_dataset_features(robot.observation_features, "observation")}
    assert set(f) == {"action", "observation.state", "observation.images.front", "observation.images.wrist"}
    assert f["observation.images.front"]["shape"] == (720, 1280, 3) and f["observation.images.wrist"]["shape"] == (720, 1280, 3)
    assert narrated.TASK == "Insert the USB-C plug into the port"


def test_sync_check_finds_the_clap_at_the_right_time(tmp_path):
    from plugsense import sync_check

    rec, mics = make(tmp_path)
    record(rec, mics, n=45, clap_after=0.35)  # ticks are not paced here, so the audio (with its post-roll) ends about 0.6 s in
    rec.save()
    rec.dataset.finalize()
    r = sync_check.check(tmp_path / "episodes" / "000", window=1.0, with_video=True)
    assert abs(r["clap"]["voice"] - 0.35) < 0.006 and abs(r["clap"]["contact"] - 0.35) < 0.006, r["clap"]
    assert not [p for p in r["problems"] if "frames" in p or "video" in p], r["problems"]
    assert (tmp_path / "episodes" / "000" / "sync.png").exists()

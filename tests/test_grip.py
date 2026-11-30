"""The grip check on made-up gripper traces and drawn wrist pictures. No hardware."""
import json

import cv2
import numpy as np

from plugsense import grip


def test_close_events_one_per_settled_close():
    t = np.arange(0, 6, 1 / 30)
    cmd = np.where((t > 1) & (t < 2.5), 2.0, 60.0)            # one close of 1.5 s
    cmd = np.where((t > 3) & (t < 3.2), 2.0, cmd)             # a flick too short to settle
    cmd = np.where(t > 4, 3.0, cmd)                           # a second close that stays shut
    ev = grip.close_events(t, cmd)
    assert len(ev) == 2 and abs(t[ev[0]] - 1.4) < 0.05 and abs(t[ev[1]] - 4.4) < 0.05


def test_watcher_matches_offline_rule():
    t = np.arange(0, 6, 1 / 30)
    cmd = np.where(((t > 1) & (t < 2.5)) | (t > 4), 2.0, 60.0)
    w = grip.CloseWatcher()
    live = [i for i, (a, b) in enumerate(zip(t, cmd)) if w.update(a, b)]
    assert live == grip.close_events(t, cmd)


def test_closure_needs_a_real_gap():
    c, _ = grip.calibrate_closure([1.0, 1.5, 2.0], [8.0, 9.5])
    assert c.held_above == 5.0 and c.holding(6) and not c.holding(2.5)
    c, why = grip.calibrate_closure([1.0, 2.0], [3.0, 4.0])
    assert c is None and "cannot tell" in why
    assert grip.calibrate_closure([], [5.0])[0] is None


def picture(angle, seed):
    rng = np.random.default_rng(seed)
    img = np.full((360, 640, 3), 90, np.uint8) + rng.integers(0, 30, (360, 640, 3), dtype=np.uint8)
    c = (float(320 + rng.integers(-20, 20)), float(180 + rng.integers(-15, 15)))
    box = cv2.boxPoints((c, (40.0, 160.0), float(angle))).astype(int)
    cv2.fillPoly(img, [box], (230, 230, 230))
    return img


def make_session(tmp_path, n_eps=12):
    s = tmp_path / "s1"
    s.mkdir()
    labels = {}
    with open(s / "closes.jsonl", "w") as f:
        for ep in range(n_eps):
            for k in range(2):
                good = (ep + k) % 2 == 0
                name = f"ep{ep:03d}/close{k}.jpg"
                (s / f"ep{ep:03d}").mkdir(exist_ok=True)
                cv2.imwrite(str(s / name), picture(0 if good else 35, ep * 10 + k))
                f.write(json.dumps({"image": name, "episode": ep, "k": k, "grip_pos": 9.0}) + "\n")
                labels[name] = "good" if good else "tilted"
    (s / "labels.json").write_text(json.dumps(labels))
    return s


def test_split_keeps_episodes_together(tmp_path):
    items = grip.closes([make_session(tmp_path)])
    tr, val = grip.split_by_episode(items)
    assert val and not ({c["episode"] for c in tr} & {c["episode"] for c in val})
    assert len(tr) + len(val) == len(items) == 24


def test_classifier_learns_straight_from_tilted(tmp_path):
    items = grip.closes([make_session(tmp_path, n_eps=16)])
    rep = grip.train(items, out=tmp_path / "model", epochs=6, device="cpu")
    assert (tmp_path / "model" / "model.pt").exists() and rep["val"]["frames"] == rep["val_frames"]
    clf = grip.GripClassifier(tmp_path / "model", "cpu")
    assert clf.p_good(cv2.cvtColor(picture(0, 999), cv2.COLOR_BGR2RGB)) > clf.p_good(cv2.cvtColor(picture(35, 999), cv2.COLOR_BGR2RGB))
    assert rep["val"]["accuracy"] >= 0.75


def test_a_gripper_that_starts_closed_is_not_a_grasp():
    w = grip.CloseWatcher()
    t = np.arange(0, 3, 1 / 30)
    cmd = np.where(t < 1.0, 2.0, np.where(t < 1.5, 60.0, 2.0))     # closed at the start, opens, closes
    fired = [round(float(x), 2) for x, c in zip(t, cmd) if w.update(x, c)]
    assert len(fired) == 1 and fired[0] >= 1.9


def test_crop_is_applied_before_resize():
    img = np.zeros((720, 1280, 3), np.uint8)
    img[100:200, 100:200] = 255
    assert grip.prep(img, (100, 100, 200, 200)).mean() > grip.prep(img).mean() + 1

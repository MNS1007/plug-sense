"""Retry logic on made-up numbers and drawn pictures. No hardware."""
import numpy as np

from plugsense import recover


def test_caliper_three_groups():
    c, why = recover.calibrate_caliper([1.0, 2.0], [6.0, 7.0], [12.0, 14.0])
    assert c.empty_below == 4.0 and c.body_above == 9.5 and "all apart" in why
    assert [c.read(v) for v in (1.5, 6.5, 13.0)] == ["missed", "cable", "body"]


def test_caliper_drops_cable_class_when_close():
    c, why = recover.calibrate_caliper([1.0], [8.0, 9.0], [10.0, 12.0])
    assert c.body_above is None and c.read(8.5) == "body" and "too close" in why
    assert recover.calibrate_caliper([1.0, 5.0], [], [6.0])[0] is None      # miss vs hold under 2 apart
    assert recover.calibrate_caliper([], [6.0], [12.0])[0] is None


def test_caliper_roundtrip(tmp_path):
    c, _ = recover.calibrate_caliper([1.0], [6.0], [12.0])
    c.save(tmp_path / "c.json")
    assert recover.Caliper.load(tmp_path / "c.json") == c
    assert recover.Caliper.load(tmp_path / "none.json") is None


def test_slip_fires_once_after_settling():
    w = recover.SlipWatch(grasp_pos=12.0, drop=3.0, settle_s=0.2)
    t = np.arange(0, 2, 1 / 30)
    pos = np.where(t < 1.0, 12.0, 4.0)
    fired = [ti for ti, p in zip(t, pos) if w.update(ti, p)]
    assert len(fired) == 1 and 1.19 < fired[0] < 1.27


def test_slip_ignores_a_short_dip_and_uses_caliper_level():
    w = recover.SlipWatch(grasp_pos=12.0, drop=3.0, settle_s=0.2)
    assert not any(w.update(t, 8.0 if 0.5 < t < 0.6 else 12.0) for t in np.arange(0, 1, 1 / 30))
    cal = recover.Caliper(empty_below=10.0, body_above=None)
    assert recover.SlipWatch(12.0, cal, drop=3.0).level == 10.0     # the higher of the two levels


def test_in_port_window():
    assert recover.in_port(5.0, 5.8) and not recover.in_port(5.0, 6.5) and not recover.in_port(None, 1.0)


def test_ladder_order():
    lad = recover.Ladder(here=2, home=1)
    assert [lad.next() for _ in range(5)] == ["here", "here", "home", "person", "person"]


def test_clear_pose_moves_toward_start_and_opens():
    cur = {"shoulder_lift.pos": 40.0, "elbow_flex.pos": 10.0, "gripper.pos": 2.0}
    start = {"shoulder_lift.pos": 0.0, "elbow_flex.pos": 50.0, "gripper.pos": 40.0}
    p = recover.clear_pose(cur, start, 0.25)
    assert p == {"shoulder_lift.pos": 30.0, "elbow_flex.pos": 20.0, "gripper.pos": 40.0}


def test_stage_sequence():
    s = recover.Stage()
    s.pressed()
    assert s.now == "pick"           # pressing on the table while picking is not inserting
    s.grasped(); s.pressed()
    assert s.now == "insert"
    s.retry()
    assert s.now == "pick"


def test_inhand_same_picture_is_close_and_moved_plug_is_far():
    import cv2
    def pic(angle):
        img = np.full((240, 320, 3), 80, np.uint8)
        box = cv2.boxPoints(((160.0, 120.0), (30.0, 140.0), float(angle))).astype(int)
        cv2.fillPoly(img, [box], (240, 240, 240))
        return img
    w = recover.InHand(recover.tiny, pic(0))
    assert w.distance(pic(0)) < 0.01 and w.distance(pic(40)) > 0.2
    assert recover.inhand_threshold([0.01] * 9) is None
    assert recover.inhand_threshold(list(np.linspace(0, 0.1, 21))) == 0.095


def test_camera_shift_measures_a_move():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
    img = np.ascontiguousarray(np.repeat(np.repeat(img[::8, ::8], 8, 0), 8, 1)[:360, :640])
    moved = np.roll(img, 16, axis=1)
    assert recover.camera_shift(img, img) < 1.0
    assert 12 < recover.camera_shift(img, moved) < 20


def test_hot_and_counter(tmp_path):
    assert recover.hot_motors({"a": 40, "b": 61, "c": None}) == {"b": 61}
    f = tmp_path / "n.json"
    assert recover.count_insertion(f) == 1 and recover.count_insertion(f) == 2

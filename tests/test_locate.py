"""Checks finding the bank by its outline on drawn pictures. No camera."""
import cv2
import numpy as np

from plugsense import locate


def scene(cx, cy, angle, seed=0, size=(720, 1280)):
    rng = np.random.default_rng(seed)
    bg = np.full((*size, 3), 90, np.uint8) + rng.integers(0, 6, (*size, 3), dtype=np.uint8)
    frame = bg.copy() + rng.integers(0, 6, (*size, 3), dtype=np.uint8)
    box = cv2.boxPoints(((cx, cy), (160, 70), angle)).astype(np.int32)
    cv2.fillPoly(frame, [box], (30, 30, 35))
    return frame, bg


def test_finds_centre_and_angle():
    for cx, cy, ang in [(640, 400, 0.0), (500, 300, 12.0), (700, 450, -20.0)]:
        frame, bg = scene(cx, cy, ang)
        p = locate.find(frame, bg)
        assert abs(p.x - cx) < 1.5 and abs(p.y - cy) < 1.5
        assert abs(locate.wrap(p.angle - ang)) < 1.0
        assert p.length > p.width


def test_area_limits_the_search_and_empty_gives_none():
    frame, bg = scene(640, 400, 0.0)
    assert locate.find(frame, bg, area=(0, 0, 300, 300)) is None
    assert locate.find(bg, bg) is None


def test_wrap_folds_half_turns():
    assert locate.wrap(179.0) == -1.0 and locate.wrap(-91.0) == 89.0 and locate.wrap(10.0) == 10.0


def test_steady_reports_spread():
    frames = []
    for i, dx in enumerate([0, 1, -1, 0]):
        f, bg = scene(640 + dx, 400, 5.0, seed=i)
        frames.append(f)
    pose, spread = locate.steady(frames, bg)
    assert spread["found"] == 4 and abs(pose.x - 640) < 1.5 and spread["x_std_px"] < 1.5


def test_display_box_follows_the_bank_and_stays_in_the_picture():
    from plugsense.locate import Pose, place_box
    pose = lambda x, y: Pose(x, y, 0.0, 160.0, 70.0, 11000.0)
    assert place_box((-10, -5, 10, 5), pose(100, 50), (720, 1280)) == (90, 45, 110, 55)
    assert place_box((-10, -5, 10, 5), pose(2, 2), (720, 1280))[:2] == (0, 0)

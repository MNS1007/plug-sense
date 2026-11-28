"""Checks the vehicle memory, the visit logic and the report on simulated parts. No hardware."""
import numpy as np

from plugsense import fleet, retry
from plugsense.arm import ARM, PAN
from plugsense.locate import Pose
from test_arm import SEAT
from test_retry import setup

TRUE_J = np.array([[2.0, 0, 0, 0, 0], [0, 1.5, -1.0, 0, 0], [0, 0, 0, 0.8, 0]])  # counts per pixel, pixel, degree


def pose(x=640.0, y=400.0, a=0.0):
    return Pose(x, y, a, 160.0, 70.0, 11000.0)


def true_shift(base, p, ref):
    f = np.array([p.x - ref.x, p.y - ref.y, p.angle - ref.angle])
    return base + f @ TRUE_J


def test_memory_learns_the_parking_map(tmp_path):
    m = fleet.Memory(tmp_path / "memory.json")
    bases = {"flat": np.array([0, 0, 0, 0, 0.0]), "tilt": np.array([5, -20, 15, 30, 0.0])}
    refs = {"flat": pose(), "tilt": pose(600, 420, 15.0)}
    for name, ref in refs.items():
        m.add_vehicle(name, ref, (-20, -10, 20, 10))
    spots = [(0, 0, 0), (20, 0, 0), (-20, 5, 0), (0, 20, 0), (0, 0, 5), (10, -15, -5)]
    for name, ref in refs.items():
        for dx, dy, da in spots:
            p = pose(ref.x + dx, ref.y + dy, ref.angle + da)
            m.add_seat(name, p, true_shift(bases[name], p, ref), "auto", 1, True)
    m.save()
    m = fleet.Memory(tmp_path / "memory.json")
    p = pose(refs["tilt"].x + 15, refs["tilt"].y - 10, refs["tilt"].angle + 3)
    want = true_shift(bases["tilt"], p, refs["tilt"])
    got, clipped = m.predict("tilt", p)
    assert not clipped and np.abs(got - want).max() < 3.0


def test_one_seat_uses_the_map_learned_from_others(tmp_path):
    m = fleet.Memory(tmp_path / "memory.json")
    ref = pose()
    m.add_vehicle("flat", ref, (0, 0, 1, 1))
    for dx in (-20, 0, 20, 10):
        p = pose(640 + dx)
        m.add_seat("flat", p, true_shift(np.zeros(5), p, ref), "auto", 1, True)
    m.add_vehicle("new", pose(500), (0, 0, 1, 1))
    m.add_seat("new", pose(500), [7, 0, 0, 0, 0], "taught", 2, True)
    got, _ = m.predict("new", pose(520))
    assert abs(got[PAN] - (7 + 2.0 * 20)) < 4.0


def test_unlit_seats_are_ignored_and_twist_never_moves(tmp_path):
    m = fleet.Memory(tmp_path / "m.json")
    m.add_vehicle("v", pose(), (0, 0, 1, 1))
    m.add_seat("v", pose(), [50, 0, 0, 0, 0], "help", 1, False)
    assert m.predict("v", pose())[0] is None
    m.add_seat("v", pose(), [3, 0, 0, 0, 9], "auto", 2, True)
    got, _ = m.predict("v", pose())
    assert got[PAN] == 3 and got[-1] == 0


def test_large_predictions_are_clipped(tmp_path):
    m = fleet.Memory(tmp_path / "m.json")
    m.add_vehicle("v", pose(), (0, 0, 1, 1))
    m.add_seat("v", pose(), [500, 0, 0, 0, 0], "auto", 1, True)
    got, clipped = m.predict("v", pose())
    assert clipped and got[PAN] == fleet.MAX_SHIFT


def test_spiral_and_box():
    s = fleet.spiral([4, 8])
    assert len(s) == 9 and not s[0].any() and s[1][PAN] == 4 and s[2][PAN] == -4
    assert fleet.place_box((-10, -5, 10, 5), pose(100, 50), (720, 1280)) == (90, 45, 110, 55)
    assert fleet.place_box((-10, -5, 10, 5), pose(2, 2), (720, 1280))[:2] == (0, 0)


def test_sequence_teaches_each_vehicle_at_p0_and_holds_one_back():
    seq = fleet.make_sequence(["a", "b", "c"], 30, "d", 21, seed=3)
    assert [v["visit"] for v in seq] == list(range(1, 31))
    assert [(v["vehicle"], v["position"]) for v in seq[:3]] == [("a", "P0"), ("b", "P0"), ("c", "P0")]
    assert all(v["vehicle"] != "d" for v in seq[:20]) and seq[20]["vehicle"] == "d"
    assert seq == fleet.make_sequence(["a", "b", "c"], 30, "d", 21, seed=3)


def fake_trial(lit_on, offset=(0, 0, 0, 0, 0)):
    return lambda shift: {"lit_on": lit_on, "seconds": 9.0,
                          "pushes": [{"attempt": 1, "offset": list(np.asarray(shift) + np.asarray(offset, float)), "lit": bool(lit_on), "outcome": "seated"}]}


def test_visit_flow(tmp_path):
    m = fleet.Memory(tmp_path / "m.json")
    never = lambda: (_ for _ in ()).throw(AssertionError("not expected"))
    m.add_vehicle("flat", pose(), (0, 0, 1, 1))
    # first visit: taught, one intervention
    r = fleet.run_visit(m, {"visit": 1, "vehicle": "flat", "position": "P0"}, pose(), "memory", never, never, lambda: {"lit": True})
    assert r["source"] == "taught" and r["interventions"] == 1 and r["latched"]
    # known vehicle, latches by itself: the seat that worked is remembered
    r = fleet.run_visit(m, {"visit": 2, "vehicle": "flat", "position": "P1"}, pose(660), "memory", fake_trial(2, (4, 0, 0, 0, 0)), never, never)
    assert r["source"] == "auto" and r["interventions"] == 0 and m.vehicle("flat")["seats"][-1]["shift"][PAN] == 4
    # stays dark: ask for help, which is remembered
    r = fleet.run_visit(m, {"visit": 3, "vehicle": "flat", "position": "P3"}, pose(640, 430), "memory", fake_trial(0), lambda: {"shift": [0, 9, 0, 0, 0], "lit": True}, never)
    assert r["source"] == "help" and r["interventions"] == 1 and len(m.vehicle("flat")["seats"]) == 3
    # fixed method: no offset, no help, nothing remembered
    r = fleet.run_visit(m, {"visit": 4, "vehicle": "flat", "position": "P3"}, pose(640, 430), "fixed", fake_trial(0), never, never)
    assert r["source"] == "none" and not r["latched"] and r["shift"] == [0.0] * len(ARM) and len(m.vehicle("flat")["seats"]) == 3


def test_memory_shift_reaches_the_arm(monkeypatch, tmp_path):
    """End to end on the simulated arm: the display lights only when the push is 6 counts to the side,
    which the memory knows from an earlier seat, so the first push lights it."""
    skill, arm = setup(monkeypatch)
    m = fleet.Memory(tmp_path / "m.json")
    m.add_vehicle("flat", pose(), (0, 0, 1, 1))
    m.add_seat("flat", pose(), [6, 0, 0, 0, 0], "help", 1, True)
    read = lambda: 0.3 if abs(arm.commanded()[0] - SEAT[0] - 6) < 0.5 and not skill.away(arm.pos()) else 0.0
    from test_arm import HOVER
    top = HOVER + np.array([0, -120, 100, 0, 0], float)
    trial = lambda shift: retry.run_trial(arm, skill, top, read, lambda off, lit: arm.goto(top), fleet.spiral([4]), 5, shift)
    r = fleet.run_visit(m, {"visit": 2, "vehicle": "flat", "position": "P1"}, pose(), "memory", trial, None, None)
    assert r["source"] == "auto" and r["lit_on"] == 1


def test_summary_and_wilson():
    assert fleet.wilson(0, 0) == (0.0, 1.0)
    lo, hi = fleet.wilson(15, 20)
    assert 0.5 < lo < 0.75 < hi < 0.92
    visits = [
        {"visit": 1, "position": "P0", "source": "taught", "interventions": 1, "latched": True, "seconds": 60},
        {"visit": 2, "position": "P1", "source": "help", "interventions": 1, "latched": True, "seconds": 90,
         "pushes": [{"lit": False, "outcome": "seated"}, {"lit": False, "outcome": "jammed"}]},
        {"visit": 3, "position": "P1", "source": "auto", "interventions": 0, "latched": True, "seconds": 12,
         "pushes": [{"lit": True, "outcome": "seated"}]},
    ]
    s = fleet.summarize(visits)
    assert (s["taught"], s["later_visits"], s["auto_latched"], s["interventions_after_teaching"]) == (1, 2, 1, 1)
    assert s["verdict_seated_but_dark"] == 1 and s["verdict_vs_display"]["seated/lit"] == 1
    assert s["by_position"]["P1"]["visits"] == 2

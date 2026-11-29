"""Checks the supervisor, data selection and report on made-up ticks. No hardware."""
import numpy as np

from plugsense import loop
from plugsense.guard import Guard, Limits

LIM = Limits(ceiling=[200, 600, 400, 350], side=150, press=300, stall=6, window_s=0.4, press_s=1.0)
POS = np.array([2000, 2000, 2000, 2000, 2000.0])


def drive(stuck_until=99.0, lit_at=None, seconds=20.0, hz=30, **kw):
    """The arm comes down freely, then presses without moving until stuck_until; the display lights at lit_at."""
    sup = loop.Supervisor(Guard(LIM), 0.0, **kw)
    cmds = []
    for k in range(int(seconds * hz)):
        t = k / hz
        stuck = 1.0 < t < stuck_until and sup.state == "policy"
        pos = POS + (0 if stuck else np.array([0, k, -k, 0, 0]))
        load = [50, 260, 200, 40, 0] if stuck else [30, 80, 60, 20, 0]
        c = sup.update(t, pos, load, lit_at is not None and t >= lit_at)
        if not cmds or cmds[-1][0] != c:
            cmds.append((c, round(t, 2)))
        if c in ("success", "takeover"):
            break
    return sup, [c for c, _ in cmds]


def test_free_push_that_lights_is_a_success_with_no_stops():
    sup, cmds = drive(stuck_until=0.0, lit_at=3.0)
    assert cmds == ["policy", "success"] and sup.stops == []


def test_stuck_push_is_held_then_backed_off_then_retried():
    sup, cmds = drive(stuck_until=99.0, max_stops=3, limit_s=60)
    assert cmds[:4] == ["policy", "hold", "backoff", "policy"]
    assert [s["reason"] for s in sup.stops] == ["press"] * 3 and cmds[-1] == "takeover" and sup.takeover_reason == "stops"


def test_latch_seen_while_holding_ends_in_success():
    # the plug stops moving because it is in; the display lights while the arm is held
    sup, cmds = drive(stuck_until=99.0, lit_at=2.6)
    assert cmds == ["policy", "hold", "success"] and len(sup.stops) == 1


def test_out_of_time_hands_over():
    sup, cmds = drive(stuck_until=0.0, limit_s=5.0)
    assert cmds == ["policy", "takeover"] and sup.takeover_reason == "time"


def test_back_target():
    hist = [(t / 10, {"j": t}) for t in range(30)]
    assert loop.back_target(hist, 2.5, 0.8) == {"j": 17}
    assert loop.back_target(hist, 0.2, 0.8) == {"j": 0}


EPS = [
    {"episode_index": 0, "part": "policy", "position": "P0", "held_out": False, "lit": True, "seconds": 20, "stops": [], "peak_load_sum": 500, "takeover": None},
    {"episode_index": 1, "part": "policy", "position": "P1", "held_out": False, "lit": False, "seconds": 41, "stops": [{"reason": "press"}, {"reason": "side"}], "peak_load_sum": 640, "takeover": "stops"},
    {"episode_index": 2, "part": "correction", "position": "P1", "held_out": False, "lit": True, "seconds": 15, "stops": [], "peak_load_sum": None, "takeover": None},
    {"episode_index": 3, "part": "policy", "position": "P2", "held_out": True, "lit": True, "seconds": 30, "stops": [{"reason": "press"}], "peak_load_sum": 560, "takeover": None},
    {"episode_index": 4, "part": "policy", "position": "P4", "held_out": True, "lit": False, "seconds": 41, "stops": [], "peak_load_sum": 300, "takeover": "time"},
    {"episode_index": 5, "part": "correction", "position": "P4", "held_out": True, "lit": True, "seconds": 12, "stops": [], "peak_load_sum": None, "takeover": None},
]


def test_training_data_never_comes_from_held_out_or_failures():
    assert loop.keep_for_training(EPS) == [0, 2]


def test_summary():
    s = loop.summarize(EPS)
    assert s["trained"]["attempts"] == 2 and s["trained"]["act_alone"] == 1 and s["trained"]["takeovers"] == 1
    assert s["trained"]["stops_by_reason"] == {"ceiling": 0, "side": 1, "press": 1}
    assert s["held_out"]["by_position"] == {"P2": "1/1", "P4": "0/1"} and s["corrections"] == {"episodes": 2, "lit": 2}


def test_order_is_balanced_and_repeatable():
    o = loop.make_order(["P0", "P1"], 3, seed=1)
    assert sorted(o) == ["P0"] * 3 + ["P1"] * 3 and o == loop.make_order(["P0", "P1"], 3, seed=1)


def test_build_keeps_only_chosen_episodes(tmp_path):
    import json
    (tmp_path / "plug_round0" / "meta").mkdir(parents=True)
    (tmp_path / "plug_round0" / "meta" / "info.json").write_text(json.dumps({"total_episodes": 4}))
    cmds = loop.build_commands(1, "plug_act_stiff", [("plug_round0", [0, 2])], dry=True, data=tmp_path)
    assert "--operation.episode_indices=[1, 3]" in cmds[0] and "--new_repo_id=local/plug_round0_kept" in cmds[0]
    assert cmds[1][1] == "--new_repo_id=local/plug_round1" and '"local/plug_act_stiff", "local/plug_round0_kept"' in cmds[1][4]

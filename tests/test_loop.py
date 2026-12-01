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
    assert cmds == ["policy", "hold", "success"] and sup.stops == []  # held still for 1 s to confirm the display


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
    assert cmds[1][1] == "--new_repo_id=local/plug_train1"
    assert "--operation.episode_indices=[1, 3]" in cmds[0] and "--new_repo_id=local/plug_round0_kept" in cmds[0]
    assert '"local/plug_act_stiff", "local/plug_round0_kept"' in cmds[1][4]


def test_a_one_frame_flash_is_not_a_success():
    sup = loop.Supervisor(Guard(LIM), 0.0)
    cmds = [sup.update(k / 30, POS + np.array([0, k, -k, 0, 0]), [30, 80, 60, 20, 0], k == 60) for k in range(120)]
    assert "success" not in cmds and cmds[60] == "hold" and cmds[61] == "policy"


def test_shadow_guard_only_writes_down():
    sup, cmds = drive(stuck_until=99.0, seconds=8.0, limit_s=6.0, shadow=True)
    assert "hold" not in cmds and sup.stops and all(s["shadow"] for s in sup.stops) and sup.takeover_reason == "time"


def test_back_off_goes_to_before_the_stall():
    sup, _ = drive(stuck_until=99.0, seconds=2.5)
    stop = sup.real_stops()[0]
    assert stop["reason"] == "press" and stop["back_from"] < stop["t"] - 1.0  # the stall began well before the stop
    hist = [(k / 30, {"lift": min(k, 30)}) for k in range(75)]          # moving until 1 s, then still
    assert loop.back_target(hist, stop["back_from"], 0.8)["lift"] < 30


def test_stopped_successes_are_not_trained_on():
    eps = [dict(EPS[0], episode_index=7, stops=[{"reason": "press"}]), dict(EPS[0], episode_index=8, stops=[{"reason": "press", "shadow": True}])]
    assert loop.keep_for_training(eps) == [8]


def test_held_out_positions_get_more_attempts():
    o = loop.make_order(["P0", "P2"], 3, 1, held_out=["P2"], per_held_out=6)
    assert o.count("P0") == 3 and o.count("P2") == 6


def test_grip_decision_skips_checks_that_are_not_ready():
    from plugsense.grip import Closure
    from plugsense.loop import grip_decision
    c = Closure(held_above=5.0)
    assert grip_decision(2.0, 0.9, c) == "missed"
    assert grip_decision(8.0, 0.2, c) == "tilted"
    assert grip_decision(8.0, 0.9, c) == "ok"
    assert grip_decision(2.0, None, None) == "ok"          # nothing calibrated: never guess


def test_compare_runs_each_position_once_per_mode():
    from plugsense.loop import with_grip_modes
    pairs = with_grip_modes(["P0", "P1", "P0"], "compare", seed=1)
    assert sorted(map(tuple, pairs)) == sorted([("P0", "off"), ("P0", "on"), ("P1", "off"), ("P1", "on"), ("P0", "off"), ("P0", "on")])
    assert with_grip_modes(["P0"], "on", 1) == [["P0", "on"]]


def test_regrasp_attempts_are_not_trained_on_and_bad_grip_pushes_need_labels():
    from plugsense.loop import bad_grip_pushes, keep_for_training
    eps = [{"episode_index": 0, "part": "policy", "held_out": False, "lit": True, "stops": [], "regrasps": 1},
           {"episode_index": 1, "part": "policy", "held_out": False, "lit": True, "stops": [], "regrasps": 0}]
    assert keep_for_training(eps) == [1]
    a = [{"grip": [{"went_on": True, "pressed": True, "label": "tilted"}, {"went_on": False, "label": "tilted"}]},
         {"grip": [{"went_on": True, "pressed": True, "label": "good"}]},
         # ACT dropped a tilted grasp before pressing and re-picked well: not a push with a bad grip
         {"grip": [{"went_on": True, "pressed": False, "label": "tilted"}, {"went_on": True, "pressed": True, "label": "good"}]}]
    assert bad_grip_pushes(a) == 1
    a[1]["grip"][0]["label"] = None
    assert bad_grip_pushes(a) is None


def test_back_target_with_no_history():
    from plugsense.loop import back_target
    assert back_target([], 1.0, 0.8) is None


def test_summary_counts_retries_and_failure_stage():
    from plugsense.loop import summarize
    base = {"part": "policy", "held_out": False, "stops": [], "peak_load_sum": 500, "position": "P0", "takeover": None}
    eps = [{**base, "lit": True, "seconds": 20.0, "grip_mode": "on", "regrasps": 1, "end_stage": "insert",
            "events": [{"kind": "dropped", "rung": "here", "stage": "carry", "t": 5.0}]},
           {**base, "lit": False, "seconds": 60.0, "grip_mode": "on", "regrasps": 0, "end_stage": "carry", "events": []},
           {**base, "lit": False, "seconds": 60.0, "grip_mode": "off", "regrasps": 0, "end_stage": "insert",
            "events": [{"kind": "dropped", "rung": "shadow", "stage": "carry", "t": 9.0}]}]
    s = summarize(eps)
    on = s["by_grip_mode"]["on"]
    assert on["retries_by_rung"]["here"] == 1 and on["lit_after_a_retry"] == 1 and on["seconds_to_lit_median"] == 20.0
    assert s["by_grip_mode"]["off"]["retries_by_rung"]["shadow"] == 1
    assert s["failed_at_stage"] == {"pick": 0, "carry": 1, "insert": 1}


def test_grip_decision_uses_caliper_first():
    from plugsense.loop import grip_decision
    from plugsense.recover import Caliper
    cal = Caliper(empty_below=4.0, body_above=9.0)
    assert grip_decision(2.0, 0.9, None, caliper=cal) == "missed"
    assert grip_decision(6.0, 0.9, None, caliper=cal) == "cable"
    assert grip_decision(12.0, 0.2, None, caliper=cal) == "tilted"
    assert grip_decision(12.0, 0.9, None, caliper=cal) == "ok"

"""Checks the safety envelope on made-up signals. No hardware."""
import numpy as np

from plugsense.guard import Guard, Limits, calibrate, replay

LIM = Limits(ceiling=[200, 600, 400, 350], side=150, press=300, stall=6, window_s=0.4, press_s=1.0)
POS = np.array([2000, 2000, 2000, 2000.0])


def run(loads, moving=False, hz=50, seconds=3.0):
    g = Guard(LIM)
    for k in range(int(seconds * hz)):
        t = k / hz
        pos = POS + (np.array([0, k, -k, 0.0]) if moving else 0)
        why = g.update(t, pos, loads(t))
        if why:
            return why, t
    return None, None


def test_moving_freely_never_stops():
    assert run(lambda t: [50, 120, 100, 40], moving=True) == (None, None)


def test_pressing_while_moving_is_allowed():
    assert run(lambda t: [50, 250, 200, 40], moving=True)[0] is None


def test_pressing_while_stuck_stops_after_the_budget():
    why, t = run(lambda t: [50, 250, 200, 40])
    assert why == "press" and 1.3 < t < 1.6   # window fill (about 0.36 s) plus the 1.0 s budget


def test_ceiling_and_side_stop_at_once():
    assert run(lambda t: [50, 700 if t > 0.5 else 100, 100, 40], moving=True) == ("ceiling", 0.52)
    assert run(lambda t: [180 if t > 0.2 else 20, 100, 100, 40], moving=True)[0] == "side"


def test_short_presses_reset_the_budget():
    # pressing in 0.6 s bursts never adds up to a stop
    assert run(lambda t: [50, 250, 200, 40] if (t % 1.2) < 0.6 else [10, 30, 30, 10])[0] is None


def make_push(label, peak, stuck_s):
    t = np.arange(0, 2 + stuck_s, 0.02)
    pos = np.array([POS + (np.array([0, 10, -10, 0]) * min(x, 2.0) * 20) for x in t])
    load = np.array([[20, peak * min(x / 2, 1), peak * 0.7 * min(x / 2, 1), 30] for x in t])
    return {"label": label, "t": t, "pos": pos, "load": load}


def test_calibrate_and_replay():
    pushes = [make_push("lit", 400, 0.5), make_push("dark", 500, 3.0), make_push("lit", 300, 0.2)]
    lim = calibrate(pushes)
    assert lim.ceiling[1] == round(500 * 1.1) and lim.side == round(20 * 1.1)
    lim.side = 1000
    assert replay(pushes[1], lim)["stop"] == "press" and replay(pushes[2], lim)["stop"] is None


def test_press_still_fires_with_thinking_gaps():
    """ACT thinks for 0.45 s after every 30 ticks; the arm holds still meanwhile. The stall must still count."""
    g = Guard(LIM)
    t, why = 0.0, None
    for k in range(400):
        t += 1 / 30 + (0.45 if k % 30 == 29 else 0.0)
        why = g.update(t, POS, [50, 250, 200, 40])
        if why:
            break
    assert why == "press" and t < 2.5


def test_stall_start_is_remembered():
    g = Guard(LIM)
    for k in range(30):
        g.update(k / 50, POS + np.array([0, k, -k, 0]), [10, 50, 50, 10])   # moving for 0.6 s
    for k in range(30, 60):
        g.update(k / 50, POS + np.array([0, 29, -29, 0]), [50, 250, 200, 40])  # then stuck
    assert g.stall_start is not None and 0.45 <= g.stall_start <= 0.62


def test_headroom_and_suggest_only_loosen_for_lit():
    from plugsense.guard import headroom, suggest
    lit = make_push("lit", 500, 2.0)      # stuck pressing for about 2 s, then lit: stopping it would have been wrong
    dark = make_push("dark", 900, 3.0)    # harder and longer, but dark: must not loosen anything
    h = headroom(lit, LIM)
    assert h["ceiling_share"][1] == round(500 / 600, 2) and h["longest_press_s"] > LIM.press_s
    s = suggest([lit, dark], LIM)
    assert s["ceiling"][1] == LIM.ceiling[1]            # 500 * 1.1 = 550 is still under 600
    assert s["press_s"] > LIM.press_s and s["press_s"] < 3.0
    assert suggest([dark], LIM)["press_s"] == LIM.press_s


def test_rollout_attempts_reads_only_act_ticks(tmp_path):
    import json
    from plugsense.guard import JOINTS, rollout_attempts
    ep = tmp_path / "ep000"
    ep.mkdir()
    (ep / "meta.json").write_text(json.dumps({"episode_index": 0, "part": "policy", "lit": True, "guard": "shadow"}))
    head = ["t", "source", "cmd"] + [f"pos_{j}" for j in JOINTS] + [f"load_{j}" for j in JOINTS]
    rows = [[0.0, "policy", "policy"] + [1] * 8, [0.1, "policy", "hold"] + [9] * 8]
    (ep / "signals.csv").write_text("\n".join(",".join(map(str, r)) for r in [head] + rows))
    c = tmp_path / "ep001"
    c.mkdir()
    (c / "meta.json").write_text(json.dumps({"episode_index": 1, "part": "correction", "lit": True}))
    (c / "signals.csv").write_text("\n".join(",".join(map(str, r)) for r in [head] + rows))
    got = rollout_attempts(tmp_path)
    assert len(got) == 1 and got[0]["label"] == "lit" and len(got[0]["t"]) == 1


def test_recorded_demos_feed_calibrate(tmp_path):
    import json
    from plugsense.guard import JOINTS, recorded_demos
    for ep, lit in ((0, True), (1, False)):
        d = tmp_path / f"ep{ep:03d}"
        d.mkdir()
        (d / "meta.json").write_text(json.dumps({"episode": ep, "lit": lit}))
        head = ["t", "cmd", "gripper_cmd"] + [f"pos_{j}" for j in JOINTS] + [f"load_{j}" for j in JOINTS]
        rows = [[k / 30, "teleop", 5] + [2000] * 4 + [10 * (ep + 1), 100 + k, 50, 20] for k in range(30)]
        (d / "signals.csv").write_text("\n".join(",".join(map(str, r)) for r in [head] + rows))
    demos = recorded_demos(tmp_path)
    assert [d["label"] for d in demos] == ["lit", "dark"]
    lim = calibrate(demos)
    assert lim.ceiling[1] == round(129 * 1.1) and lim.side == round(10 * 1.1)


def test_unarmed_guard_only_has_the_ceiling():
    g = Guard(LIM, armed=False)
    for k in range(150):
        assert g.update(k / 50, POS, [180, 250, 200, 40]) is None     # side load and pressing while still
    assert g.update(3.0, POS, [50, 700, 100, 40]) == "ceiling"

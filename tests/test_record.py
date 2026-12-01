"""The end-of-episode rule for recorded demos. No hardware."""
from plugsense.record import episode_end


def test_display_must_stay_lit_for_a_second():
    since, done = None, False
    for k, lit in enumerate([1, 1, 0, 1, 1, 1, 1, 1, 1]):      # a flicker at k=2 restarts the count
        since, done = episode_end(since, k * 0.25, bool(lit))
        if done:
            break
    assert done and k == 7 and since == 0.75


def test_release_here_opens_jaws_without_moving_the_arm():
    from plugsense.record import release_here

    class Fake:
        def __init__(self):
            self.sent = []
        def get_observation(self):
            return {"shoulder_lift.pos": 30.0, "wrist_flex.pos": -20.0, "gripper.pos": 3.0, "front": None}
        def send_action(self, a):
            self.sent.append(dict(a))

    r = Fake()
    release_here(r, {"shoulder_lift.pos": 0.0, "wrist_flex.pos": 0.0, "gripper.pos": 45.0}, seconds=0.1)
    assert r.sent and all(a == {"shoulder_lift.pos": 30.0, "wrist_flex.pos": -20.0, "gripper.pos": 45.0} for a in r.sent)

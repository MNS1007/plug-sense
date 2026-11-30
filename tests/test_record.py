"""The end-of-episode rule for recorded demos. No hardware."""
from plugsense.record import episode_end


def test_display_must_stay_lit_for_a_second():
    since, done = None, False
    for k, lit in enumerate([1, 1, 0, 1, 1, 1, 1, 1, 1]):      # a flicker at k=2 restarts the count
        since, done = episode_end(since, k * 0.25, bool(lit))
        if done:
            break
    assert done and k == 7 and since == 0.75

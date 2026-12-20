import pytest

from gesture.tracker import GestureTracker


def feed(tracker, seq, camera="cam", hand="right", start=0.0, step=0.1):
    events = []
    for i, (g, c) in enumerate(seq):
        e = tracker.update(camera, hand, g, c, now=start + i * step)
        if e:
            events.append(e)
    return events


def test_fires_once_enough_frames_agree():
    t = GestureTracker(window=5, min_votes=3, min_confidence=0.7)
    events = feed(t, [("thumbs_up", 0.9), ("none", 0.9), ("thumbs_up", 0.8), ("thumbs_up", 0.95)])
    assert len(events) == 1
    assert events[0].gesture == "thumbs_up" and events[0].confidence == pytest.approx((0.9 + 0.8 + 0.95) / 3)


def test_single_flicker_does_not_fire():
    t = GestureTracker(window=5, min_votes=3)
    assert feed(t, [("none", 0.9), ("thumbs_up", 0.99), ("none", 0.9), ("open_palm", 0.9)]) == []


def test_low_confidence_frames_do_not_count():
    t = GestureTracker(window=5, min_votes=3, min_confidence=0.7)
    assert feed(t, [("thumbs_up", 0.5)] * 5) == []


def test_none_never_fires():
    assert feed(GestureTracker(), [("none", 0.99)] * 10) == []


def test_cooldown_suppresses_repeats_then_allows_again():
    t = GestureTracker(window=3, min_votes=2, cooldown=3.0)
    assert len(feed(t, [("wave", 0.9)] * 20, step=0.1)) == 1        # 2 seconds of holding it
    assert len(feed(t, [("wave", 0.9)] * 3, start=5.0)) == 1        # after cooldown
    assert len(feed(t, [("fist", 0.9)] * 3, start=5.5)) == 1        # other gestures unaffected


def test_cooldown_is_per_camera():
    t = GestureTracker(window=3, min_votes=2)
    assert len(feed(t, [("wave", 0.9)] * 3, camera="a")) == 1
    assert len(feed(t, [("wave", 0.9)] * 3, camera="b")) == 1


def test_old_frames_expire():
    t = GestureTracker(window=5, min_votes=3, max_age=2.0)
    feed(t, [("wave", 0.9)] * 2)
    assert feed(t, [("wave", 0.9)], start=10.0) == []  # earlier votes are stale


def test_hands_vote_separately():
    t = GestureTracker(window=5, min_votes=3)
    for i in range(2):
        assert t.update("cam", "left", "wave", 0.9, now=i) is None
        assert t.update("cam", "right", "wave", 0.9, now=i) is None


def test_invalid_config():
    with pytest.raises(ValueError):
        GestureTracker(window=2, min_votes=3)

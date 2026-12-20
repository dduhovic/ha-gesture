import numpy as np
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


def hand_at(x, y, length=100.0):
    """Fake 21 landmarks: a hand of the given length (wrist -> middle knuckle) around (x, y)."""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[:, 0], pts[:, 1] = x, y
    pts[0, 1] = y + length / 2   # wrist
    pts[9, 1] = y - length / 2   # middle-finger knuckle
    return pts


def feed_moving(tracker, positions, gesture="open_palm", length=100.0, step=0.1):
    events = []
    for i, (x, y) in enumerate(positions):
        e = tracker.update("cam", "right", gesture, 0.9, now=i * step, points=hand_at(x, y, length))
        if e:
            events.append(e)
    return events


def test_still_hand_fires():
    t = GestureTracker(window=5, min_votes=3, max_motion=0.3)
    jitter = [(500, 300), (503, 298), (498, 302)]  # a few pixels of natural shake
    assert len(feed_moving(t, jitter)) == 1


def test_waving_hand_does_not_fire():
    t = GestureTracker(window=5, min_votes=3, max_motion=0.3)
    wave = [(400, 300), (550, 300), (400, 300), (550, 300), (400, 300), (550, 300)]
    assert feed_moving(t, wave) == []


def test_motion_is_relative_to_hand_size():
    # The same 20 px movement is a big move for a small, far-away hand and a twitch for a close one.
    positions = [(500, 300), (520, 300), (500, 300)]
    assert feed_moving(GestureTracker(max_motion=0.3), positions, length=200.0) != []
    assert feed_moving(GestureTracker(max_motion=0.3), positions, length=40.0) == []


def test_fires_once_hand_stops_after_waving():
    t = GestureTracker(window=5, min_votes=3, max_motion=0.3)
    wave_then_hold = [(400, 300), (550, 300), (400, 300), (500, 300), (501, 300), (500, 301)]
    events = feed_moving(t, wave_then_hold)
    assert len(events) == 1 and events[0].timestamp == pytest.approx(0.5)


def test_motion_check_can_be_disabled():
    t = GestureTracker(window=5, min_votes=3, max_motion=None)
    assert len(feed_moving(t, [(400, 300), (550, 300), (400, 300)])) == 1


def test_held_gesture_fires_once():
    t = GestureTracker(window=5, min_votes=3, cooldown=3.0)
    assert len(feed(t, [("open_palm", 0.9)] * 100, step=0.1)) == 1   # 10 s of holding it


def test_repeat_fires_every_cooldown_while_held():
    t = GestureTracker(window=5, min_votes=3, cooldown=3.0, repeat=True)
    assert len(feed(t, [("open_palm", 0.9)] * 100, step=0.1)) == 4   # at 0.2, 3.2, 6.2, 9.2 s


def test_fires_again_after_hand_lets_go():
    t = GestureTracker(window=5, min_votes=3, cooldown=3.0)
    seq = [("open_palm", 0.9)] * 40 + [("none", 0.9)] * 5 + [("open_palm", 0.9)] * 5
    assert len(feed(t, seq)) == 2


def test_brief_flicker_does_not_release():
    t = GestureTracker(window=5, min_votes=3, cooldown=3.0)
    seq = [("open_palm", 0.9)] * 40 + [("none", 0.9)] * 2 + [("open_palm", 0.9)] * 40
    assert len(feed(t, seq)) == 1


def test_fires_again_after_hand_leaves_picture():
    t = GestureTracker(window=5, min_votes=3, cooldown=3.0, max_age=2.0)
    assert len(feed(t, [("open_palm", 0.9)] * 40)) == 1                 # 0 – 3.9 s
    assert len(feed(t, [("open_palm", 0.9)] * 5, start=6.5)) == 1       # hand gone 2.6 s, then back


def test_switching_gesture_fires_new_one():
    t = GestureTracker(window=5, min_votes=3)
    events = feed(t, [("open_palm", 0.9)] * 20 + [("thumbs_up", 0.9)] * 5)
    assert [e.gesture for e in events] == ["open_palm", "thumbs_up"]

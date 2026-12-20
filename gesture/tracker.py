"""Turn noisy per-frame predictions into clean gesture events.

A gesture fires only when it wins enough recent frames for the same hand, and then not again
for that camera until its cooldown has passed. One wave therefore triggers one automation.

Static gestures must also be held still: if the hand moved more than `max_motion` hand-lengths
across the agreeing frames, nothing fires. In a single frame a wave looks exactly like an open
palm; this is what tells them apart.

Holding a gesture fires it once. It can fire again only after the hand lets go of it: shows
something else for `min_votes` of the last `window` frames, or leaves the picture for `max_age`
seconds. With `repeat=True` a held gesture instead fires again every `cooldown` seconds.
"""
import time
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GestureEvent:
    camera: str
    hand: str
    gesture: str
    confidence: float
    timestamp: float


class GestureTracker:
    def __init__(
        self,
        window: int = 5,
        min_votes: int = 3,
        min_confidence: float = 0.7,
        cooldown: float = 3.0,
        max_age: float = 2.0,
        none_label: str = "none",
        max_motion: float | None = 0.3,
        repeat: bool = False,
    ):
        if min_votes > window:
            raise ValueError("min_votes cannot be larger than window")
        self.window = window
        self.min_votes = min_votes
        self.min_confidence = min_confidence
        self.cooldown = cooldown
        self.max_age = max_age
        self.none_label = none_label
        self.max_motion = max_motion
        self.repeat = repeat
        self.last_motion: float | None = None  # motion measured on the latest update, for --verbose
        # per (camera, hand): (gesture, confidence, time, hand centre or None, hand length or None)
        self._history: dict[tuple[str, str], deque[tuple]] = {}
        self._last_fired: dict[tuple[str, str], float] = {}
        self._held: dict[tuple[str, str], str] = {}        # (camera, hand) -> gesture that fired and is still up
        self._last_seen: dict[tuple[str, str], float] = {}  # (camera, hand) -> time of its latest frame

    def update(
        self,
        camera: str,
        hand: str,
        gesture: str,
        confidence: float,
        now: float | None = None,
        points: np.ndarray | None = None,
    ) -> GestureEvent | None:
        """`points`: the hand's (21, 2+) landmarks in pixels. Without them motion is not checked."""
        now = time.monotonic() if now is None else now
        hand_key = (camera, hand)
        history = self._history.setdefault(hand_key, deque(maxlen=self.window))
        while history and now - history[0][2] > self.max_age:
            history.popleft()  # frames from an earlier, unrelated appearance
        centre, length = _centre_and_length(points)
        history.append((gesture, confidence, now, centre, length))
        self.last_motion = None

        last_seen = self._last_seen.get(hand_key)
        self._last_seen[hand_key] = now
        held = self._held.get(hand_key)
        if held is not None and (
            (last_seen is not None and now - last_seen > self.max_age)        # hand was gone
            or sum(f[0] != held for f in history) >= self.min_votes           # hand changed pose
        ):
            del self._held[hand_key]
            held = None

        if gesture == self.none_label or confidence < self.min_confidence or gesture == held:
            return None
        agreeing = [f for f in history if f[0] == gesture and f[1] >= self.min_confidence]
        if len(agreeing) < self.min_votes:
            return None
        # Only the most recent agreeing frames: a hand that waved and then stopped fires
        # as soon as it has been still for `min_votes` frames.
        self.last_motion = _motion(agreeing[-self.min_votes:])
        if self.max_motion is not None and self.last_motion is not None and self.last_motion > self.max_motion:
            return None
        votes = [f[1] for f in agreeing]

        key = (camera, gesture)
        last = self._last_fired.get(key)
        if last is not None and now - last < self.cooldown:
            return None
        self._last_fired[key] = now
        if not self.repeat:
            self._held[hand_key] = gesture
        history.clear()  # the next event needs fresh votes
        return GestureEvent(camera, hand, gesture, sum(votes) / len(votes), now)

    def reset(self, camera: str | None = None) -> None:
        for state in (self._history, self._held, self._last_seen):
            for key in [k for k in state if camera is None or k[0] == camera]:
                del state[key]


def _centre_and_length(points: np.ndarray | None) -> tuple[np.ndarray | None, float | None]:
    if points is None:
        return None, None
    xy = np.asarray(points, dtype=np.float32)[:, :2]
    length = float(np.linalg.norm(xy[9] - xy[0]))  # wrist to middle-finger knuckle: stable whatever the fingers do
    return xy.mean(axis=0), length if length > 0 else None


def _motion(frames: list[tuple]) -> float | None:
    """Largest distance between any two hand centres, in hand-lengths (so it ignores distance to camera)."""
    if any(f[3] is None or f[4] is None for f in frames):
        return None
    centres = np.stack([f[3] for f in frames])
    spread = float(np.linalg.norm(centres[:, None] - centres[None], axis=-1).max())
    return spread / float(np.median([f[4] for f in frames]))

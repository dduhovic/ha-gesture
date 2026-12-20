"""Turn noisy per-frame predictions into clean gesture events.

A gesture fires only when it wins enough recent frames for the same hand, and then not again
for that camera until its cooldown has passed. One wave therefore triggers one automation.
"""
import time
from collections import deque
from dataclasses import dataclass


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
    ):
        if min_votes > window:
            raise ValueError("min_votes cannot be larger than window")
        self.window = window
        self.min_votes = min_votes
        self.min_confidence = min_confidence
        self.cooldown = cooldown
        self.max_age = max_age
        self.none_label = none_label
        self._history: dict[tuple[str, str], deque[tuple[str, float, float]]] = {}
        self._last_fired: dict[tuple[str, str], float] = {}

    def update(
        self, camera: str, hand: str, gesture: str, confidence: float, now: float | None = None
    ) -> GestureEvent | None:
        now = time.monotonic() if now is None else now
        history = self._history.setdefault((camera, hand), deque(maxlen=self.window))
        while history and now - history[0][2] > self.max_age:
            history.popleft()  # frames from an earlier, unrelated appearance
        history.append((gesture, confidence, now))

        if gesture == self.none_label or confidence < self.min_confidence:
            return None
        votes = [c for g, c, _ in history if g == gesture and c >= self.min_confidence]
        if len(votes) < self.min_votes:
            return None

        key = (camera, gesture)
        last = self._last_fired.get(key)
        if last is not None and now - last < self.cooldown:
            return None
        self._last_fired[key] = now
        history.clear()  # the next event needs fresh votes
        return GestureEvent(camera, hand, gesture, sum(votes) / len(votes), now)

    def reset(self, camera: str | None = None) -> None:
        if camera is None:
            self._history.clear()
            return
        for key in [k for k in self._history if k[0] == camera]:
            del self._history[key]

"""Find hands and their 21 landmarks with MediaPipe's HandLandmarker."""
import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

logger = logging.getLogger(__name__)

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_HAND_MODEL = Path("models/hand_landmarker.task")

# Bones between landmarks, for drawing. 0 = wrist, 4 = thumb tip, 8 = index tip, ...
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


@dataclass
class Hand:
    points: np.ndarray  # (21, 3) float32 in pixels; z is depth on the same scale as x
    handedness: str     # "left" or "right", from the person's point of view
    score: float        # how sure MediaPipe is about the handedness

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        x0, y0 = self.points[:, :2].min(axis=0)
        x1, y1 = self.points[:, :2].max(axis=0)
        return int(x0), int(y0), int(x1), int(y1)


def ensure_hand_model(path: Path = DEFAULT_HAND_MODEL) -> Path:
    """Download MediaPipe's hand landmark model (about 8 MB) on first use."""
    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading hand landmark model to %s", path)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(HAND_MODEL_URL, tmp)
        tmp.replace(path)
    return path


class HandDetector:
    """Wraps MediaPipe HandLandmarker.

    `mirrored`: MediaPipe assumes selfie-style mirrored images when it labels left/right.
    Security cameras and raw webcam frames are not mirrored, so by default the labels are
    swapped back. If left and right still come out reversed for your camera, flip this.
    """

    def __init__(
        self,
        model_path: Path = DEFAULT_HAND_MODEL,
        max_hands: int = 2,
        min_confidence: float = 0.5,
        mirrored: bool = False,
    ):
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_hand_model(model_path))),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=max_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._mirrored = mirrored

    def detect(self, bgr: np.ndarray) -> list[Hand]:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        hands = []
        for landmarks, categories in zip(result.hand_landmarks, result.handedness):
            points = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in landmarks], dtype=np.float32)
            label = categories[0].category_name.lower()
            if not self._mirrored:
                label = "right" if label == "left" else "left"
            hands.append(Hand(points, label, float(categories[0].score)))
        return hands

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def draw_hand(frame: np.ndarray, hand: Hand, caption: str = "", color=(0, 200, 255)) -> None:
    pts = hand.points[:, :2].astype(int)
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, 2)
    for p in pts:
        cv2.circle(frame, tuple(p), 3, (255, 255, 255), -1)
    if caption:
        x0, y0, _, _ = hand.bbox
        cv2.putText(frame, caption, (x0, max(20, y0 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

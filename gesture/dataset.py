"""Recorded samples on disk: one CSV row per hand, raw landmarks in pixels.

Raw points (not normalized features) are stored so the normalization can change later
without re-recording anything.
"""
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .features import NUM_POINTS

DEFAULT_DATA = Path("data/samples.csv")
META_COLUMNS = ["label", "hand", "handedness_score", "source", "timestamp"]
POINT_COLUMNS = [f"{axis}{i}" for i in range(NUM_POINTS) for axis in "xyz"]
COLUMNS = META_COLUMNS + POINT_COLUMNS


def append(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def make_row(label: str, points: np.ndarray, hand: str, score: float, source: str, timestamp: float) -> dict:
    row = {"label": label, "hand": hand, "handedness_score": f"{score:.3f}", "source": source,
           "timestamp": f"{timestamp:.3f}"}
    row.update({col: f"{v:.2f}" for col, v in zip(POINT_COLUMNS, np.asarray(points).reshape(-1))})
    return row


def load(path: Path = DEFAULT_DATA) -> tuple[list[str], np.ndarray]:
    """Returns (labels, points with shape (N, 21, 3))."""
    labels, points = [], []
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            labels.append(row["label"])
            points.append([float(row[c]) for c in POINT_COLUMNS])
    return labels, np.array(points, dtype=np.float32).reshape(-1, NUM_POINTS, 3)


def counts(path: Path = DEFAULT_DATA) -> Counter:
    if not Path(path).exists():
        return Counter()
    with Path(path).open(newline="") as f:
        return Counter(row["label"] for row in csv.DictReader(f))

import numpy as np
import pytest

from gesture import dataset


def fake_hand(template: np.ndarray, rng: np.random.Generator, x=300.0, y=200.0, size=100.0) -> np.ndarray:
    """A hand-like (21, 3) point set: a template placed somewhere in the image with jitter."""
    pts = template * size + rng.normal(0, 0.03 * size, template.shape)
    pts[:, 0] += x
    pts[:, 1] += y
    return pts.astype(np.float32)


@pytest.fixture
def synthetic_dataset(tmp_path):
    """Three clearly different 'gestures' at random positions and sizes."""
    rng = np.random.default_rng(0)
    templates = {name: rng.uniform(-1, 1, (21, 3)) for name in ("thumbs_up", "open_palm", "none")}
    for t in templates.values():
        t[0] = 0  # wrist
    path = tmp_path / "samples.csv"
    rows = []
    for name, template in templates.items():
        for _ in range(40):
            pts = fake_hand(template, rng, x=rng.uniform(100, 500), y=rng.uniform(100, 400), size=rng.uniform(40, 160))
            rows.append(dataset.make_row(name, pts, "right", 0.9, "test", 0.0))
    dataset.append(path, rows)
    return path, templates

"""Turn 21 hand landmarks into a model input vector, plus training-time augmentation.

Points come in as (21, 3) arrays in pixel units (x right, y down, z depth on the x scale).
"""
import numpy as np

NUM_POINTS = 21
NUM_FEATURES = NUM_POINTS * 3


def normalize(points: np.ndarray) -> np.ndarray:
    """Wrist at the origin, hand scaled to unit size, flattened to 63 floats.

    This makes the features independent of where the hand is in the frame and how far it is
    from the camera, while keeping its orientation (thumbs up != thumbs down).
    """
    p = np.asarray(points, dtype=np.float32).reshape(NUM_POINTS, 3)
    p = p - p[0]
    scale = float(np.linalg.norm(p[:, :2], axis=1).max())
    if scale < 1e-6:
        return np.zeros(NUM_FEATURES, dtype=np.float32)
    return (p / scale).reshape(-1)


def normalize_batch(points: np.ndarray) -> np.ndarray:
    return np.stack([normalize(p) for p in points]) if len(points) else np.zeros((0, NUM_FEATURES), np.float32)


def mirror(points: np.ndarray) -> np.ndarray:
    """Flip horizontally: a left hand becomes a right hand making the same gesture."""
    p = np.array(points, dtype=np.float32, copy=True)
    p[..., 0] *= -1
    return p


def augment(
    points: np.ndarray,
    copies: int = 8,
    max_rotation_deg: float = 15.0,
    scale_jitter: float = 0.1,
    noise: float = 0.01,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Make `copies` slightly varied versions of each hand in a (N, 21, 3) batch.

    Small rotations, uneven stretching and jitter mimic different camera angles and
    landmark noise, so a few dozen real samples per gesture go a long way.
    """
    rng = rng or np.random.default_rng()
    base = np.asarray(points, dtype=np.float32)
    out = []
    for _ in range(copies):
        p = base - base[:, :1]  # wrist origin so rotation/scale happen around the wrist
        size = np.linalg.norm(p[..., :2], axis=-1).max(axis=1, keepdims=True)[..., None]
        size = np.maximum(size, 1e-6)

        angle = np.deg2rad(rng.uniform(-max_rotation_deg, max_rotation_deg, len(p)))
        cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
        x, y = p[..., 0].copy(), p[..., 1].copy()
        p[..., 0] = x * cos - y * sin
        p[..., 1] = x * sin + y * cos

        p[..., :2] *= rng.uniform(1 - scale_jitter, 1 + scale_jitter, (len(p), 1, 2))
        p += rng.normal(0, noise, p.shape) * size
        out.append(p + base[:, :1])
    return np.concatenate(out).astype(np.float32)

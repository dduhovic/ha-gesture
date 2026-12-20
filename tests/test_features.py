import numpy as np

from gesture.features import NUM_FEATURES, augment, mirror, normalize


def test_normalize_ignores_position_and_size():
    rng = np.random.default_rng(1)
    hand = rng.uniform(-1, 1, (21, 3)).astype(np.float32)
    moved_and_scaled = hand * 3.5 + np.array([200, 80, 0], dtype=np.float32)
    moved_and_scaled[:, 2] = hand[:, 2] * 3.5  # depth scales too, but is not shifted
    np.testing.assert_allclose(normalize(hand), normalize(moved_and_scaled), atol=1e-5)


def test_normalize_keeps_orientation():
    hand = np.zeros((21, 3), np.float32)
    hand[1:, 1] = -np.arange(1, 21)       # fingers pointing up
    upside_down = hand.copy()
    upside_down[:, 1] *= -1
    assert not np.allclose(normalize(hand), normalize(upside_down))


def test_normalize_shape_and_unit_size():
    f = normalize(np.random.default_rng(2).uniform(0, 500, (21, 3)))
    assert f.shape == (NUM_FEATURES,) and f.dtype == np.float32
    xy = f.reshape(21, 3)[:, :2]
    assert np.allclose(xy[0], 0) and np.isclose(np.linalg.norm(xy, axis=1).max(), 1.0)


def test_normalize_degenerate_hand_is_zero():
    assert not normalize(np.ones((21, 3))).any()


def test_mirror_is_its_own_inverse_and_flips_x():
    hand = np.random.default_rng(3).uniform(0, 100, (21, 3)).astype(np.float32)
    np.testing.assert_allclose(mirror(mirror(hand)), hand)
    assert np.allclose(mirror(hand)[:, 0], -hand[:, 0]) and np.allclose(mirror(hand)[:, 1:], hand[:, 1:])


def test_augment_makes_copies_that_stay_close():
    rng = np.random.default_rng(4)
    hands = rng.uniform(0, 100, (5, 21, 3)).astype(np.float32)
    out = augment(hands, copies=3, rng=rng)
    assert out.shape == (15, 21, 3)
    original = np.stack([normalize(h) for h in hands])
    for k in range(3):
        varied = np.stack([normalize(h) for h in out[k * 5:(k + 1) * 5]])
        diff = np.abs(varied - original).max()
        assert 0 < diff < 0.6

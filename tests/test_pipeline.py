"""End to end: recorded CSV -> train -> .tflite on disk -> GestureClassifier (LiteRT runtime)."""
import numpy as np

from gesture import dataset
from gesture.classifier import GestureClassifier, labels_path_for
from gesture.features import mirror
from gesture.train import stratified_split, train

from conftest import fake_hand


def test_dataset_roundtrip(synthetic_dataset):
    path, _ = synthetic_dataset
    labels, points = dataset.load(path)
    assert len(labels) == 120 and points.shape == (120, 21, 3)
    assert dataset.counts(path) == {"thumbs_up": 40, "open_palm": 40, "none": 40}


def test_stratified_split_keeps_every_gesture():
    labels = ["a"] * 10 + ["b"] * 3 + ["c"] * 1
    tr, va = stratified_split(labels, 0.2, np.random.default_rng(0))
    assert sorted(np.concatenate([tr, va])) == list(range(14))
    assert {labels[i] for i in va} == {"a", "b"}  # "c" has one sample: kept for training


def test_train_export_and_classify(synthetic_dataset, tmp_path):
    path, templates = synthetic_dataset
    model_path = tmp_path / "model" / "gesture_classifier.tflite"
    result = train(path, model_path, epochs=60, augment_copies=2, seed=0)

    assert model_path.is_file() and labels_path_for(model_path).is_file()
    assert result.labels == ["none", "open_palm", "thumbs_up"]
    assert result.val_accuracy > 0.9, result.report()
    assert not any("no 'none'" in w.lower() for w in result.warnings)

    clf = GestureClassifier(model_path)
    rng = np.random.default_rng(99)
    for name, template in templates.items():
        hand = fake_hand(template, rng, x=250, y=250, size=90)
        for pts in (hand, mirror(hand)):  # works for both hands
            gesture, confidence = clf.predict(pts)
            assert gesture == name and 0 <= confidence <= 1
    probs = clf.probabilities(hand)
    assert np.isclose(probs.sum(), 1.0, atol=1e-4)

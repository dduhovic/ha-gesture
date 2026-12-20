"""Train the gesture classifier on recorded landmarks and export it as .tflite.

python -m gesture train
"""
import argparse
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import dataset
from .classifier import DEFAULT_MODEL, labels_path_for
from .features import NUM_FEATURES, augment, mirror, normalize_batch

MIN_SAMPLES_WARNING = 30


@dataclass
class TrainResult:
    labels: list[str]
    val_accuracy: float
    confusion: np.ndarray            # rows = true label, columns = predicted
    model_path: Path
    history: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def report(self) -> str:
        if not self.confusion.any():
            return "Validation accuracy: not measured (too few samples to hold any back)."
        width = max(len(l) for l in self.labels)
        lines = [f"Validation accuracy: {self.val_accuracy:.1%}", "",
                 "Per gesture (recall = share of real examples recognized, precision = share of predictions that were right):"]
        for i, label in enumerate(self.labels):
            real, predicted = self.confusion[i].sum(), self.confusion[:, i].sum()
            recall = self.confusion[i, i] / real if real else 0.0
            precision = self.confusion[i, i] / predicted if predicted else 0.0
            lines.append(f"  {label:<{width}}  recall {recall:6.1%}  precision {precision:6.1%}  ({real} val samples)")
        lines += ["", "Confusion matrix (rows = real, columns = predicted):",
                  " " * (width + 2) + " ".join(f"{i:>5}" for i in range(len(self.labels)))]
        for i, label in enumerate(self.labels):
            lines.append(f"  {label:<{width}} " + " ".join(f"{v:>5}" for v in self.confusion[i]) + f"   [{i}]")
        return "\n".join(lines)


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data", default=str(dataset.DEFAULT_DATA), help="recorded samples (default: %(default)s)")
    p.add_argument("--out", default=str(DEFAULT_MODEL), help="model file to write (default: %(default)s)")
    p.add_argument("--epochs", type=int, default=300, help="max epochs; training stops early when it stops improving")
    p.add_argument("--val-fraction", type=float, default=0.2, help="share of samples held out for checking (default: %(default)s)")
    p.add_argument("--augment-copies", type=int, default=8, help="varied copies per training sample (default: %(default)s)")
    p.add_argument("--seed", type=int, default=42)


def run(args: argparse.Namespace) -> None:
    result = train(Path(args.data), Path(args.out), epochs=args.epochs, val_fraction=args.val_fraction,
                   augment_copies=args.augment_copies, seed=args.seed, verbose=1)
    for w in result.warnings:
        print("WARNING:", w)
    print()
    print(result.report())
    print(f"\nSaved {result.model_path} and {labels_path_for(result.model_path)}")


def stratified_split(labels: list[str], val_fraction: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Hold out the same share of every gesture, so rare gestures still get checked."""
    labels_arr = np.array(labels)
    train_idx, val_idx = [], []
    for label in sorted(set(labels)):
        idx = rng.permutation(np.flatnonzero(labels_arr == label))
        n_val = int(round(len(idx) * val_fraction)) if len(idx) >= 2 else 0
        n_val = max(n_val, 1) if len(idx) >= 2 and val_fraction > 0 else n_val
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    return np.array(train_idx, dtype=int), np.array(val_idx, dtype=int)


def build_model(num_classes: int):
    import tensorflow as tf
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(NUM_FEATURES,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.1),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])


def train(
    data_path: Path = dataset.DEFAULT_DATA,
    model_path: Path = DEFAULT_MODEL,
    epochs: int = 300,
    val_fraction: float = 0.2,
    augment_copies: int = 8,
    seed: int = 42,
    verbose: int = 0,
) -> TrainResult:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")  # hide model-export chatter

    raw_labels, points = dataset.load(data_path)
    labels = sorted(set(raw_labels))
    warnings = _check_data(Counter(raw_labels))
    if len(labels) < 2:
        raise ValueError(f"Need at least 2 different gestures to train, found: {labels}")

    rng = np.random.default_rng(seed)
    tf.keras.utils.set_random_seed(seed)
    y_all = np.array([labels.index(l) for l in raw_labels])
    train_idx, val_idx = stratified_split(raw_labels, val_fraction, rng)

    # Both hands: every sample also counts as its mirror image.
    train_points = np.concatenate([points[train_idx], mirror(points[train_idx])])
    train_y = np.concatenate([y_all[train_idx]] * 2)
    if augment_copies:
        train_points = np.concatenate([train_points, augment(train_points, augment_copies, rng=rng)])
        train_y = np.concatenate([train_y] * (augment_copies + 1))
    val_points = np.concatenate([points[val_idx], mirror(points[val_idx])])
    val_y = np.concatenate([y_all[val_idx]] * 2)

    x_train, x_val = normalize_batch(train_points), normalize_batch(val_points)
    class_counts = np.bincount(train_y, minlength=len(labels))
    class_weight = {i: len(train_y) / (len(labels) * max(c, 1)) for i, c in enumerate(class_counts)}

    model = build_model(len(labels))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    has_val = len(val_y) > 0
    history = model.fit(
        x_train, train_y,
        validation_data=(x_val, val_y) if has_val else None,
        epochs=epochs, batch_size=64, class_weight=class_weight, verbose=verbose,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss" if has_val else "loss", patience=25, restore_best_weights=True)],
    )

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tflite = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    model_path.write_bytes(tflite)
    labels_path_for(model_path).write_text(json.dumps(labels, indent=2))

    if has_val:
        pred = _predict_tflite(tflite, x_val)  # check the exported file with the runtime detect uses
        confusion = np.zeros((len(labels), len(labels)), dtype=int)
        np.add.at(confusion, (val_y, pred), 1)
        accuracy = float((pred == val_y).mean())
    else:
        confusion, accuracy = np.zeros((len(labels), len(labels)), dtype=int), float("nan")
        warnings.append("No validation samples, so accuracy could not be measured.")

    return TrainResult(labels, accuracy, confusion, model_path,
                       {k: [float(v) for v in vals] for k, vals in history.history.items()}, warnings)


def _predict_tflite(model_bytes: bytes, x: np.ndarray) -> np.ndarray:
    from ai_edge_litert.interpreter import Interpreter
    interpreter = Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0]["index"], interpreter.get_output_details()[0]["index"]
    preds = []
    for row in x:
        interpreter.set_tensor(inp, row[None, :])
        interpreter.invoke()
        preds.append(int(np.argmax(interpreter.get_tensor(out)[0])))
    return np.array(preds, dtype=int)


def _check_data(counts: Counter) -> list[str]:
    warnings = [f"'{label}' has only {n} samples; aim for {MIN_SAMPLES_WARNING}+ (100+ is better)."
                for label, n in sorted(counts.items()) if n < MIN_SAMPLES_WARNING]
    if "none" not in counts:
        warnings.append("No 'none' samples. Without them every hand is forced into some gesture; "
                        "record random poses with --label none.")
    return warnings

"""Run the trained gesture model (.tflite) on hand landmarks."""
import json
from pathlib import Path

import numpy as np

from .features import normalize

DEFAULT_MODEL = Path("models/gesture_classifier.tflite")


def labels_path_for(model_path: Path) -> Path:
    return Path(model_path).with_name("labels.json")


class GestureClassifier:
    def __init__(self, model_path: Path = DEFAULT_MODEL):
        from ai_edge_litert.interpreter import Interpreter

        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"{model_path} not found. Train a model first: python -m gesture train")
        self.labels: list[str] = json.loads(labels_path_for(model_path).read_text())
        self._interpreter = Interpreter(model_path=str(model_path))
        self._interpreter.allocate_tensors()
        self._input = self._interpreter.get_input_details()[0]["index"]
        self._output = self._interpreter.get_output_details()[0]["index"]

    def probabilities(self, points: np.ndarray) -> np.ndarray:
        self._interpreter.set_tensor(self._input, normalize(points)[None, :])
        self._interpreter.invoke()
        return self._interpreter.get_tensor(self._output)[0]

    def predict(self, points: np.ndarray) -> tuple[str, float]:
        probs = self.probabilities(points)
        best = int(np.argmax(probs))
        return self.labels[best], float(probs[best])

"""Frame sources: webcam index, RTSP/HTTP stream, video file, image file or a folder of images."""
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_live(spec: str) -> bool:
    return spec.isdigit() or spec.split("://")[0].lower() in {"rtsp", "rtsps", "http", "https", "rtmp"}


def frames(spec: str, fps: float | None = None) -> Iterator[np.ndarray]:
    """Yield BGR frames from `spec`.

    Live sources are read on a background thread that keeps only the newest frame, so a slow
    model never falls behind a camera stream. `fps` caps how often frames are yielded.
    """
    path = Path(spec)
    if path.is_dir():
        yield from _image_folder(path)
    elif path.suffix.lower() in IMAGE_EXTENSIONS:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not read image {path}")
        yield image
    elif is_live(spec):
        yield from _live(spec, fps)
    else:
        yield from _video_file(spec)


def _image_folder(folder: Path) -> Iterator[np.ndarray]:
    for file in sorted(folder.iterdir()):
        if file.suffix.lower() in IMAGE_EXTENSIONS:
            image = cv2.imread(str(file))
            if image is not None:
                yield image


def _video_file(spec: str) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(spec)
    if not cap.isOpened():
        raise ValueError(f"Could not open {spec}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


def _live(spec: str, fps: float | None) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(int(spec) if spec.isdigit() else spec)
    if not cap.isOpened():
        raise ValueError(f"Could not open camera/stream {spec}")

    latest: list[np.ndarray | None] = [None]
    new_frame = threading.Event()
    stopped = threading.Event()

    def reader():
        while not stopped.is_set():
            ok, frame = cap.read()
            if not ok:
                stopped.set()
                break
            latest[0] = frame
            new_frame.set()
        new_frame.set()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    min_gap = 1.0 / fps if fps else 0.0
    last = 0.0
    try:
        while True:
            new_frame.wait()
            new_frame.clear()
            if stopped.is_set() and latest[0] is None:
                return
            frame, latest[0] = latest[0], None
            if frame is None:
                if stopped.is_set():
                    return
                continue
            wait = min_gap - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
            last = time.monotonic()
            yield frame
    finally:
        stopped.set()
        thread.join(timeout=2)
        cap.release()

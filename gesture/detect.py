"""Live gesture detection: frames -> hands -> gesture -> voting -> events (printed as JSON lines).

python -m gesture detect --source 0 --preview
python -m gesture detect --source 0 --camera living_room --mqtt 192.168.1.10   # send to Home Assistant

MQTT login comes from MQTT_USERNAME / MQTT_PASSWORD (environment or a .env file), so the
password never ends up in your shell history.
"""
import argparse
import json
import os
import time

import cv2

from .classifier import DEFAULT_MODEL, GestureClassifier
from .landmarks import HandDetector, draw_hand
from .sources import frames, is_live
from .tracker import GestureTracker


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--source", default="0", help="webcam index, rtsp:// URL, video file, image file or folder (default: 0)")
    p.add_argument("--camera", default=None, help="camera name used in events (default: the source)")
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="trained gesture model (default: %(default)s)")
    p.add_argument("--fps", type=float, default=8, help="live: frames analysed per second (default: %(default)s)")
    p.add_argument("--max-hands", type=int, default=2)
    p.add_argument("--window", type=int, default=5, help="recent frames considered per hand (default: %(default)s)")
    p.add_argument("--votes", type=int, default=3, help="frames in the window that must agree (default: %(default)s)")
    p.add_argument("--min-confidence", type=float, default=0.7, help="ignore predictions below this (default: %(default)s)")
    p.add_argument("--cooldown", type=float, default=3.0, help="seconds before the same gesture can fire again (default: %(default)s)")
    p.add_argument("--max-motion", type=float, default=0.3, help="hand must move less than this many hand-lengths while the gesture is held, so a wave is not an open palm; 0 disables (default: %(default)s)")
    p.add_argument("--repeat", action="store_true", help="a held gesture fires again every --cooldown seconds (default: once until the hand lets go)")
    p.add_argument("--preview", action="store_true", help="show a window with hands and predictions")
    p.add_argument("--verbose", action="store_true", help="print every per-frame prediction, not just events")
    p.add_argument("--mirrored", action="store_true", help="source is a mirrored/selfie image (affects left/right only)")
    p.add_argument("--mqtt", metavar="HOST", default=os.environ.get("MQTT_HOST"),
                   help="publish events to this MQTT broker for Home Assistant (default: $MQTT_HOST)")
    p.add_argument("--mqtt-port", type=int, default=int(os.environ.get("MQTT_PORT", 1883)), help="(default: %(default)s)")


def run(args: argparse.Namespace) -> None:
    if args.mqtt and not args.camera:
        raise SystemExit("--camera is required with --mqtt, e.g. --camera living_room (it names the Home Assistant entity)")
    camera = args.camera or args.source
    live = is_live(args.source)
    # Still images / video files: judge each frame on its own, no voting or cooldown across them.
    window, votes, cooldown = (args.window, args.votes, args.cooldown) if live else (1, 1, 0.0)
    tracker = GestureTracker(window=window, min_votes=votes, min_confidence=args.min_confidence, cooldown=cooldown,
                             max_motion=args.max_motion or None, repeat=args.repeat)
    classifier = GestureClassifier(args.model)
    publisher = None
    if args.mqtt:
        from .mqtt import MqttPublisher

        publisher = MqttPublisher(args.mqtt, camera, [g for g in classifier.labels if g != tracker.none_label],
                                  port=args.mqtt_port, username=os.environ.get("MQTT_USERNAME"),
                                  password=os.environ.get("MQTT_PASSWORD"))
        publisher.start()
    try:
        _detect(args, camera, live, tracker, classifier, publisher)
    finally:
        if publisher:
            publisher.stop()


def _detect(args, camera, live, tracker, classifier, publisher) -> None:
    with HandDetector(max_hands=args.max_hands, mirrored=args.mirrored) as detector:
        for frame in frames(args.source, fps=args.fps if live else None):
            for hand in detector.detect(frame):
                gesture, confidence = classifier.predict(hand.points)
                event = tracker.update(camera, hand.handedness, gesture, confidence, points=hand.points)
                if args.verbose:
                    motion = "" if tracker.last_motion is None else f"  motion {tracker.last_motion:.2f}"
                    print(f"  {hand.handedness:<5} {gesture:<15} {confidence:.2f}{motion}", flush=True)
                if event:
                    print(json.dumps({"camera": event.camera, "hand": event.hand, "gesture": event.gesture,
                                      "confidence": round(event.confidence, 3), "time": time.time()}), flush=True)
                    if publisher:
                        publisher.publish(event.gesture, event.hand, event.confidence)
                if args.preview:
                    moving = tracker.max_motion is not None and (tracker.last_motion or 0) > tracker.max_motion
                    draw_hand(frame, hand, f"{hand.handedness}: {gesture} {confidence:.0%}" + (" (moving)" if moving else ""))
            if args.preview:
                cv2.imshow("detect (q to quit)", frame)
                if cv2.waitKey(1 if live else 0) & 0xFF == ord("q"):
                    break
    if args.preview:
        cv2.destroyAllWindows()

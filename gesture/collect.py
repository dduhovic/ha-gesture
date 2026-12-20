"""Record labelled hand landmarks for training.

Live camera:   python -m gesture collect --label thumbs_up --source 0
Frigate cam:   python -m gesture collect --label thumbs_up --source rtsp://FRIGATE_HOST:8554/front_door
Saved images:  python -m gesture collect --label thumbs_up --source path/to/folder
"""
import argparse
import time
from pathlib import Path

import cv2

from . import dataset
from .landmarks import HandDetector, draw_hand
from .sources import IMAGE_EXTENSIONS, frames, is_live


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--label", required=True, help='gesture name, e.g. thumbs_up. Record "none" too: random hand poses that should NOT trigger anything')
    p.add_argument("--source", default="0", help="webcam index, rtsp:// URL, video file, image file or folder (default: 0)")
    p.add_argument("--out", default=str(dataset.DEFAULT_DATA), help="CSV to append to (default: %(default)s)")
    p.add_argument("--seconds", type=float, default=20, help="live: how long to record (default: %(default)s)")
    p.add_argument("--countdown", type=float, default=3, help="live: seconds to get into position (default: %(default)s)")
    p.add_argument("--interval", type=float, default=0.15, help="live: min seconds between saved samples (default: %(default)s)")
    p.add_argument("--every", type=int, default=3, help="video file: use every Nth frame (default: %(default)s)")
    p.add_argument("--max-hands", type=int, default=1, help="hands per frame to record (default: %(default)s)")
    p.add_argument("--preview", action=argparse.BooleanOptionalAction, default=None, help="show a window (default: on for live sources)")
    p.add_argument("--mirrored", action="store_true", help="source is a mirrored/selfie image (affects left/right only)")


def run(args: argparse.Namespace) -> None:
    live = is_live(args.source)
    preview = live if args.preview is None else args.preview
    saved = 0
    start = time.monotonic()
    last_saved = 0.0

    with HandDetector(max_hands=args.max_hands, mirrored=args.mirrored) as detector:
        if live:
            print(f"Get ready: recording '{args.label}' starts in {args.countdown:.0f}s, for {args.seconds:.0f}s. Vary angle and distance a little.")
        for i, frame in enumerate(frames(args.source, fps=15 if live else None)):
            now = time.monotonic()
            elapsed = now - start
            if live and elapsed > args.countdown + args.seconds:
                break
            if not live and _is_video(args.source) and i % args.every:
                continue

            hands = detector.detect(frame)
            recording = not live or elapsed >= args.countdown
            if recording and hands and (not live or now - last_saved >= args.interval):
                dataset.append(args.out, [
                    dataset.make_row(args.label, h.points, h.handedness, h.score, args.source, time.time())
                    for h in hands
                ])
                saved += len(hands)
                last_saved = now

            if preview:
                for h in hands:
                    draw_hand(frame, h, h.handedness)
                if live:
                    status = (f"REC {args.label}: {saved} saved, {args.countdown + args.seconds - elapsed:.0f}s left"
                              if recording else f"Get ready: {args.countdown - elapsed:.0f}")
                    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 0, 255) if recording else (0, 200, 255), 2)
                cv2.imshow("collect (q to stop)", frame)
                if cv2.waitKey(1 if live else 300) & 0xFF == ord("q"):
                    break
    if preview:
        cv2.destroyAllWindows()

    print(f"Saved {saved} '{args.label}' samples to {args.out}")
    print("Totals:", dict(sorted(dataset.counts(args.out).items())))


def _is_video(spec: str) -> bool:
    p = Path(spec)
    return p.is_file() and p.suffix.lower() not in IMAGE_EXTENSIONS

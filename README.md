# ha-gesture

Hand gesture recognition for Home Assistant cameras.

```
camera frame ──► MediaPipe HandLandmarker ──► 21 hand points ──► small TensorFlow model ──► gesture
                 (finds hands, Google model)                    (trained on YOUR samples)      │
                                                                                               ▼
                                                     voting over recent frames + cooldown ──► event
```

MediaPipe finds the hands; a tiny classifier you train turns hand points into your own
gestures. Because the classifier only sees finger positions (not pixels), 50–200 samples per
gesture are enough, and lighting/background barely matter.

## Setup

Python 3.12+.

```sh
python3 -m venv .venv
.venv/bin/pip install -e ".[train,dev]"   # runtime-only install: pip install -e .
source .venv/bin/activate
```

The MediaPipe hand model (~8 MB) downloads to `models/` on first run.

## 1. Record samples

Record each gesture for ~20 seconds. Move a bit: turn your hand, change distance, use both hands.

```sh
python -m gesture collect --label thumbs_up --source 0        # Mac webcam
python -m gesture collect --label open_palm --source 0
python -m gesture collect --label none      --source 0        # important, see below
```

**Record a `none` class.** Relaxed hands, scratching your head, holding a phone, half-made
gestures. Without it, every hand is forced into some gesture and you get false triggers.

**Record on the cameras you'll use.** Frigate's go2rtc re-streams every camera, so you can
point straight at it:

```sh
python -m gesture collect --label thumbs_up --source rtsp://FRIGATE_HOST:8554/front_door --seconds 30
```

There's a 3-second countdown (`--countdown`), then a sample is saved every 0.15 s
(`--interval`) while a hand is visible. It also accepts a video file or a folder of images
(e.g. exported Frigate snapshots). Samples append to `data/samples.csv`: landmark numbers
only, no images.

## 2. Train

```sh
python -m gesture train
```

…or open `notebooks/train.ipynb` for the same thing with charts (sample counts, training
curves, confusion matrix). It holds back 20% of the samples to measure accuracy and prints which
gestures get mixed up. Writes `models/gesture_classifier.tflite` and `models/labels.json`.

Training mirrors every sample (so one model covers left and right hands) and adds slightly
rotated/stretched copies, so it generalises from few samples.

## 3. Detect

```sh
python -m gesture detect --source 0 --preview
python -m gesture detect --source rtsp://FRIGATE_HOST:8554/front_door --camera front_door
```

Prints one JSON line per gesture event:

```json
{"camera": "front_door", "hand": "right", "gesture": "thumbs_up", "confidence": 0.94, "time": 1797200000.0}
```

A gesture fires when it wins 3 of the last 5 frames (`--votes`, `--window`) above 70%
confidence (`--min-confidence`). Holding it fires once: it fires again only after your hand shows
something else or leaves the picture, and at least 3 s later (`--cooldown`). Add `--repeat` to make
a held gesture fire every 3 s instead, e.g. for "hold to keep turning the volume up". `--verbose` shows every
per-frame prediction.

The hand must also be held still: if it moves more than 0.3 hand-lengths across those frames
(`--max-motion`), nothing fires. In a single frame a wave looks exactly like an open palm; this is
what tells them apart. The preview shows "(moving)" when a gesture is held back for this reason,
and `--verbose` prints the measured motion. If gestures held still don't fire, raise it; if waves
still trigger, lower it. `--max-motion 0` turns the check off.

If left and right come out swapped, add `--mirrored` (only matters for the `hand` field).

## 4. Send to Home Assistant (MQTT)

Needs an MQTT broker that Home Assistant uses, e.g. the Mosquitto add-on. Give the detector its
own login: in the add-on's Configuration tab, set

```yaml
logins:
  - username: gesture_mqtt
    password: ...
```

then Save and restart the add-on. (Mosquitto also accepts Home Assistant user logins, but a
dedicated add-on login is simpler and independent of user settings like "Local access only".)

Put the login in a `.env` file in the project folder (git ignores it). Use the broker's network
address; `core-mosquitto` only resolves inside Home Assistant:

```sh
MQTT_HOST=192.168.1.10      # your Home Assistant / broker IP
MQTT_USERNAME=gesture_mqtt
MQTT_PASSWORD=...
```

```sh
python -m gesture detect --source 0 --camera living_room --mqtt "$MQTT_HOST"
# or, with MQTT_HOST in .env, --mqtt is picked up automatically:
python -m gesture detect --source 0 --camera living_room
```

Home Assistant discovers a **Living room** device with the entity `event.living_room_gesture`
(Settings → Devices & services → MQTT). Its event types are your trained gestures, so retrain and
restart the detector to add new ones. It shows as unavailable while the detector isn't running.

Example automation:

```yaml
triggers:
  - trigger: state
    entity_id: event.living_room_gesture
conditions:
  - condition: state
    entity_id: event.living_room_gesture
    attribute: event_type
    state: thumbs_up
actions:
  - action: light.toggle
    target:
      entity_id: light.living_room
```

Each event also has `hand` (`left`/`right`) and `confidence` attributes.

## Project layout

| File | Purpose |
|---|---|
| `gesture/landmarks.py` | MediaPipe hand detection → `Hand(points, handedness)` |
| `gesture/features.py` | Normalise points (position/size independent), mirroring, augmentation |
| `gesture/classifier.py` | Runs the `.tflite` model with LiteRT (no full TensorFlow needed) |
| `gesture/tracker.py` | Frame voting and cooldowns → `GestureEvent` |
| `gesture/mqtt.py` | Home Assistant MQTT Discovery and event publishing |
| `gesture/sources.py` | Webcam / RTSP / video / image folder; live streams always give the newest frame |
| `gesture/dataset.py` | `data/samples.csv` read/write |
| `gesture/collect.py`, `train.py`, `detect.py` | The three commands |
| `notebooks/train.ipynb` | Training with charts |

```sh
pytest   # includes an end-to-end train → .tflite → classify test on synthetic data
```

## Roadmap

- [x] Record, train, detect (this step)
- [ ] Only run when someone is there: Frigate `person` events (crop to the person box) or Home Assistant motion/person sensors; until then it runs continuously
- [x] Home Assistant MQTT Discovery: one `event` entity per camera (`event.front_door_gesture`)
- [ ] Package as a Home Assistant add-on: ingress-only web UI, MQTT credentials from the Supervisor
- [ ] "Record gesture" and "retrain" buttons in the web UI
- [ ] Motion gestures (swipe/wave) from sequences of frames
- [ ] Continuous controls: hand position or finger spread as a value, not an event
  - "Grab and move": hold a flat hand to grab, move it up/down to set brightness or volume
    (hand position stays reliable even on far-away cameras; exempt from the hold-still check)
  - Pinch dimmer: thumb–index gap as a value (webcam distance only: fingertips blur when far)
  - Needs Home Assistant to receive values (e.g. a `number` entity or brightness deltas over MQTT)

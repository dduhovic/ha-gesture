"""Publish gesture events to Home Assistant over MQTT, with MQTT Discovery.

Each camera shows up in Home Assistant as a device with one `event` entity, e.g.
`event.living_room_gesture`. Its event types are the gestures the model knows; every event
also carries `hand` and `confidence` as attributes.

Topics (camera "living_room"):
  homeassistant/event/ha_gesture_living_room/gesture/config   discovery, retained
  ha_gesture/living_room/status                               online / offline, retained
  ha_gesture/living_room/event                                {"event_type": "thumbs_up", ...}
"""
import json
import logging
import re
from importlib.metadata import PackageNotFoundError, version

logger = logging.getLogger(__name__)

DISCOVERY_PREFIX = "homeassistant"
BASE_TOPIC = "ha_gesture"
PROJECT_URL = "https://github.com/dduhovic/ha-gesture"

try:
    VERSION = version("ha-gesture")
except PackageNotFoundError:  # running from a checkout without `pip install -e .`
    VERSION = "dev"


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if not slug:
        raise ValueError(f"camera name {name!r} has no letters or digits")
    return slug


def topics(camera: str) -> dict[str, str]:
    slug = slugify(camera)
    return {
        "config": f"{DISCOVERY_PREFIX}/event/{BASE_TOPIC}_{slug}/gesture/config",
        "status": f"{BASE_TOPIC}/{slug}/status",
        "event": f"{BASE_TOPIC}/{slug}/event",
    }


def discovery_config(camera: str, gestures: list[str]) -> dict:
    slug = slugify(camera)
    t = topics(camera)
    return {
        "name": "Gesture",
        "unique_id": f"{BASE_TOPIC}_{slug}",
        "state_topic": t["event"],
        "availability_topic": t["status"],
        "event_types": gestures,
        "icon": "mdi:hand-wave",
        "device": {
            "identifiers": [f"{BASE_TOPIC}_{slug}"],
            "name": slug.replace("_", " ").capitalize(),
            "manufacturer": "ha-gesture",
            "model": "Gesture detector",
            "sw_version": VERSION,
        },
        "origin": {"name": "ha-gesture", "sw_version": VERSION, "support_url": PROJECT_URL},
    }


def event_payload(gesture: str, hand: str, confidence: float) -> dict:
    return {"event_type": gesture, "hand": hand, "confidence": round(confidence, 3)}


class MqttPublisher:
    """Keeps a connection to the broker (reconnecting by itself) and publishes events.

    Discovery is re-sent whenever Home Assistant comes back online, so entities survive an
    HA restart even if the broker lost its retained messages.
    """

    def __init__(self, host: str, camera: str, gestures: list[str], port: int = 1883,
                 username: str | None = None, password: str | None = None, client=None):
        self.camera = camera
        self.gestures = gestures
        self.topics = topics(camera)
        if client is None:
            import paho.mqtt.client as mqtt

            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{BASE_TOPIC}_{slugify(camera)}")
        self.client = client
        if username:
            client.username_pw_set(username, password)
        client.will_set(self.topics["status"], "offline", qos=1, retain=True)
        client.on_connect = self._on_connect
        client.on_message = self._on_message
        self._host, self._port = host, port

    def start(self) -> None:
        self.client.connect_async(self._host, self._port)
        self.client.loop_start()

    def publish(self, gesture: str, hand: str, confidence: float) -> None:
        self.client.publish(self.topics["event"], json.dumps(event_payload(gesture, hand, confidence)), qos=1)

    def stop(self) -> None:
        self.client.publish(self.topics["status"], "offline", qos=1, retain=True).wait_for_publish(timeout=2)
        self.client.disconnect()
        self.client.loop_stop()

    def _announce(self) -> None:
        config = discovery_config(self.camera, self.gestures)
        self.client.publish(self.topics["config"], json.dumps(config), qos=1, retain=True)
        self.client.publish(self.topics["status"], "online", qos=1, retain=True)

    def _on_connect(self, client, userdata, flags, reason_code, properties=None) -> None:
        if reason_code.is_failure:
            logger.error("MQTT connection to %s:%s refused: %s", self._host, self._port, reason_code)
            return
        logger.info("Connected to MQTT %s:%s; Home Assistant entity: event.%s_gesture",
                    self._host, self._port, slugify(self.camera))
        client.subscribe(f"{DISCOVERY_PREFIX}/status")
        self._announce()

    def _on_message(self, client, userdata, message) -> None:
        if message.topic == f"{DISCOVERY_PREFIX}/status" and message.payload == b"online":
            self._announce()

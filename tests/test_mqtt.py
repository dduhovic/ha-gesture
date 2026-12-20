import json

import pytest

from gesture.mqtt import MqttPublisher, discovery_config, event_payload, slugify, topics


def test_slugify():
    assert slugify("Living Room") == "living_room"
    assert slugify("front-door 2") == "front_door_2"
    with pytest.raises(ValueError):
        slugify("!!!")


def test_discovery_config_describes_event_entity():
    c = discovery_config("Living Room", ["fist", "thumbs_up"])
    assert c["unique_id"] == "ha_gesture_living_room"
    assert c["event_types"] == ["fist", "thumbs_up"]
    assert c["state_topic"] == "ha_gesture/living_room/event"
    assert c["availability_topic"] == "ha_gesture/living_room/status"
    assert c["device"]["name"] == "Living room"  # + entity name "Gesture" -> event.living_room_gesture
    assert topics("Living Room")["config"] == "homeassistant/event/ha_gesture_living_room/gesture/config"


def test_event_payload():
    assert event_payload("peace", "left", 0.98765) == {"event_type": "peace", "hand": "left", "confidence": 0.988}


class FakeResult:
    def wait_for_publish(self, timeout=None):
        pass


class FakeClient:
    def __init__(self):
        self.published, self.subscribed, self.will, self.login = [], [], None, None

    def username_pw_set(self, u, p): self.login = (u, p)
    def will_set(self, topic, payload, qos, retain): self.will = (topic, payload, retain)
    def connect_async(self, host, port): pass
    def loop_start(self): pass
    def loop_stop(self): pass
    def disconnect(self): pass
    def subscribe(self, topic): self.subscribed.append(topic)

    def publish(self, topic, payload, qos=0, retain=False):
        self.published.append((topic, payload, retain))
        return FakeResult()


class Ok:
    is_failure = False


class Msg:
    def __init__(self, topic, payload): self.topic, self.payload = topic, payload


def test_publisher_announces_publishes_and_goes_offline():
    client = FakeClient()
    pub = MqttPublisher("broker", "living_room", ["fist", "peace"], username="u", password="p", client=client)
    assert client.login == ("u", "p")
    assert client.will == ("ha_gesture/living_room/status", "offline", True)

    pub._on_connect(client, None, None, Ok())
    assert "homeassistant/status" in client.subscribed
    config_topic, config, retained = client.published[0]
    assert config_topic.endswith("/config") and retained and json.loads(config)["event_types"] == ["fist", "peace"]
    assert client.published[1] == ("ha_gesture/living_room/status", "online", True)

    pub.publish("peace", "right", 0.9)
    topic, payload, retained = client.published[-1]
    assert topic == "ha_gesture/living_room/event" and not retained  # events must never be replayed
    assert json.loads(payload)["event_type"] == "peace"

    client.published.clear()
    pub._on_message(client, None, Msg("homeassistant/status", b"online"))  # HA restarted
    assert [t for t, _, _ in client.published][0].endswith("/config")

    pub.stop()
    assert client.published[-1] == ("ha_gesture/living_room/status", "offline", True)

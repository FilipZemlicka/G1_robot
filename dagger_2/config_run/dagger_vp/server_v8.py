"""Read-only server_v8 SSE telemetry and bounded HTTP transport."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np

# Verified against server_v8/pc_server/g1_server/constants.py and NX motor indices.
MOTOR_NAMES = (
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee",
    "left_ankle_pitch", "left_ankle_roll", "right_hip_pitch", "right_hip_roll",
    "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
    "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
)


def request_json(server_url, path, *, body=None, timeout=0.5):
    data = None if body is None else json.dumps(body, allow_nan=False).encode("utf-8")
    request = urllib.request.Request(server_url.rstrip("/") + path, data=data,
                                     headers={"Content-Type": "application/json"},
                                     method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"{path}: HTTP {exc.code}: {detail}") from exc
    if not isinstance(result, dict) or result.get("ok") is False:
        raise RuntimeError(f"{path}: {result}")
    return result


def decode_motor_packet(packet):
    """Return measured joint positions and the NX lowstate acquisition time."""
    if packet.get("schema") != "g1_telemetry_v3":
        raise ValueError("Expected server_v8 g1_telemetry_v3 packet")
    age = float(packet["source_age_s"]["lowstate"])
    stamp = float(packet["time_unix"]) - age
    if not np.isfinite([age, stamp]).all() or age < 0:
        raise ValueError("Invalid lowstate source timestamp")
    positions = {}
    for motor in packet["motors"]:
        index = int(motor["i"])
        if not 0 <= index < len(MOTOR_NAMES) or motor.get("populated") is False:
            continue
        value = float(motor["q"])
        if not np.isfinite(value) or MOTOR_NAMES[index] in positions:
            raise ValueError(f"Invalid or duplicate measured motor {index}")
        positions[MOTOR_NAMES[index]] = value
    if not positions:
        raise ValueError("No measured motor positions in packet")
    return {"positions": positions, "timestamp_unix_s": stamp}


class ServerTelemetry:
    """Continuously consume /events without creating an external-control lease."""

    def __init__(self, server_url, startup_timeout=10.0, max_age=0.5):
        self.url = server_url.rstrip("/") + "/events"
        self.startup_timeout = startup_timeout
        self.max_age = max_age
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.stop = threading.Event()
        self.latest = None
        self.received = 0.0
        self.error = ""
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._consume, daemon=True, name="g1-policy-telemetry")
        self.thread.start()

    def _consume(self):
        while not self.stop.is_set():
            try:
                with urllib.request.urlopen(self.url, timeout=1.0) as response:
                    data_lines = []
                    while not self.stop.is_set():
                        line = response.readline()
                        if not line:
                            raise ConnectionError("Telemetry SSE disconnected")
                        line = line.decode("utf-8").rstrip("\r\n")
                        if line.startswith("data:"):
                            data_lines.append(line[5:].lstrip())
                        elif not line and data_lines:
                            try:
                                payload = decode_motor_packet(json.loads("\n".join(data_lines)))
                            except (ValueError, KeyError, TypeError) as exc:
                                with self.lock:
                                    self.error = f"Invalid lowstate packet: {exc}"
                            else:
                                with self.lock:
                                    self.latest = payload
                                    self.received = time.monotonic()
                                    self.error = ""
                                self.ready.set()
                            data_lines = []
            except Exception as exc:
                with self.lock:
                    self.error = str(exc)
                self.stop.wait(0.1)

    def read_positions(self):
        if not self.ready.wait(self.startup_timeout):
            raise RuntimeError(f"No motor telemetry from {self.url}: {self.error}")
        with self.lock:
            if time.monotonic() - self.received > self.max_age:
                raise RuntimeError(f"Motor telemetry stream is stale: {self.error}")
            # The outer loop also checks the NX acquisition timestamp, so fresh
            # SSE packets containing old DDS samples do not count as fresh state.
            return dict(self.latest)

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=1.2)


def velocity_maxima(state):
    limits = state["limits"]
    result = [float(limits[key]) for key in ("vx", "vy", "yaw")]
    if not np.isfinite(result).all() or min(result) <= 0:
        raise ValueError("Invalid server velocity limits")
    return result


def require_waist_receiver(state):
    """Distinguish the new receiver from the old locomotion-only waist path."""
    raw = state.get("arm_raw", {})
    if "waist_target_q" not in raw:
        raise RuntimeError("NX receiver lacks waist targets; run server_v8/code/g1_robot_command_receiver.py")
    actual = raw.get("waist_actual_q", {})
    names = ("waist_yaw", "waist_roll", "waist_pitch")
    if not all(name in actual and np.isfinite(actual[name]) for name in names):
        raise RuntimeError("Updated receiver has not reported measured waist_actual_q")

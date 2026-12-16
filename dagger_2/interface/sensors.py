"""Read-only sensor acquisition; no external-control session is created here."""
from dataclasses import dataclass
import json
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

MOTOR_NAMES = (
    'left_hip_pitch', 'left_hip_roll', 'left_hip_yaw', 'left_knee',
    'left_ankle_pitch', 'left_ankle_roll', 'right_hip_pitch', 'right_hip_roll',
    'right_hip_yaw', 'right_knee', 'right_ankle_pitch', 'right_ankle_roll',
    'waist_yaw', 'waist_roll', 'waist_pitch',
    'left_shoulder_pitch', 'left_shoulder_roll', 'left_shoulder_yaw', 'left_elbow',
    'left_wrist_roll', 'left_wrist_pitch', 'left_wrist_yaw',
    'right_shoulder_pitch', 'right_shoulder_roll', 'right_shoulder_yaw', 'right_elbow',
    'right_wrist_roll', 'right_wrist_pitch', 'right_wrist_yaw',
)


def request_json(url, path, body=None, timeout=.7):
    data = None if body is None else json.dumps(body, allow_nan=False).encode()
    request = urllib.request.Request(url.rstrip('/') + path, data=data,
                                     headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        # HTTPError.__str__ hides the server's JSON reason (collision, FSM,
        # target validation or expired ownership). Read it before closing.
        with exc:
            content = exc.read(8192).decode('utf-8', errors='replace')
        try:
            payload = json.loads(content)
            if isinstance(payload, dict):
                detail = payload.get('error') or payload.get('message') or content
            else:
                detail = content
        except (ValueError, TypeError):
            detail = content
        detail = ' '.join(str(detail or exc.reason).split())[:1600]
        raise RuntimeError(f'{request.get_method()} {path}: HTTP {exc.code} {exc.reason}: {detail}') from exc
    if not isinstance(result, dict) or result.get('ok') is False:
        raise RuntimeError(f'{request.get_method()} {path}: {result}')
    return result


def finite_vector(value, size, name):
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f'Neplatné {name}; očekávám {size} konečných hodnot.')
    return vector


def rotate(vector, quaternion):
    """Active WXYZ quaternion rotation, independent of torch/device."""
    q = finite_vector(quaternion, 4, 'quaternion')
    norm = np.linalg.norm(q)
    if not .5 < norm < 1.5:
        raise ValueError('Neplatná norma IMU quaternionu.')
    q = q / norm
    xyz = q[1:]
    cross = np.cross(xyz, vector)
    return vector + 2 * (q[0] * cross + np.cross(xyz, cross))


@dataclass(frozen=True)
class RobotState:
    q: dict
    dq: dict
    gyro: np.ndarray
    quaternion: np.ndarray
    timestamp: float

    def check_age(self, max_age):
        age = time.time() - self.timestamp
        if not np.isfinite(age) or age < -.1 or age > max_age:
            raise RuntimeError(f'Stará telemetrie nebo nesynchronizované hodiny: {age:.3f} s.')
        return age


def decode_packet(packet):
    if packet.get('schema') != 'g1_telemetry_v3':
        raise ValueError('Očekávám g1_telemetry_v3.')
    source_age = float(packet['source_age_s']['lowstate'])
    timestamp = float(packet['time_unix']) - source_age
    if not np.isfinite([source_age, timestamp]).all() or source_age < 0:
        raise ValueError('Neplatný čas lowstate.')
    q, dq = {}, {}
    for motor in packet['motors']:
        index = int(motor['i'])
        if not 0 <= index < len(MOTOR_NAMES):
            continue
        name = MOTOR_NAMES[index]
        if name in q or motor.get('populated') is False:
            raise ValueError(f'Duplicitní nebo neaktivní motor: {name}')
        position, velocity = finite_vector([motor['q'], motor['dq']], 2, name)
        q[name], dq[name] = position, velocity
    if set(q) != set(MOTOR_NAMES):
        raise ValueError('Chybí motory: ' + ', '.join(sorted(set(MOTOR_NAMES) - set(q))))
    imu = packet['imu']
    gyro = finite_vector(imu['gyroscope'], 3, 'gyro')
    quaternion = finite_vector(imu['quaternion_wxyz'], 4, 'orientace WXYZ')
    rotate(np.array([0., 0., -1.]), quaternion)  # validate orientation
    return RobotState(q, dq, gyro, quaternion, timestamp)


class LatestStream:
    def __init__(self, url, timeout, max_age):
        self.url, self.timeout, self.max_age = url.rstrip('/'), timeout, max_age
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.latest, self.received = None, 0.
        self.error = 'Čekám na data.'
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop.is_set():
            try:
                self.consume()
            except Exception as exc:
                with self.lock:
                    self.error = str(exc)
                    self.latest = None
                self.stop.wait(.1)

    def publish(self, item):
        with self.lock:
            self.latest, self.received, self.error = item, time.monotonic(), ''

    def read(self):
        with self.lock:
            if self.latest is None or time.monotonic() - self.received > self.max_age:
                raise RuntimeError(self.error or 'Přenos senzoru je zastaralý.')
            return self.latest

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=self.timeout + .3)


class TelemetryStream(LatestStream):
    def consume(self):
        with urllib.request.urlopen(self.url + '/events', timeout=self.timeout) as response:
            lines = []
            while not self.stop.is_set():
                line = response.readline()
                if not line:
                    raise ConnectionError('SSE spojení ukončeno.')
                line = line.decode().rstrip('\r\n')
                if line.startswith('data:'):
                    lines.append(line[5:].lstrip())
                elif not line and lines:
                    state = decode_packet(json.loads('\n'.join(lines)))
                    state.check_age(self.max_age)
                    self.publish(state)
                    lines = []

    def read(self):
        state = super().read()
        state.check_age(self.max_age)
        return state


class CameraStream(LatestStream):
    def enable(self):
        request_json(self.url, '/api/streams', {'d455_camera': True}, self.timeout)

    def consume(self):
        request = urllib.request.Request(self.url + f'/camera/d455.jpg?t={time.time_ns()}',
                                         headers={'Cache-Control': 'no-cache'})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            frame = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError('D455 neposkytuje dekódovatelný obraz; zapni stream kamery.')
        # Time of receipt only: the endpoint provides no verified exposure timestamp.
        self.publish((frame, time.monotonic()))
        self.stop.wait(.01)

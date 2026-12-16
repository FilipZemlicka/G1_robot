"""Small Python interface for neural policies and trajectory players.

This module has no third-party dependencies. Joint targets are radians and
velocity inputs are normalized to [-1, 1].
"""
from __future__ import annotations

import json
import math
import threading
import urllib.error
import urllib.request


WAIST_LIMITS = {
    "waist_yaw": (-2.618, 2.618),
    "waist_roll": (-0.52, 0.52),
    "waist_pitch": (-0.52, 0.52),
}


class ExternalControl:
    mode = ""

    def __init__(
        self,
        server_url: str = "http://localhost:8080/",
        *,
        self_collision: bool = True,
        heartbeat_period_s: float = 0.25,
    ):
        self.server_url = server_url.rstrip("/")
        self.self_collision = self_collision
        self.heartbeat_period_s = heartbeat_period_s
        self.session_id: str | None = None
        self._waist_ready_session: str | None = None
        self.stop_event = threading.Event()
        self.heartbeat_thread: threading.Thread | None = None

    def _request(self, path: str, value: dict) -> dict:
        request = urllib.request.Request(
            self.server_url + path,
            data=json.dumps(value).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=3.0) as response:
                result = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            try:
                result = json.loads(exc.read().decode("utf-8"))
                detail = result.get("error", str(result))
            except Exception:
                detail = exc.reason or "request rejected"
            raise RuntimeError(
                f"{path}: server returned HTTP {exc.code}: {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"{path}: cannot reach {self.server_url}: {exc.reason}"
            ) from exc
        if not result.get("ok", True):
            raise RuntimeError(
                f"{path}: {result.get('error', 'external control failed')}"
            )
        return result

    def start(self):
        result = self._request(
            "/api/external-control/enable",
            {"mode": self.mode, "self_collision": self.self_collision},
        )
        self.session_id = result["session_id"]
        self.stop_event.clear()
        self.heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, daemon=True
        )
        self.heartbeat_thread.start()
        return self

    def _heartbeat_loop(self):
        while not self.stop_event.wait(self.heartbeat_period_s):
            try:
                self._request(
                    "/api/external-control/heartbeat",
                    {"session_id": self.session_id},
                )
            except Exception:
                self.stop_event.set()

    def set_arms(self, targets: dict[str, float]) -> dict:
        return self.step(arms=targets)

    def set_waist(self, targets: dict[str, float]) -> dict:
        """Set absolute waist targets [rad] using the updated PC/NX servers."""
        return self.step(waist=targets)

    def get_robot_state(self) -> dict:
        """Read the latest state reported by the NX command receiver."""
        if not self.session_id:
            raise RuntimeError("call start() before reading robot state")
        result = self._request(
            "/api/external-control/robot-state",
            {"session_id": self.session_id},
        )
        return result.get("state", {})

    def get_arm_positions(self) -> dict[str, float]:
        """Return the latest measured positions of all arm joints in radians."""
        state = self.get_robot_state()
        positions = state.get("arm_raw", {}).get("actual_q", {})
        if not positions:
            raise RuntimeError("NX receiver has not reported arm positions yet")
        return {str(name): float(value) for name, value in positions.items()}

    def get_waist_positions(self) -> dict[str, float]:
        """Return measured waist angles, never the captured hold/target pose."""
        positions = self.get_robot_state().get("arm_raw", {}).get("waist_actual_q", {})
        if not all(name in positions for name in WAIST_LIMITS):
            raise RuntimeError("NX receiver has not reported waist_actual_q; use the updated receiver")
        result = {name: float(positions[name]) for name in WAIST_LIMITS}
        if not all(math.isfinite(value) for value in result.values()):
            raise RuntimeError("NX receiver reported non-finite waist positions")
        return result

    def step(
        self,
        *,
        arms: dict[str, float] | None = None,
        waist: dict[str, float] | None = None,
        velocity: dict[str, float] | None = None,
    ) -> dict:
        if not self.session_id:
            raise RuntimeError("call start() before sending commands")
        body = {"session_id": self.session_id}
        if arms is not None:
            body["arms"] = arms
        if waist is not None:
            if not isinstance(waist, dict):
                raise ValueError("waist must be a dictionary of joint targets in radians")
            targets = {}
            for name, value in waist.items():
                if name not in WAIST_LIMITS:
                    raise ValueError(f"unknown waist joint: {name}")
                value = float(value)
                low, high = WAIST_LIMITS[name]
                if not math.isfinite(value) or not low <= value <= high:
                    raise ValueError(f"unsafe waist target {name}={value}")
                if arms is not None and name in arms:
                    raise ValueError(f"duplicate joint in arms and waist: {name}")
                targets[name] = value
            if targets and self._waist_ready_session != self.session_id:
                status = self._request("/api/external-control/robot-state", {"session_id": self.session_id})
                if not status.get("waist_targets_api"):
                    raise RuntimeError("Restart the updated PC server; its waist API is unavailable")
                if not status.get("waist_targets_supported"):
                    raise RuntimeError("NX receiver lacks waist targets; deploy the updated receiver")
                self._waist_ready_session = self.session_id
            body["waist"] = targets
        if velocity is not None:
            body["velocity"] = velocity
        return self._request("/api/external-control/command", body)

    def set_self_collision(self, enabled: bool) -> dict:
        self.self_collision = bool(enabled)
        return self._request(
            "/api/external-control/configure",
            {
                "session_id": self.session_id,
                "self_collision": self.self_collision,
            },
        )

    def close(self):
        self.stop_event.set()
        if self.session_id:
            try:
                self._request(
                    "/api/external-control/disable",
                    {"session_id": self.session_id},
                )
            finally:
                self.session_id = None
        if self.heartbeat_thread:
            self.heartbeat_thread.join(timeout=1.0)

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()


class LockedStandingArms(ExternalControl):
    mode = "locked_arms"


class BalancedStandingArms(ExternalControl):
    mode = "balanced_arms"


class WalkingArms(ExternalControl):
    mode = "walking_arms"

    def set_velocity(self, x: float = 0, y: float = 0, yaw: float = 0):
        return self.step(velocity={"x": x, "y": y, "yaw": yaw})

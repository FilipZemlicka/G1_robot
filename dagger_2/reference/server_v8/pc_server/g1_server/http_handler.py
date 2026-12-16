"""HTTP API, static files and server-sent events."""
from __future__ import annotations
import json
import queue
import struct
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler
from urllib.parse import urlparse
from .constants import ROBOT_ACTIONS
from .state import (
    CLIENTS,
    CLIENTS_LOCK,
    FRAME_CONDITION,
    LATEST,
    LATEST_LOCK,
    WEB_ROOT,
)
from .stream_control import send_control

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_ROOT), **kwargs)

    def do_GET(self):
        path = urlparse(self.path).path

        if path == "/events":
            return self.events()

        if path == "/api/streams":
            with LATEST_LOCK:
                body = json.dumps(LATEST["streams"]).encode()
            return self.send_bytes(body, "application/json", no_cache=True)

        if path == "/api/robot-command":
            if self.server.app_context.robot_client is None:
                reply = {"ok": False, "error": "command client is disabled"}
            else:
                reply = self.server.app_context.robot_client.send("status")
            return self.send_json(reply)

        if path == "/api/arm-ik/status":
            if self.server.app_context.ik_solver is None:
                return self.send_json({"available": False, "error": "IK solver is disabled"})
            return self.send_json(self.server.app_context.ik_solver.status())

        if path == "/api/arm-ik/current":
            if self.server.app_context.ik_solver is None:
                return self.send_json({"ok": False, "error": "IK solver is disabled"})
            try:
                return self.send_json({
                    "ok": True,
                    "left": self.server.app_context.ik_solver.current_pose("left"),
                    "right": self.server.app_context.ik_solver.current_pose("right"),
                    "status": self.server.app_context.ik_solver.status(),
                })
            except Exception as exc:
                return self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

        if path == "/api/arm-collision/status":
            if self.server.app_context.collision_guard is None:
                return self.send_json({"available": False, "error": "collision guard is disabled"})
            return self.send_json(self.server.app_context.collision_guard.status())

        if path == "/api/external-control/status":
            return self.send_json(
                self.server.app_context.external_control.status()
            )

        if path == "/camera/d455.mjpg":
            return self.d455_mjpeg()

        camera_paths = {
            "/camera.jpg": "camera",
            "/camera/d455.jpg": "d455_camera",
        }
        if path in camera_paths:
            with LATEST_LOCK:
                item = LATEST[camera_paths[path]]
            if not item:
                return self.send_error(HTTPStatus.NOT_FOUND)
            return self.send_bytes(
                item[1],
                "image/jpeg",
                no_cache=True,
            )

        if path in (
            "/pointcloud/lidar.bin",
            "/pointcloud/rgbd.bin",
        ):
            source = "lidar" if "lidar" in path else "rgbd"
            with LATEST_LOCK:
                item = LATEST[source]
            if not item:
                return self.send_error(HTTPStatus.NOT_FOUND)

            header, xyz = item
            meta = json.dumps(
                {
                    "count": header.get("count", len(xyz) // 12),
                    "frame_id": header.get("frame_id", ""),
                    "time_unix": header.get("time_unix"),
                },
                separators=(",", ":"),
            ).encode()
            body = struct.pack("!I", len(meta)) + meta + xyz
            return self.send_bytes(
                body,
                "application/octet-stream",
                no_cache=True,
            )

        if path == "/":
            self.path = "/index.html"

        return super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > 16384:
                raise ValueError("request body is too large")
            request = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(request, dict):
                raise ValueError("JSON request must be an object")

            if path == "/api/streams":
                streams = {
                    key: bool(request[key])
                    for key in ("lidar", "rgbd", "camera", "d455_camera")
                    if key in request
                }
                return self.send_json(send_control(streams, self.server.app_context.control_targets))

            if path.startswith("/api/external-control/"):
                external = self.server.app_context.external_control
                operation = path.rsplit("/", 1)[-1]
                if operation == "enable":
                    reply = external.enable(
                        str(request.get("mode", "")),
                        bool(request.get("self_collision", True)),
                    )
                elif operation == "disable":
                    reply = external.disable(str(request.get("session_id", "")))
                elif operation == "heartbeat":
                    reply = external.heartbeat(str(request.get("session_id", "")))
                elif operation == "robot-state":
                    reply = external.robot_state(str(request.get("session_id", "")))
                elif operation == "configure":
                    if "self_collision" not in request:
                        raise ValueError("self_collision is required")
                    reply = external.configure(
                        str(request.get("session_id", "")),
                        self_collision=bool(request["self_collision"]),
                    )
                elif operation == "command":
                    reply = external.command(
                        str(request.get("session_id", "")),
                        arms=request.get("arms"),
                        waist=request.get("waist"),
                        velocity=request.get("velocity"),
                    )
                else:
                    return self.send_error(HTTPStatus.NOT_FOUND)
                return self.send_json({"ok": True, **reply})

            if path == "/api/arm-collision/check":
                if self.server.app_context.ik_solver is None:
                    return self.send_json({"ok": False, "error": "IK model is disabled"})
                targets = request.get("targets", {})
                if not isinstance(targets, dict):
                    raise ValueError("targets must be an object")
                safe_targets, collision = self.server.app_context.ik_solver.collision_filter_targets(
                    targets, preview=True
                )
                return self.send_json({
                    "ok": bool(collision.get("accepted", True)),
                    "targets": safe_targets,
                    "collision": collision,
                })

            if path == "/api/arm-ik/preview":
                if self.server.app_context.ik_solver is None:
                    return self.send_json({"ok": False, "error": "IK solver is disabled"})
                side = str(request.get("side", ""))
                target = request.get("target", {})
                if not isinstance(target, dict):
                    raise ValueError("target must be an object")
                result = self.server.app_context.ik_solver.solve(
                    side, target, bool(request.get("position_only", False))
                )
                return self.send_json({
                    "ok": result.ok,
                    "side": side,
                    "targets": result.targets,
                    "position_error_m": result.position_error_m,
                    "rotation_error_rad": result.rotation_error_rad,
                    "iterations": result.iterations,
                    "achieved_pose": result.achieved_pose,
                    "error": result.message,
                    "collision": result.collision,
                    "collision_limited": result.collision_limited,
                })

            if path == "/api/robot-command":
                if self.server.app_context.robot_client is None:
                    return self.send_json(
                        {
                            "ok": False,
                            "error": "robot command client is disabled",
                        }
                    )

                action = str(request.get("action", ""))
                if action not in ROBOT_ACTIONS:
                    raise ValueError(f"unsupported action: {action}")

                external = self.server.app_context.external_control
                if external.status().get("enabled"):
                    emergency_actions = {
                        "stop", "damp", "disarm", "walk_disable",
                        "arm_raw_disable",
                    }
                    if action not in emergency_actions:
                        return self.send_json({
                            "ok": False,
                            "accepted": False,
                            "error": (
                                "robot is owned by an external control session; "
                                "disable it first"
                            ),
                        })
                    # Emergency controls always take precedence and revoke the
                    # lease before forwarding the requested safety command.
                    external.disable()

                command_args = request.get("args", {})
                if not isinstance(command_args, dict):
                    raise ValueError("args must be an object")

                collision_report = None
                if action == "arm_raw_set_targets":
                    if self.server.app_context.ik_solver is None:
                        raise RuntimeError("IK model is required for collision filtering")
                    raw_targets = command_args.get("targets", {})
                    if not isinstance(raw_targets, dict):
                        raise ValueError("targets must be an object")
                    safe_targets, collision_report = self.server.app_context.ik_solver.collision_filter_targets(raw_targets)
                    if collision_report.get("available") and not collision_report.get("accepted", True):
                        return self.send_json({
                            "ok": False,
                            "accepted": False,
                            "error": collision_report.get("message", "self-collision blocked"),
                            "collision": collision_report,
                            "safe_targets": safe_targets,
                        })
                    command_args = dict(command_args)
                    command_args["targets"] = safe_targets

                reply = self.server.app_context.robot_client.send(action, command_args)
                if collision_report is not None:
                    reply["collision"] = collision_report
                    reply["safe_targets"] = command_args.get("targets", {})
                return self.send_json(reply)

            return self.send_error(HTTPStatus.NOT_FOUND)

        except Exception as exc:
            return self.send_json(
                {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                status=HTTPStatus.BAD_REQUEST,
            )

    def send_json(
        self,
        value: dict,
        status: HTTPStatus = HTTPStatus.OK,
    ):
        body = json.dumps(
            value,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return self.send_bytes(
            body,
            "application/json",
            no_cache=True,
            status=status,
        )

    def send_bytes(
        self,
        body: bytes,
        content_type: str,
        no_cache: bool = False,
        status: HTTPStatus = HTTPStatus.OK,
    ):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if no_cache:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def events(self):
        client = queue.Queue(maxsize=1)
        with CLIENTS_LOCK:
            CLIENTS.add(client)

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        try:
            while True:
                try:
                    message = client.get(timeout=10)
                    data = f"data: {message}\n\n".encode()
                except queue.Empty:
                    data = b": keep-alive\n\n"
                self.wfile.write(data)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with CLIENTS_LOCK:
                CLIENTS.discard(client)

    def d455_mjpeg(self):
        """Keep one HTTP response open and push every newly received JPEG."""
        boundary = b"d455frame"
        self.send_response(HTTPStatus.OK)
        self.send_header(
            "Content-Type",
            f"multipart/x-mixed-replace; boundary={boundary.decode()}",
        )
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Connection", "close")
        self.end_headers()

        last_frame_id = None
        try:
            while True:
                with FRAME_CONDITION:
                    FRAME_CONDITION.wait_for(
                        lambda: (
                            not LATEST["streams"]["d455_camera"]
                            or (
                                LATEST["d455_camera"] is not None
                                and LATEST["d455_camera"][0].get("frame_id")
                                != last_frame_id
                            )
                        ),
                        timeout=5.0,
                    )
                    if not LATEST["streams"]["d455_camera"]:
                        return
                    item = LATEST["d455_camera"]
                    if item is None:
                        continue
                    header, jpeg = item
                    frame_id = header.get("frame_id")
                    if frame_id == last_frame_id:
                        continue
                    last_frame_id = frame_id

                part_header = (
                    b"--" + boundary + b"\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                )
                self.wfile.write(part_header)
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def log_message(self, fmt, *args):
        if urlparse(self.path).path not in ("/events", "/camera/d455.mjpg"):
            super().log_message(fmt, *args)

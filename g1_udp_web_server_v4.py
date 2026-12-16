#!/usr/bin/env python3
"""G1 web server with telemetry, on-demand point clouds and RGB camera."""

from __future__ import annotations

import argparse
import json
import queue
import socket
import struct
import threading
import time
import zlib
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
CLIENTS: set[queue.Queue] = set()
CLIENTS_LOCK = threading.Lock()
LATEST = {
    "camera": None,
    "lidar": None,
    "rgbd": None,
    "streams": {"lidar": False, "rgbd": False, "camera": False},
}
LATEST_LOCK = threading.Lock()
CONTROL_TARGETS = {"lidar": ("192.168.124.102", 5007), "realsense": ("192.168.124.102", 5008)}


def recv_exact(sock: socket.socket, count: int) -> bytes:
    chunks = []
    remaining = count
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("connection closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def telemetry_loop(ip: str, port: int, stop: threading.Event) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((ip, port))
    sock.settimeout(0.5)
    print(f"TELEMETRY UDP: {ip}:{port}")
    while not stop.is_set():
        try:
            raw, address = sock.recvfrom(65535)
        except socket.timeout:
            continue
        try:
            packet = json.loads(raw.decode())
            if not str(packet.get("schema", "")).startswith("g1_"):
                continue
            packet["_web"] = {"received_at": time.time(), "source": address[0]}
            message = json.dumps(packet, separators=(",", ":"), allow_nan=False)
        except Exception as exc:
            print(f"Bad telemetry packet: {exc}")
            continue
        with CLIENTS_LOCK:
            clients = list(CLIENTS)
        for client in clients:
            try:
                if client.full():
                    client.get_nowait()
                client.put_nowait(message)
            except queue.Empty:
                pass


def media_client(conn: socket.socket, address) -> None:
    print(f"MEDIA connected: {address[0]}")
    try:
        while True:
            header_len = struct.unpack("!I", recv_exact(conn, 4))[0]
            if header_len > 65536:
                raise ValueError("header too large")
            header = json.loads(recv_exact(conn, header_len).decode())
            payload_len = struct.unpack("!I", recv_exact(conn, 4))[0]
            if payload_len > 50_000_000:
                raise ValueError("payload too large")
            payload = recv_exact(conn, payload_len)

            kind = header.get("kind")
            source = header.get("source")
            with LATEST_LOCK:
                if kind == "camera":
                    LATEST["camera"] = (header, payload)
                elif kind == "pointcloud" and source in ("lidar", "rgbd"):
                    if header.get("encoding") != "xyz_f32_zlib":
                        continue
                    decoded = zlib.decompress(payload)
                    LATEST[source] = (header, decoded)
    except Exception as exc:
        print(f"MEDIA disconnected: {address[0]}: {exc}")
    finally:
        conn.close()


def media_server(ip: str, port: int, stop: threading.Event) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((ip, port))
    sock.listen(2)
    sock.settimeout(0.5)
    print(f"MEDIA TCP: {ip}:{port}")
    while not stop.is_set():
        try:
            conn, addr = sock.accept()
        except socket.timeout:
            continue
        threading.Thread(target=media_client, args=(conn, addr), daemon=True).start()


def _send_one(target, streams):
    message = {"schema":"g1_stream_control_v1","streams":streams,"time_unix":time.time()}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(1.0)
    try:
        sock.sendto(json.dumps(message).encode(), target)
        raw, _ = sock.recvfrom(4096)
        return json.loads(raw.decode()), None
    except socket.timeout:
        return None, f"sender {target[0]}:{target[1]} did not acknowledge"
    finally:
        sock.close()

def send_control(streams: dict) -> dict:
    merged = {}
    errors = []
    if "lidar" in streams:
        reply, err = _send_one(CONTROL_TARGETS["lidar"], {"lidar": streams["lidar"]})
        merged.update((reply or {}).get("streams", {"lidar": streams["lidar"]}))
        if err: errors.append(err)
    rs = {k: streams[k] for k in ("rgbd","camera") if k in streams}
    if rs:
        reply, err = _send_one(CONTROL_TARGETS["realsense"], rs)
        merged.update((reply or {}).get("streams", rs))
        if err: errors.append(err)
    with LATEST_LOCK:
        LATEST["streams"].update(merged)
        if streams.get("lidar") is False: LATEST["lidar"] = None
        if streams.get("rgbd") is False: LATEST["rgbd"] = None
        if streams.get("camera") is False: LATEST["camera"] = None
        current = dict(LATEST["streams"])
    out = {"ok": not errors, "streams": current}
    if errors: out["error"] = "; ".join(errors)
    return out


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/events":
            return self.events()
        if path == "/api/streams":
            with LATEST_LOCK:
                body = json.dumps(LATEST["streams"]).encode()
            return self.send_bytes(body, "application/json")
        if path == "/camera.jpg":
            with LATEST_LOCK:
                item = LATEST["camera"]
            if not item:
                return self.send_error(HTTPStatus.NOT_FOUND)
            return self.send_bytes(item[1], "image/jpeg", no_cache=True)
        if path in ("/pointcloud/lidar.bin", "/pointcloud/rgbd.bin"):
            source = "lidar" if "lidar" in path else "rgbd"
            with LATEST_LOCK:
                item = LATEST[source]
            if not item:
                return self.send_error(HTTPStatus.NOT_FOUND)
            header, xyz = item
            meta = json.dumps({
                "count": header.get("count", len(xyz) // 12),
                "frame_id": header.get("frame_id", ""),
                "time_unix": header.get("time_unix"),
            }, separators=(",", ":")).encode()
            body = struct.pack("!I", len(meta)) + meta + xyz
            return self.send_bytes(body, "application/octet-stream", no_cache=True)
        if path == "/":
            self.path = "/g1_viewer_streams.html"
        return super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path != "/api/streams":
            return self.send_error(HTTPStatus.NOT_FOUND)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(length).decode())
            streams = {
                key: bool(request[key])
                for key in ("lidar", "rgbd", "camera")
                if key in request
            }
            reply = send_control(streams)
            self.send_bytes(json.dumps(reply).encode(), "application/json")
        except Exception as exc:
            self.send_error(HTTPStatus.BAD_REQUEST, str(exc))

    def send_bytes(self, body: bytes, content_type: str, no_cache: bool = False):
        self.send_response(HTTPStatus.OK)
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

    def log_message(self, fmt, *args):
        if urlparse(self.path).path != "/events":
            super().log_message(fmt, *args)


def main():
    global CONTROL_TARGETS
    p = argparse.ArgumentParser()
    p.add_argument("--listen-ip", default="0.0.0.0")
    p.add_argument("--telemetry-port", type=int, default=5005)
    p.add_argument("--media-port", type=int, default=5006)
    p.add_argument("--web-ip", default="0.0.0.0")
    p.add_argument("--web-port", type=int, default=8080)
    p.add_argument("--nx-ip", default="192.168.124.102")
    p.add_argument("--lidar-control-port", type=int, default=5007)
    p.add_argument("--realsense-control-port", type=int, default=5008)
    args = p.parse_args()
    CONTROL_TARGETS = {"lidar": (args.nx_ip, args.lidar_control_port), "realsense": (args.nx_ip, args.realsense_control_port)}

    stop = threading.Event()
    threading.Thread(target=telemetry_loop,
                     args=(args.listen_ip, args.telemetry_port, stop), daemon=True).start()
    threading.Thread(target=media_server,
                     args=(args.listen_ip, args.media_port, stop), daemon=True).start()

    server = ThreadingHTTPServer((args.web_ip, args.web_port), Handler)
    print(f"WEB: http://localhost:{args.web_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.shutdown()


if __name__ == "__main__":
    main()

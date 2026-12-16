"""UDP telemetry ingestion and SSE fan-out."""
from __future__ import annotations
import json
import queue
import socket
import threading
import time
from .state import CLIENTS, CLIENTS_LOCK, LATEST_LOCK, LATEST_ROBOT_STATE

def telemetry_loop(ip: str, port: int, stop: threading.Event) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((ip, port))
    sock.settimeout(0.5)
    print(f"TELEMETRY UDP: {ip}:{port}")
    try:
        while not stop.is_set():
            try:
                raw, address = sock.recvfrom(65535)
            except socket.timeout:
                continue
            try:
                packet = json.loads(raw.decode())
                if not str(packet.get("schema", "")).startswith("g1_"):
                    continue
                packet["_web"] = {
                    "received_at": time.time(),
                    "source": address[0],
                }
                motor_values = {}
                for motor in packet.get("motors", []):
                    try:
                        motor_values[int(motor["i"])] = float(motor["q"])
                    except (KeyError, TypeError, ValueError):
                        continue
                if motor_values:
                    with LATEST_LOCK:
                        LATEST_ROBOT_STATE["motor_q"] = motor_values
                        LATEST_ROBOT_STATE["received_monotonic"] = time.monotonic()
                message = json.dumps(
                    packet,
                    separators=(",", ":"),
                    allow_nan=False,
                )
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
    finally:
        sock.close()


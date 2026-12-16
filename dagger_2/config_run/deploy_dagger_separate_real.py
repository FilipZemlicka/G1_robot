#!/usr/bin/env python3
"""Run a chairman_separate DAgger student on G1 through server_v8.

Default: inference from real D455 and read-only motor telemetry, no control
session. --enable-robot enables arms; --enable-walking also enables policy
walking commands. --enable-waist enables targets on the updated NX receiver.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import copy
import importlib
import inspect
import json
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from config_run.dagger_vp.deployment import (
    JointMapping, VirtualFingers, export_layout, is_finger, joint_input,
    limited_targets, load_layout, walking_velocity,
)
from config_run.dagger_vp.server_v8 import ServerTelemetry, request_json, velocity_maxima, require_waist_receiver
from config_run.deploy_dagger_real_camera_sim import ServerCamera, load_student, policy_image


class WalkingArmsAdapter:
    """Actual WalkingArms lifecycle with bounded HTTP and a policy watchdog."""

    def __init__(self, args):
        if args.client_dir:
            sys.path.insert(0, str(args.client_dir.resolve()))
        try:
            base_client = importlib.import_module("external_control_client").WalkingArms
        except ImportError as exc:
            raise RuntimeError("Pass --client-dir pointing to server_v8/pc_server") from exc
        self.args = args
        self.started = False
        self.deadline = None
        self.failure = ""
        self.lock = threading.Lock()
        owner = self

        class PolicyWalkingArms(base_client):
            def _request(self, path, value):
                timeout = args.camera_startup_timeout if path.endswith("/enable") else args.command_timeout
                return request_json(self.server_url, path, body=value, timeout=timeout)

            def _heartbeat_loop(self):
                while not self.stop_event.wait(min(0.1, args.max_data_age / 4)):
                    with owner.lock:
                        expired = owner.deadline is not None and time.monotonic() > owner.deadline
                    if expired:
                        owner.failure = "Policy stopped updating; releasing external session"
                        self.stop_event.set()
                        try:
                            self._request("/api/external-control/disable", {"session_id": self.session_id})
                            self.session_id = None
                        except Exception as exc:
                            owner.failure += f"; release failed: {exc}"
                        return
                    try:
                        self._request("/api/external-control/heartbeat", {"session_id": self.session_id})
                    except Exception as exc:
                        owner.failure = f"External-control heartbeat failed: {exc}"
                        self.stop_event.set()
                        return

        self.client = PolicyWalkingArms(args.server_url, self_collision=args.self_collision)
        if args.waist_route == "keyword" and "waist" not in inspect.signature(self.client.step).parameters:
            raise RuntimeError("Update server_v8/pc_server/external_control_client.py to support step(waist=...)")

    def start(self):
        self.started = True
        self.client.start()
        self.policy_updated()

    def policy_updated(self):
        with self.lock:
            self.deadline = time.monotonic() + self.args.max_data_age

    def send(self, arms, waist, velocity):
        if self.failure or self.client.stop_event.is_set():
            raise RuntimeError(self.failure or "External-control session stopped")
        kwargs = {"arms": dict(arms), "velocity": velocity}
        if waist:
            if self.args.waist_route == "arms":
                kwargs["arms"].update(waist)
            elif self.args.waist_route == "keyword":
                kwargs["waist"] = waist
            else:
                raise ValueError("Waist targets supplied while waist control is disabled")
        reply = self.client.step(**kwargs)
        if self.failure or self.client.stop_event.is_set():
            raise RuntimeError(self.failure or "External-control session stopped")
        self.policy_updated()
        return reply

    def close(self):
        if not self.started:
            return
        self.started = False
        if self.client.session_id:
            try:
                self.client.step(velocity={"x": 0., "y": 0., "yaw": 0.})
            except Exception as exc:
                print(f"Could not send zero velocity: {exc}", file=sys.stderr)
        self.client.close()


class FileTelemetry:
    """Offline joint measurements, never used for live robot control."""

    def __init__(self, path):
        self.path = path

    def read_positions(self):
        return json.loads(self.path.read_text(encoding="utf-8"))


def telemetry_positions(payload, max_age):
    if not isinstance(payload, dict):
        raise ValueError("Telemetry must be a joint dictionary or a positions envelope")
    if "positions" in payload:
        if "timestamp_unix_s" in payload:
            age = time.time() - float(payload["timestamp_unix_s"])
            if not np.isfinite(age) or not -max_age <= age <= max_age:
                raise RuntimeError(f"Stale lowstate or NX/PC clocks disagree: age={age:.3f}s")
        payload = payload["positions"]
    if not isinstance(payload, dict):
        raise ValueError("Telemetry positions must be a dictionary")
    return payload


def export_from_training(args):
    sys.path.insert(0, str(REPO_ROOT / "config_run"))
    from config_run.main_separate import build_env
    config = yaml.safe_load(args.training_config.read_text(encoding="utf-8"))
    sim_config = copy.deepcopy(config)
    sim_config.update(num_envs=1, headless=True, cameras={}, force=False,
                      reset_to_stage0=True, use_snapshot_curriculum=False, snapshot_save_probability=0.)
    base, env = build_env(sim_config)
    try:
        env.reset()
        layout = export_layout(args.export_layout, config, base, env)
    finally:
        env.close()
    print(f"Exported {args.export_layout}; policy period={layout['policy_period_s']:.4f}s")


def run(args, layout, student, device, adapter=None, telemetry=None):
    mapping = JointMapping(yaml.safe_load(args.joint_map.read_text()) if args.joint_map else {})
    virtual = VirtualFingers(layout, speed=args.finger_speed)
    names = layout["action_names"]
    arm_names = [n for n in names[:-3] if not is_finger(n) and not n.startswith("waist_")]
    waist_names = [n for n in names[:-3] if n.startswith("waist_")] if args.waist_route != "disabled" else []
    controlled = arm_names + waist_names
    mapping.targets({name: 0. for name in controlled})
    period = 1 / args.hz if args.hz else layout["policy_period_s"]
    with ExitStack() as cleanup:
        if telemetry is None:
            telemetry = FileTelemetry(args.telemetry_json) if args.telemetry_json else ServerTelemetry(
                args.server_url, args.camera_startup_timeout, args.max_data_age)
        if isinstance(telemetry, ServerTelemetry):
            cleanup.callback(telemetry.close)
            telemetry.start()
        if adapter is not None:
            cleanup.callback(adapter.close)
        capture = ServerCamera(args.server_url, args.camera_timeout)
        cleanup.callback(capture.release)
        if args.enable_camera_stream:
            capture.enable()
        deadline = time.monotonic() + args.camera_startup_timeout
        while True:
            ok, frame = capture.read()
            if ok and frame is not None:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("No D455 image received before startup timeout")
            time.sleep(0.1)
        positions = telemetry_positions(telemetry.read_positions(), args.max_data_age)
        joints = torch.from_numpy(joint_input(layout, mapping, positions, virtual)).to(device)
        _, image = policy_image(frame, layout["image"]["width"], layout["image"]["height"], device)
        # Warm up the network and check its output before enabling the robot.
        with torch.inference_mode():
            initial = student(image, joints)
        if tuple(initial.shape) != (1, len(names)) or not torch.isfinite(initial).all():
            raise ValueError("Invalid student output during preflight")
        maxima = args.velocity_max
        if args.enable_walking or args.enable_robot:
            state = request_json(args.server_url, "/api/robot-command", timeout=args.command_timeout)["state"]
            if args.enable_robot and state.get("current_fsm") != 501:
                raise RuntimeError("WalkingArms requires robot prepared in Regular FSM 501")
            if args.enable_robot and waist_names:
                require_waist_receiver(state)
                api = request_json(args.server_url, "/api/external-control/status", timeout=args.command_timeout)
                if api.get("waist_targets_api") is not True:
                    raise RuntimeError("Restart the updated PC server before enabling waist targets")
            if args.enable_walking:
                actual_maxima = velocity_maxima(state)
                if maxima is not None and not np.allclose(maxima, actual_maxima):
                    raise ValueError(f"--velocity-max disagrees with active server limits {actual_maxima}")
                maxima = actual_maxima
        # Refresh after potentially slow warmup; start the target ramp at real pose.
        positions = telemetry_positions(telemetry.read_positions(), args.max_data_age)
        previous = {n: mapping.measured(positions, n) for n in controlled}
        for name, value in previous.items():
            low, high = layout["joint_limits"][name]
            if not low <= value <= high:
                raise ValueError(f"Initial {name}={value} is outside deployment limits [{low}, {high}]")
        if args.enable_robot:
            if adapter is None:
                raise ValueError("Live execution requires a WalkingArms adapter")
            adapter.start()
        if args.show_input:
            cleanup.callback(cv2.destroyAllWindows)
        print(f"{'LIVE' if args.enable_robot else 'DRY RUN'}; policy={1/period:g}Hz; training={1/layout['policy_period_s']:g}Hz")
        print(f"Arms=14; policy waist={bool(waist_names)}; policy walking={args.enable_walking}")
        if args.enable_walking:
            print(f"Active server velocity maxima [m/s,m/s,rad/s]={maxima}")
        started = previous_time = previous_command_time = time.monotonic()
        step = 0
        while args.duration == 0 or time.monotonic() - started < args.duration:
            tick = time.monotonic()
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError("D455 image unavailable")
            source_payload = telemetry.read_positions()
            positions = telemetry_positions(source_payload, args.max_data_age)
            preview, image = policy_image(frame, layout["image"]["width"], layout["image"]["height"], device)
            now = time.monotonic()
            dt = now - previous_time
            if dt > args.max_data_age:
                raise RuntimeError("Control update delayed; stopping")
            virtual.advance(dt)
            joints = torch.from_numpy(joint_input(layout, mapping, positions, virtual)).to(device)
            with torch.inference_mode():
                action = student(image, joints).detach().cpu().numpy()
            if action.shape != (1, len(names)) or not np.isfinite(action).all():
                raise ValueError("Invalid student output")
            action = np.clip(action[0], layout["action_low"], layout["action_high"])
            outputs = dict(zip(names, action))
            for name in controlled:
                mapping.measured(positions, name)
            command_time = time.monotonic()
            if command_time - previous_command_time > args.max_data_age:
                raise RuntimeError("Control command interval exceeded maximum data age")
            targets = limited_targets(previous, {n: outputs[n] for n in arm_names},
                                      args.max_joint_speed, command_time - previous_command_time)
            targets.update(limited_targets(previous, {n: outputs[n] for n in waist_names},
                                           args.max_waist_speed, command_time - previous_command_time))
            arms = mapping.targets({n: targets[n] for n in arm_names})
            waist = mapping.targets({n: targets[n] for n in waist_names})
            velocity = walking_velocity(action, args.enable_walking, "normalized", maxima)
            # Do not send an action if its source state expired during inference.
            telemetry_positions(source_payload, args.max_data_age)
            if time.monotonic() - tick > args.max_data_age:
                raise RuntimeError("Inference/telemetry took too long; no command sent")
            if args.enable_robot:
                reply = adapter.send(arms, waist, velocity)
                if reply and reply.get("safe_targets"):
                    targets = {n: mapping.measured(reply["safe_targets"], n) for n in controlled}
            virtual.set_targets(outputs)
            previous, previous_time, previous_command_time = targets, now, command_time
            if step % args.print_every == 0:
                cycle = time.monotonic() - tick
                print(f"step={step} walk={velocity} arms={arms} waist={waist} cycle={cycle:.4f}s "
                      f"overrun={max(0., cycle-period):.4f}s", flush=True)
            if args.show_input:
                cv2.imshow("D455 policy input", preview)
                if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
                    break
            step += 1
            time.sleep(max(0., period - (time.monotonic() - tick)))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--layout", type=Path, help="Default: deployment_layout.json next to checkpoint")
    parser.add_argument("--export-layout", type=Path)
    parser.add_argument("--training-config", type=Path, default=REPO_ROOT / "config_run/configs/chairman_separate/train_dagger.yaml")
    parser.add_argument("--server-url", default="http://192.168.124.101:8080")
    parser.add_argument("--client-dir", type=Path, default=Path("/home/student/G1/server_v8/pc_server"))
    parser.add_argument("--telemetry-json", type=Path, help="Optional file instead of live SSE, dry run only")
    parser.add_argument("--joint-map", type=Path)
    parser.add_argument("--enable-waist", action="store_true", help="Enable the student's three waist targets using the updated PC/NX servers")
    parser.add_argument("--waist-route", choices=["disabled", "arms", "keyword"], default="disabled", help="Default disabled; --enable-waist selects the waist keyword")
    parser.add_argument("--enable-robot", action="store_true")
    parser.add_argument("--enable-walking", action="store_true")
    parser.add_argument("--velocity-max", type=float, nargs=3, help="Optional cross-check of active server limits; detected automatically")
    parser.add_argument("--max-joint-speed", type=float, default=0.5, help="Arm target rad/s; 0 disables the client limiter")
    parser.add_argument("--max-waist-speed", type=float, default=0.2, help="Waist target rad/s; 0 disables only the client waist limiter")
    parser.add_argument("--finger-speed", type=float, default=2., help="Virtual rad/s; 0 feeds back previous targets directly")
    parser.add_argument("--hz", type=float, help="Default: training rate (currently 100Hz)")
    parser.add_argument("--duration", type=float, default=0.)
    parser.add_argument("--camera-timeout", type=float, default=0.3)
    parser.add_argument("--command-timeout", type=float, default=0.5)
    parser.add_argument("--camera-startup-timeout", type=float, default=10.)
    parser.add_argument("--max-data-age", type=float, default=0.5)
    parser.add_argument("--enable-camera-stream", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--self-collision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--show-input", action="store_true")
    parser.add_argument("--print-every", type=int, default=100)
    args = parser.parse_args()
    if args.export_layout:
        return args
    if args.model is None:
        parser.error("--model is required unless exporting the layout")
    if args.telemetry_json and args.enable_robot:
        parser.error("Offline telemetry cannot be used to control the real robot")
    if args.enable_waist and args.waist_route == "disabled":
        args.waist_route = "keyword"
    positive = [args.camera_timeout, args.command_timeout, args.camera_startup_timeout,
                args.max_data_age, args.print_every] + ([] if args.hz is None else [args.hz])
    if any(not np.isfinite(x) or x <= 0 for x in positive):
        parser.error("Frequency, timeouts and print interval must be positive")
    if any(not np.isfinite(x) or x < 0 for x in (args.max_joint_speed, args.max_waist_speed, args.finger_speed, args.duration)):
        parser.error("Speeds and duration must be finite and nonnegative")
    if args.velocity_max is not None and (not np.isfinite(args.velocity_max).all() or min(args.velocity_max) <= 0):
        parser.error("Velocity maxima must be positive")
    return args


def main():
    args = parse_args()
    if args.export_layout:
        export_from_training(args)
        return
    layout = load_layout(args.layout or args.model.parent / "deployment_layout.json")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    student, actions, joints = load_student(args.model, device)
    if (actions, joints) != (len(layout["action_names"]), len(layout["input_joint_names"])):
        raise ValueError("Checkpoint dimensions differ from exported training layout")
    adapter = WalkingArmsAdapter(args) if args.enable_robot else None
    run(args, layout, student, device, adapter)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped by user.")

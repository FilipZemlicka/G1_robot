#!/usr/bin/env python3
"""Drive chairman_multi in Genesis with RGB from the real robot's camera.

Only camera HTTP requests are sent to the real robot. Joint observations and
action execution belong to the simulation. Run from the repository root.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from config_run.dagger_vp.student_net import VisionStudent


WALK_COMMANDS = ("walk_vx", "walk_vy", "walk_yaw_rate")


class ServerCamera:
    """Read the JPEG endpoint used by the real robot's web application."""

    def __init__(self, server_url, timeout, primary=False):
        self.server_url = server_url.rstrip("/")
        self.timeout = timeout
        self.stream_name = "camera" if primary else "d455_camera"
        self.frame_url = self.server_url + ("/camera.jpg" if primary else "/camera/d455.jpg")

    def enable(self):
        request = urllib.request.Request(
            self.server_url + "/api/streams",
            data=json.dumps({self.stream_name: True}).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            result = json.loads(response.read())
        if not result.get("ok"):
            raise RuntimeError(f"Camera stream could not be enabled: {result}")

    def read(self):
        request = urllib.request.Request(
            f"{self.frame_url}?policy_t={time.time_ns()}",
            headers={"Cache-Control": "no-cache"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = np.frombuffer(response.read(), dtype=np.uint8)
            frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        except (urllib.error.URLError, TimeoutError, cv2.error):
            return False, None
        return frame is not None, frame

    def release(self):
        # The web application may still need this shared stream.
        pass


def load_student(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "student_state_dict" in state:
        state = state["student_state_dict"]
    if not isinstance(state, dict):
        raise ValueError("Expected a VisionStudent state dictionary")
    actor_weight = state.get("actor.4.weight")
    joint_weight = state.get("joint_head.0.weight")
    if actor_weight is None or joint_weight is None:
        raise ValueError("Checkpoint must contain a dagger_vp.VisionStudent with vision and joint inputs")
    num_actions = int(actor_weight.shape[0])
    num_joints = int(joint_weight.shape[1])
    if num_joints <= 0 or num_actions != num_joints + 3:
        raise ValueError("chairman_multi requires joint targets followed by three walking commands")
    student = VisionStudent(num_actions=num_actions, num_joints=num_joints).to(device)
    student.load_state_dict(state, strict=True)
    return student.eval(), num_actions, num_joints


def policy_image(frame, width, height, device):
    resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    return resized, torch.from_numpy(chw).to(device=device, dtype=torch.float32)[None] / 255.0


def simulation_joints(observation, num_joints, device):
    """Preserve main_multi.py's DAgger training slice, including its ordering.

    The full PPO observation also contains task features. The vision student
    consumes only this joint slice plus RGB, not the full PPO observation.
    Do not replace this with upper_body_joint_names for an existing checkpoint.
    """
    observation = np.asarray(observation)
    if observation.ndim != 2 or observation.shape[0] != 1 or observation.shape[1] < num_joints + 3:
        raise ValueError(f"Cannot extract DAgger joints from observation shape {observation.shape}")
    joints = torch.as_tensor(observation[:, 3:num_joints + 3], device=device, dtype=torch.float32)
    if not torch.isfinite(joints).all():
        raise ValueError(f"Invalid simulated joint observations: {joints}")
    return joints


def validate_policy_space(env, num_actions, num_joints):
    if env.action_space.shape != (num_actions,) or len(env.upper_body_joint_names) != num_joints:
        raise ValueError(
            f"Checkpoint has {num_actions} actions/{num_joints} joint inputs; "
            f"chairman_multi expects {env.action_space.shape[0]} actions/"
            f"{len(env.upper_body_joint_names)} joint inputs. Use the matching training checkpoint."
        )
    if tuple(env.action_names) != tuple(env.upper_body_joint_names) + WALK_COMMANDS:
        raise ValueError("Unexpected chairman_multi action order")


def create_simulation(args):
    # Keep simulator dependencies out of camera/model utilities and --help.
    from metasim.cfg.scenario import ScenarioCfg
    from metasim.wrapper.gym_vec_env import MetaSimVecEnv
    from config_run.SB3_chairman_multi_env import StableBaseline3VecEnv

    scenario = ScenarioCfg(
        task="chairmanmulti", robots=["g1_with_hands"], sim="genesis",
        num_envs=1, headless=args.headless, cameras=[], force=False,
    )
    scenario.robots[0].fix_base_link = False
    scenario.task.decimation = args.decimation
    scenario.task.reset_to_stage0 = True
    scenario.task.use_snapshot_curriculum = False
    scenario.task.snapshot_save_probability = 0.0
    scenario.dagger = 2
    metasim_env = MetaSimVecEnv(scenario, task_name="chairmanmulti", num_envs=1, sim="genesis")
    try:
        env = StableBaseline3VecEnv(metasim_env)
    except BaseException:
        metasim_env.close()
        raise
    return metasim_env, env


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--server-url", default="http://192.168.124.101:8080")
    parser.add_argument("--camera", default="server", help="server, primary-server, OpenCV index or stream URL")
    parser.add_argument("--enable-camera-stream", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--camera-timeout", type=float, default=1.0)
    parser.add_argument("--camera-startup-timeout", type=float, default=10.0)
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=128)
    parser.add_argument("--hz", type=float, default=20.0, help="Maximum inference/step frequency in wall-clock time")
    parser.add_argument("--decimation", type=int, default=5, help="Simulator physics steps per action; match training")
    parser.add_argument("--duration", type=float, default=0.0, help="Seconds; 0 runs until interrupted")
    parser.add_argument("--headless", action="store_true", help="Disable the Genesis viewer")
    parser.add_argument("--show-input", action="store_true", help="Show the real RGB image supplied to the policy")
    parser.add_argument("--print-every", type=int, default=20)
    args = parser.parse_args()
    positive = (args.hz, args.camera_timeout, args.camera_startup_timeout,
                args.decimation, args.print_every)
    if any(not np.isfinite(value) or value <= 0 for value in positive):
        parser.error("Frequencies, timeouts, decimation and print interval must be positive")
    if args.image_width < 100 or args.image_height < 100:
        parser.error("This CNN requires image dimensions of at least 100 pixels; use the training resolution")
    if not np.isfinite(args.duration) or args.duration < 0:
        parser.error("--duration must be finite and nonnegative")
    return args


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    student, num_actions, num_joints = load_student(args.model, device)
    with ExitStack() as cleanup:
        if args.camera in ("server", "primary-server"):
            capture = ServerCamera(args.server_url, args.camera_timeout, args.camera == "primary-server")
            cleanup.callback(capture.release)
            if args.enable_camera_stream:
                capture.enable()
        else:
            source = int(args.camera) if args.camera.isdigit() else args.camera
            capture = cv2.VideoCapture(source)
            cleanup.callback(capture.release)
            if not capture.isOpened():
                raise RuntimeError(f"Could not open camera {args.camera!r}")

        deadline = time.monotonic() + args.camera_startup_timeout
        while True:
            ok, frame = capture.read()
            if ok and frame is not None:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("No camera image received within the startup timeout")
            time.sleep(0.1)

        metasim_env, env = create_simulation(args)
        cleanup.callback(env.close)
        if args.show_input:
            cleanup.callback(cv2.destroyAllWindows)
        validate_policy_space(env, num_actions, num_joints)
        observation = env.reset()
        print("Real RGB -> DAgger + simulated joints -> simulated G1 only", flush=True)
        print(f"Action order: {env.action_names}", flush=True)
        print(f"DAgger joint input: simulated observation[:, 3:{num_joints + 3}]", flush=True)
        started = time.monotonic()
        step = 0
        while args.duration == 0 or time.monotonic() - started < args.duration:
            loop_started = time.monotonic()
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError("Camera frame unavailable; stopping simulation control")
            preview, images = policy_image(frame, args.image_width, args.image_height, device)
            joints = simulation_joints(observation, num_joints, device)
            with torch.inference_mode():
                actions = student(images, joints).cpu().numpy()
            if actions.shape != (1, num_actions) or not np.isfinite(actions).all():
                raise ValueError(f"Invalid model actions: {actions}")
            actions = np.clip(actions, env.action_space.low, env.action_space.high)
            observation, rewards, dones, _ = env.step(actions)
            if np.any(dones):
                observation = env.reset()
            if step % args.print_every == 0:
                print(
                    f"step={step} upper={actions[0, :-3].round(3)} "
                    f"walk[vx,vy,yaw_rate]={actions[0, -3:].round(3)} "
                    f"reward={float(rewards[0]):.3f}", flush=True,
                )
            if args.show_input:
                cv2.imshow("Real RGB -> simulation (Q to quit)", preview)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
            step += 1
            time.sleep(max(0.0, 1.0 / args.hz - (time.monotonic() - loop_started)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped by user.")

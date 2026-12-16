#!/usr/bin/env python3
"""Run a trained DAgger vision student on the real G1 external-control wrapper.

The student was trained in simulation with image input plus joint positions and
outputs absolute joint targets in the same order as the simulated action space:
base joints first, then arm joints. The real wrapper accepts arm targets and,
optionally, normalized walking velocity commands.

This script is intentionally conservative:
- it runs in dry-run mode unless --enable-robot is passed;
- it rate-limits arm target changes;
- base velocity is disabled unless --enable-base-velocity is passed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from student_net import VisionStudent  # noqa: E402


SERVER_URL = "http://192.168.124.101:8080"
POLICY_CAMERA_ENDPOINT = "/camera/d455.jpg"
POLICY_CAMERA_STREAM = "d455_camera"

# Set to False when running headless or when the policy output window is not wanted.
VIZUALIZATION = True
VIZUALIZATION_WINDOW = "G1 policy outputs"

# The order must exactly match the output vector used during training:
# walking X/Y/yaw first, followed by the two learned arm joints.
POLICY_ACTION_JOINTS = [
    "baseslide_joint",
    "baseslide_joint2",
    "baserot_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
]

# The order must exactly match the joint-position input vector used in training.
POLICY_INPUT_JOINTS = [
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
]

# Arm joints not controlled by the policy are held at these absolute targets [rad].
# Edit the values here to choose the robot's fixed arm posture.
FIXED_ARM_JOINT_TARGETS = {
    "left_shoulder_roll_joint": 0.40,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.4,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
    "right_shoulder_roll_joint": -0.40,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 1.4,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}

SIM_JOINT_LIMITS = {
    "baseslide_joint": (-1.5, 1.5),
    "baseslide_joint2": (-1.6, 0.1),
    "baserot_joint": (-2.618, 2.618),
    "left_shoulder_pitch_joint": (-3.0892, 2.6704),
    "left_shoulder_roll_joint": (-1.5882, 2.2515),
    "left_shoulder_yaw_joint": (-2.618, 2.618),
    "left_elbow_joint": (-1.0472, 2.0944),
    "left_wrist_roll_joint": (-1.97222, 1.97222),
    "left_wrist_pitch_joint": (-1.61443, 1.61443),
    "left_wrist_yaw_joint": (-1.61443, 1.61443),
    "right_shoulder_pitch_joint": (-3.0892, 2.6704),
    "right_shoulder_roll_joint": (-2.2515, 1.5882),
    "right_shoulder_yaw_joint": (-2.618, 2.618),
    "right_elbow_joint": (-1.0472, 2.0944),
    "right_wrist_roll_joint": (-1.97222, 1.97222),
    "right_wrist_pitch_joint": (-1.61443, 1.61443),
    "right_wrist_yaw_joint": (-1.61443, 1.61443),
}


def infer_model_dims(state_dict: dict[str, torch.Tensor]) -> tuple[int, int]:
    """Infer (num_actions, num_joints) from a VisionStudent checkpoint."""
    actor_out = None
    joint_in = None
    for key, value in state_dict.items():
        if key.endswith("actor.4.weight"):
            actor_out = int(value.shape[0])
        elif key.endswith("joint_head.0.weight"):
            joint_in = int(value.shape[1])

    if actor_out is None:
        actor_weights = [
            value for key, value in state_dict.items()
            if "actor" in key and key.endswith(".weight") and value.ndim == 2
        ]
        if actor_weights:
            actor_out = int(actor_weights[-1].shape[0])
    if joint_in is None:
        joint_weights = [
            value for key, value in state_dict.items()
            if "joint_head" in key and key.endswith(".weight") and value.ndim == 2
        ]
        if joint_weights:
            joint_in = int(joint_weights[0].shape[1])

    if actor_out is None or joint_in is None:
        raise RuntimeError("Could not infer VisionStudent dimensions from checkpoint.")
    return actor_out, joint_in


def load_student(model_path: Path, device: str) -> tuple[VisionStudent, int, int]:
    state_dict = torch.load(model_path, map_location=device)
    if not isinstance(state_dict, dict):
        raise RuntimeError(f"Expected a state_dict checkpoint, got {type(state_dict)}")
    num_actions, num_joints = infer_model_dims(state_dict)
    model = VisionStudent(num_actions=num_actions, num_joints=num_joints).to(device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"WARNING: checkpoint load was not clean: missing={missing}, unexpected={unexpected}")
    model.eval()
    return model, num_actions, num_joints


def sim_joint_to_real_name(sim_name: str) -> str:
    return sim_name.removesuffix("_joint")


def validate_joint_mapping() -> None:
    learned_arm_joints = {
        name for name in POLICY_ACTION_JOINTS if not name.startswith("base")
    }
    fixed_arm_joints = set(FIXED_ARM_JOINT_TARGETS)
    overlap = learned_arm_joints & fixed_arm_joints
    if overlap:
        raise RuntimeError(
            "Joints cannot be both policy-controlled and fixed: "
            + ", ".join(sorted(overlap))
        )

    expected_arm_joints = {
        name for name in SIM_JOINT_LIMITS if not name.startswith("base")
    }
    missing = expected_arm_joints - learned_arm_joints - fixed_arm_joints
    unknown = (learned_arm_joints | fixed_arm_joints) - expected_arm_joints
    if missing or unknown:
        raise RuntimeError(
            f"Invalid arm mapping; missing={sorted(missing)}, unknown={sorted(unknown)}"
        )

    for name, value in FIXED_ARM_JOINT_TARGETS.items():
        low, high = SIM_JOINT_LIMITS[name]
        if not low <= float(value) <= high:
            raise RuntimeError(
                f"Fixed target {name}={value} is outside [{low}, {high}] rad."
            )


def resize_policy_frame(frame_bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Create the exact image resolution consumed by the vision network."""
    return cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)


def preprocess_frame(policy_frame_bgr: np.ndarray, device: str) -> torch.Tensor:
    frame_rgb = cv2.cvtColor(policy_frame_bgr, cv2.COLOR_BGR2RGB)
    frame_chw = np.ascontiguousarray(frame_rgb.transpose(2, 0, 1))
    tensor = torch.from_numpy(frame_chw).to(device=device, dtype=torch.float32)
    return tensor.unsqueeze(0) / 255.0


class ServerCamera:
    """Read the same latest robot JPEG that is displayed by the web app."""

    def __init__(
        self,
        server_url: str,
        timeout_s: float,
        frame_endpoint: str,
        stream_name: str,
    ):
        self.server_url = server_url.rstrip("/")
        self.frame_url = self.server_url + frame_endpoint
        self.stream_name = stream_name
        self.timeout_s = timeout_s

    def enable(self) -> None:
        request = urllib.request.Request(
            self.server_url + "/api/streams",
            data=json.dumps({self.stream_name: True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                result = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Could not enable robot camera stream: {exc}") from exc
        if not result.get("ok"):
            raise RuntimeError(
                "Could not enable robot camera stream: "
                + str(result.get("error", "server rejected the request"))
            )

    def read(self) -> tuple[bool, np.ndarray | None]:
        # The query parameter also protects against caching proxies.
        request = urllib.request.Request(
            f"{self.frame_url}?policy_t={time.time_ns()}",
            headers={"Cache-Control": "no-cache"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                encoded = np.frombuffer(response.read(), dtype=np.uint8)
        except (urllib.error.URLError, TimeoutError):
            return False, None
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return frame is not None, frame

    def release(self) -> None:
        # Do not disable the global stream: the web application may still use it.
        pass


def build_joint_input(
    arm_positions: dict[str, float],
    policy_joint_names: list[str],
    device: str,
) -> torch.Tensor:
    values = []
    missing = []
    for sim_name in policy_joint_names:
        real_name = sim_joint_to_real_name(sim_name)
        if real_name not in arm_positions:
            missing.append(real_name)
            values.append(0.0)
        else:
            values.append(float(arm_positions[real_name]))
    if missing:
        raise RuntimeError("Robot did not report required arm joints: " + ", ".join(missing))
    return torch.tensor(values, device=device, dtype=torch.float32).unsqueeze(0)


def clip_action(action: np.ndarray, action_names: list[str]) -> np.ndarray:
    clipped = action.astype(np.float32, copy=True)
    for idx, name in enumerate(action_names):
        low, high = SIM_JOINT_LIMITS.get(name, (-np.inf, np.inf))
        clipped[idx] = float(np.clip(clipped[idx], low, high))
    return clipped


def rate_limit_targets(
    previous: dict[str, float],
    target: dict[str, float],
    max_delta: float,
) -> dict[str, float]:
    limited = {}
    for joint, value in target.items():
        old = previous.get(joint, value)
        limited[joint] = old + float(np.clip(value - old, -max_delta, max_delta))
    return limited


def make_arm_targets(action: np.ndarray, action_names: list[str]) -> dict[str, float]:
    targets = {
        sim_joint_to_real_name(sim_name): float(value)
        for sim_name, value in FIXED_ARM_JOINT_TARGETS.items()
    }
    for idx, sim_name in enumerate(action_names):
        if sim_name.startswith("base"):
            continue
        targets[sim_joint_to_real_name(sim_name)] = float(action[idx])
    return targets


def make_velocity_command(
    action: np.ndarray,
    action_names: list[str],
    x_scale: float,
    y_scale: float,
    yaw_scale: float,
) -> dict[str, float]:
    values = {name: float(action[idx]) for idx, name in enumerate(action_names)}
    x = values.get("baseslide_joint2", 0.0) / max(abs(SIM_JOINT_LIMITS["baseslide_joint2"][0]), 1e-6)
    y = values.get("baseslide_joint", 0.0) / max(abs(SIM_JOINT_LIMITS["baseslide_joint"][1]), 1e-6)
    yaw = values.get("baserot_joint", 0.0) / max(abs(SIM_JOINT_LIMITS["baserot_joint"][1]), 1e-6)
    return {
        "x": float(np.clip(x * x_scale, -1.0, 1.0)),
        "y": float(np.clip(y * y_scale, -1.0, 1.0)),
        "yaw": float(np.clip(yaw * yaw_scale, -1.0, 1.0)),
    }


def draw_output_bar(
    canvas: np.ndarray,
    row: int,
    label: str,
    value: float,
    low: float,
    high: float,
    color: tuple[int, int, int],
) -> None:
    """Draw one value, including its zero position, on a horizontal bar."""
    y = 58 + row * 36
    x0, x1 = 245, 725
    value = float(np.clip(value, low, high))
    value_x = int(x0 + (value - low) / max(high - low, 1e-9) * (x1 - x0))
    zero_x = int(x0 + (np.clip(0.0, low, high) - low) / max(high - low, 1e-9) * (x1 - x0))

    cv2.putText(canvas, label, (15, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (225, 225, 225), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (x0, y - 8), (x1, y + 8), (75, 75, 75), 1)
    cv2.line(canvas, (zero_x, y - 11), (zero_x, y + 11), (155, 155, 155), 1)
    cv2.rectangle(
        canvas,
        (min(zero_x, value_x), y - 6),
        (max(zero_x, value_x), y + 6),
        color,
        cv2.FILLED,
    )
    cv2.circle(canvas, (value_x, y), 7, (245, 245, 245), cv2.FILLED)
    cv2.putText(
        canvas,
        f"{value:+.3f}",
        (x1 + 12, y + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )


def visualize_outputs(
    policy_frame_bgr: np.ndarray,
    arm_targets: dict[str, float],
    velocity_preview: dict[str, float],
    velocity_enabled: bool,
    robot_enabled: bool,
) -> bool:
    """Show commands produced by the policy; return False when Q is pressed."""
    rows = len(arm_targets) + 3
    canvas_height = max(85 + rows * 36, 370)
    canvas = np.full((canvas_height, 1120, 3), 28, dtype=np.uint8)
    cv2.putText(
        canvas,
        "Policy output -> robot",
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if not robot_enabled:
        velocity_status = "DRY RUN"
    elif velocity_enabled:
        velocity_status = "SENT"
    else:
        velocity_status = "PREVIEW ONLY (walking disabled)"
    cv2.putText(
        canvas,
        f"Arms [rad] | base velocity: {velocity_status} | Q = quit",
        (15, 51),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (140, 210, 255) if velocity_enabled else (150, 150, 150),
        1,
        cv2.LINE_AA,
    )

    for row, (real_name, value) in enumerate(arm_targets.items()):
        sim_name = real_name + "_joint"
        low, high = SIM_JOINT_LIMITS.get(sim_name, (-np.pi, np.pi))
        draw_output_bar(canvas, row, real_name, value, low, high, (75, 180, 240))

    velocity_color = (
        (80, 210, 100)
        if velocity_enabled and robot_enabled
        else (105, 105, 105)
    )
    first_velocity_row = len(arm_targets)
    for offset, name in enumerate(("x", "y", "yaw")):
        draw_output_bar(
            canvas,
            first_velocity_row + offset,
            f"walk {name}",
            velocity_preview[name],
            -1.0,
            1.0,
            velocity_color,
        )

    preview_size = 270
    preview_x, preview_y = 835, 58
    preview = cv2.resize(
        policy_frame_bgr,
        (preview_size, preview_size),
        interpolation=cv2.INTER_NEAREST,
    )
    canvas[
        preview_y:preview_y + preview_size,
        preview_x:preview_x + preview_size,
    ] = preview
    cv2.rectangle(
        canvas,
        (preview_x - 1, preview_y - 1),
        (preview_x + preview_size, preview_y + preview_size),
        (190, 190, 190),
        1,
    )
    height, width = policy_frame_bgr.shape[:2]
    cv2.putText(
        canvas,
        f"Policy RGB input ({width}x{height})",
        (preview_x, preview_y + preview_size + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )

    cv2.imshow(VIZUALIZATION_WINDOW, canvas)
    return (cv2.waitKey(1) & 0xFF) not in (ord("q"), ord("Q"))


def import_robot_client(client_dir: Path | None):
    if client_dir is not None:
        sys.path.insert(0, str(client_dir.resolve()))
    try:
        from external_control_client import BalancedStandingArms, LockedStandingArms, WalkingArms
    except ImportError as exc:
        raise RuntimeError(
            "Could not import external_control_client. Pass --client-dir pointing "
            "to the directory containing external_control_client.py."
        ) from exc
    return {
        "locked": LockedStandingArms,
        "balanced": BalancedStandingArms,
        "walking": WalkingArms,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default='dagger/model/student_model_step_30000.pth', type=Path, help="Path to student_model_*.pth")
    #parser.add_argument("--model", required=True, type=Path, help="Path to student_model_*.pth")
    parser.add_argument("--server-url", default=SERVER_URL)
    parser.add_argument("--client-dir", type=Path, default='server_v8/pc_server')
    parser.add_argument("--mode", choices=["locked", "balanced", "walking"], default="balanced")
    parser.add_argument(
        "--camera",
        default="server",
        help=(
            "Image source: 'server' reads the D455 from SERVER_URL/camera/d455.jpg "
            "(default), 'primary-server' reads SERVER_URL/camera.jpg; otherwise "
            "an OpenCV camera index or stream URL"
        ),
    )
    parser.add_argument(
        "--camera-timeout",
        type=float,
        default=1.0,
        help="Server camera HTTP timeout in seconds",
    )
    parser.add_argument(
        "--camera-startup-timeout",
        type=float,
        default=10.0,
        help="How long to wait for the first robot-camera frame",
    )
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=128)
    parser.add_argument("--hz", type=float, default=20.0)
    parser.add_argument("--duration", type=float, default=0.0, help="0 means run until Ctrl+C")
    parser.add_argument("--self-collision", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--enable-robot", action="store_true", help="Actually send commands to the robot")
    parser.add_argument("--enable-base-velocity", action="store_true")
    parser.add_argument("--max-arm-delta", type=float, default=0.08, help="Max radian target change per command")
    parser.add_argument("--x-scale", type=float, default=0.25)
    parser.add_argument("--y-scale", type=float, default=0.25)
    parser.add_argument("--yaw-scale", type=float, default=0.25)
    parser.add_argument("--print-every", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    validate_joint_mapping()
    model, num_actions, num_joints = load_student(args.model, device)
    if num_actions != len(POLICY_ACTION_JOINTS):
        raise RuntimeError(
            f"Checkpoint outputs {num_actions} actions, but POLICY_ACTION_JOINTS "
            f"contains {len(POLICY_ACTION_JOINTS)} names. The order and length "
            "must exactly match training."
        )
    if num_joints != len(POLICY_INPUT_JOINTS):
        raise RuntimeError(
            f"Checkpoint expects {num_joints} joint inputs, but POLICY_INPUT_JOINTS "
            f"contains {len(POLICY_INPUT_JOINTS)} names. The order and length "
            "must exactly match training."
        )
    action_names = POLICY_ACTION_JOINTS
    policy_joint_names = POLICY_INPUT_JOINTS

    if args.camera in ("server", "primary-server"):
        if args.camera == "server":
            frame_endpoint = POLICY_CAMERA_ENDPOINT
            stream_name = POLICY_CAMERA_STREAM
        else:
            frame_endpoint = "/camera.jpg"
            stream_name = "camera"
        capture = ServerCamera(
            args.server_url,
            args.camera_timeout,
            frame_endpoint,
            stream_name,
        )
        capture.enable()
        print(f"Policy camera: {capture.frame_url} (shared with the web application)")
        camera_deadline = time.monotonic() + args.camera_startup_timeout
        while True:
            ok, first_frame = capture.read()
            if ok and first_frame is not None:
                break
            if time.monotonic() >= camera_deadline:
                raise RuntimeError(
                    "Robot camera stream was enabled, but no JPEG frame arrived at "
                    f"{capture.frame_url} within {args.camera_startup_timeout:.1f} s."
                )
            time.sleep(0.1)
    else:
        camera_source: int | str
        camera_source = int(args.camera) if str(args.camera).isdigit() else args.camera
        capture = cv2.VideoCapture(camera_source)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open camera source: {args.camera}")

    client_classes = import_robot_client(args.client_dir)
    robot_cls = client_classes[args.mode]
    robot = robot_cls(args.server_url, self_collision=args.self_collision)

    print(f"Loaded {args.model}")
    print(f"Policy actions: {action_names}")
    print(f"Policy joint inputs: {policy_joint_names}")
    print("DRY RUN: commands will not be sent." if not args.enable_robot else "LIVE: commands will be sent.")

    previous_targets: dict[str, float] = {}
    period = 1.0 / args.hz
    started = time.monotonic()
    step_idx = 0

    try:
        robot.start()
        previous_targets = robot.get_arm_positions()

        while args.duration <= 0.0 or (time.monotonic() - started) < args.duration:
            loop_started = time.monotonic()
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError("Camera did not return a frame.")

            arm_positions = robot.get_arm_positions()
            policy_frame = resize_policy_frame(
                frame,
                args.image_width,
                args.image_height,
            )
            image_tensor = preprocess_frame(policy_frame, device)
            joint_tensor = build_joint_input(arm_positions, policy_joint_names, device)

            with torch.no_grad():
                action = model(image_tensor, joint_tensor).squeeze(0).detach().cpu().numpy()
            action = clip_action(action, action_names)

            arm_targets = make_arm_targets(action, action_names)
            arm_targets = rate_limit_targets(previous_targets, arm_targets, args.max_arm_delta)
            previous_targets.update(arm_targets)

            velocity_preview = make_velocity_command(
                action, action_names, args.x_scale, args.y_scale, args.yaw_scale
            )
            velocity_enabled = args.enable_base_velocity and args.mode == "walking"
            velocity = velocity_preview if velocity_enabled else None

            if args.enable_robot:
                robot.step(arms=arm_targets, velocity=velocity)

            if VIZUALIZATION and not visualize_outputs(
                policy_frame,
                arm_targets,
                velocity_preview,
                velocity_enabled,
                args.enable_robot,
            ):
                raise KeyboardInterrupt

            if step_idx % args.print_every == 0:
                print(
                    f"step={step_idx} "
                    f"arms={{{', '.join(f'{k}: {v:.3f}' for k, v in arm_targets.items())}}} "
                    f"velocity={velocity}"
                )
            step_idx += 1

            elapsed = time.monotonic() - loop_started
            time.sleep(max(0.0, period - elapsed))
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        if args.enable_robot and args.mode == "walking":
            try:
                robot.step(velocity={"x": 0.0, "y": 0.0, "yaw": 0.0})
            except Exception:
                pass
        robot.close()
        capture.release()
        if VIZUALIZATION:
            try:
                cv2.destroyWindow(VIZUALIZATION_WINDOW)
            except cv2.error:
                pass


if __name__ == "__main__":
    main()

"""Deployment contract exported from the simulator that trained the student."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WALK_NAMES = ("walk_vx", "walk_vy", "walk_yaw_rate")


def export_layout(path, config, metasim_env, env):
    """Capture actual state ordering, not URDF/config ordering guessed offline."""
    scenario = metasim_env.scenario
    robot = scenario.robots[0]
    state = metasim_env.env.handler.get_states().robots[robot.name]
    state_names = [str(name) for name in state.joint_names]
    if len(state_names) != state.joint_pos.shape[1]:
        raise ValueError("Simulator joint names do not describe the observation columns")
    num_joints = int(env.action_space.shape[0]) - 3
    camera_name = config.get("dagger_camera_name", "camera0")
    cameras = [item["params"] for item in config.get("cameras", {}).values()
               if item.get("params", {}).get("name") == camera_name]
    if len(cameras) != 1:
        raise ValueError(f"Expected one training camera named {camera_name}")
    camera = cameras[0]
    dt = scenario.sim_params.dt
    if dt is None:
        if scenario.sim != "genesis":
            raise ValueError("Unknown simulator timestep")
        dt = 0.01
    layout = {
        "format_version": 1,
        "task": "chairmanseparate",
        "observation_joint_names": state_names,
        "input_joint_names": state_names[3:3 + num_joints],
        "action_names": list(env.action_names),
        "joint_limits": {name: list(value) for name, value in robot.joint_limits.items()},
        "default_joint_positions": dict(robot.default_joint_positions),
        "action_low": np.asarray(env.action_space.low).tolist(),
        "action_high": np.asarray(env.action_space.high).tolist(),
        "physics_dt": float(dt),
        "decimation": int(scenario.decimation),
        "policy_period_s": float(dt) * int(scenario.decimation),
        "image": {"width": int(camera["width"]), "height": int(camera["height"]),
                  "color": "RGB", "scale": 1.0 / 255.0, "joint_normalization": "none"},
        "training_camera": camera,
    }
    validate_layout(layout)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
    return layout


def validate_layout(layout):
    if layout.get("format_version") != 1 or layout.get("task") != "chairmanseparate":
        raise ValueError("Expected a chairman_separate deployment layout, version 1")
    actions = layout["action_names"]
    inputs = layout["input_joint_names"]
    state_names = layout["observation_joint_names"]
    for names in (actions, inputs, state_names):
        if len(set(names)) != len(names):
            raise ValueError("Duplicate names in deployment layout")
    if len(actions) != 34 or len(inputs) != 31 or tuple(actions[-3:]) != WALK_NAMES:
        raise ValueError("Expected 31 upper-body targets plus three walking commands")
    if inputs != state_names[3:34]:
        raise ValueError("Layout does not preserve separate_dagger.py observation[:, 3:34]")
    for name in set(state_names) | set(actions[:-3]):
        low, high = layout["joint_limits"][name]
        default = layout["default_joint_positions"][name]
        if not np.isfinite([low, high, default]).all() or not low <= default <= high or low >= high:
            raise ValueError(f"Invalid limits/default for {name}")
    low, high = np.asarray(layout["action_low"]), np.asarray(layout["action_high"])
    if low.shape != (34,) or high.shape != (34,) or not np.isfinite([low, high]).all() or np.any(low >= high):
        raise ValueError("Invalid action bounds")
    for index, name in enumerate(actions[:-3]):
        if not np.allclose([low[index], high[index]], layout["joint_limits"][name]):
            raise ValueError(f"Action bounds disagree with joint limits for {name}")
    if not np.isfinite(layout["policy_period_s"]) or layout["policy_period_s"] <= 0:
        raise ValueError("Invalid policy period")
    image = layout["image"]
    if (image["color"] != "RGB" or not np.isclose(image["scale"], 1.0 / 255)
            or image["joint_normalization"] != "none"
            or min(image["width"], image["height"]) < 100):
        raise ValueError("Unsupported image/joint preprocessing contract")
    return layout


def load_layout(path):
    return validate_layout(json.loads(Path(path).read_text(encoding="utf-8")))


def is_finger(name):
    return name.startswith(("left_hand_", "right_hand_"))


class JointMapping:
    """q_model = sign * q_real + offset; targets use the inverse mapping."""

    def __init__(self, overrides=None):
        self.overrides = overrides or {}
        for name, item in self.overrides.items():
            if item.get("sign", 1) not in (-1, 1) or not np.isfinite(item.get("offset", 0)):
                raise ValueError(f"Invalid calibration for {name}")

    def spec(self, name):
        item = self.overrides.get(name, {})
        return item.get("real_name", name.removesuffix("_joint")), item.get("sign", 1), item.get("offset", 0)

    def measured(self, positions, name):
        real_name, sign, offset = self.spec(name)
        if real_name not in positions:
            raise ValueError(f"Missing measured joint {real_name!r} required for {name}")
        value = float(positions[real_name]) * sign + offset
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite measured joint {real_name}")
        return value

    def targets(self, values):
        result = {}
        for name, target in values.items():
            real_name, sign, offset = self.spec(name)
            if real_name in result:
                raise ValueError(f"Duplicate real target name {real_name}")
            result[real_name] = (float(target) - offset) / sign
        return result


def limited_targets(previous, targets, speed, dt):
    """Limit radians per second, independently of loop frequency; speed=0 disables."""
    if speed < 0 or dt < 0 or not np.isfinite([speed, dt]).all():
        raise ValueError("Speed and elapsed time must be finite and nonnegative")
    if speed == 0:
        return dict(targets)
    return {name: previous[name] + float(np.clip(value - previous[name], -speed * dt, speed * dt))
            for name, value in targets.items()}


class VirtualFingers:
    def __init__(self, layout, speed=2.0):
        self.positions = {name: float(value) for name, value in layout["default_joint_positions"].items()
                          if is_finger(name)}
        self.targets = dict(self.positions)
        self.limits = layout["joint_limits"]
        self.speed = speed

    def advance(self, dt):
        self.positions = limited_targets(self.positions, self.targets, self.speed, dt)

    def set_targets(self, actions):
        self.targets = {name: float(np.clip(actions[name], *self.limits[name])) for name in self.positions}
        if not np.isfinite(list(self.targets.values())).all():
            raise ValueError("Nonfinite virtual finger target")


def joint_input(layout, mapping, positions, virtual):
    # Only fingers may be synthetic. Missing legs/waist/arms are errors.
    return np.asarray([virtual.positions[name] if is_finger(name)
                       else mapping.measured(positions, name)
                       for name in layout["input_joint_names"]], dtype=np.float32)[None]


def walking_velocity(action, enabled, units=None, maxima=None):
    if not enabled:
        return {"x": 0.0, "y": 0.0, "yaw": 0.0}
    values = np.asarray(action[-3:], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite walking velocity")
    if units == "normalized":
        maxima = np.asarray(maxima, dtype=float)
        if maxima.shape != (3,) or not np.isfinite(maxima).all() or np.any(maxima <= 0):
            raise ValueError("Normalized velocity needs confirmed server maxima [vx, vy, yaw_rate]")
        values = np.clip(values / maxima, -1.0, 1.0)
    elif units != "physical":
        raise ValueError("Confirm velocity units before enabling walking")
    return dict(zip(("x", "y", "yaw"), map(float, values)))

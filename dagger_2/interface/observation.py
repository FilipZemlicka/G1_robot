"""Calibration and assembly in the checkpoint's explicit joint order."""
import json
from pathlib import Path

import numpy as np

from .sensors import MOTOR_NAMES, finite_vector, rotate


class RobotConfig:
    def __init__(self, path):
        data = json.loads(Path(path).read_text())
        self.limits = data['joint_limits']
        self.defaults = data['default_joint_positions']
        self.walk_max = finite_vector(data['walk_max'], 3, 'tréninkové limity chůze')
        if (self.walk_max <= 0).any():
            raise ValueError('Limity chůze musí být kladné.')
        self.mapping = data.get('joint_map', {})
        self.imu_rotation = finite_vector(data.get('imu_sensor_to_policy_wxyz', [1, 0, 0, 0]), 4, 'IMU montáž')
        rotate(np.zeros(3), self.imu_rotation)
        self.real_names = [self.entry(name + '_joint')[0] for name in MOTOR_NAMES]
        if len(set(self.real_names)) != 29 or set(self.real_names) != set(MOTOR_NAMES):
            raise ValueError('Mapování musí pokrývat 29 unikátních motorů telemetrie.')
        for name, bounds in self.limits.items():
            low, high = finite_vector(bounds, 2, name)
            default = float(self.defaults[name])
            if low >= high or not low <= default <= high:
                raise ValueError('Neplatné meze/výchozí poloha: ' + name)

    def entry(self, name):
        item = self.mapping.get(name, {})
        sign, offset = float(item.get('sign', 1)), float(item.get('offset', 0))
        if sign not in (-1, 1) or not np.isfinite(offset):
            raise ValueError('Mapování vyžaduje sign ±1 a konečný offset: ' + name)
        return item.get('real_name', name.removesuffix('_joint')), sign, offset

    def measured(self, name, q, velocity=False):
        real, sign, offset = self.entry(name)
        return sign * float(q[real]) + (0 if velocity else offset)

    def target(self, name, value):
        real, sign, offset = self.entry(name)
        return real, (float(value) - offset) / sign


class ObservationBuilder:
    def __init__(self, joint_names, config, hands):
        self.names, self.config, self.hands = joint_names, config, hands

    def read(self, state):
        q, dq = [], []
        for name in self.names:
            if name in self.hands.q:
                q.append(self.hands.q[name])
                dq.append(self.hands.dq[name])
            else:
                q.append(self.config.measured(name, state.q))
                dq.append(self.config.measured(name, state.dq, velocity=True))
        inverse = state.quaternion.copy()
        inverse[1:] *= -1
        gravity_sensor = rotate(np.array([0., 0., -1.]), inverse)
        gyro = rotate(state.gyro, self.config.imu_rotation)
        gravity = rotate(gravity_sensor, self.config.imu_rotation)
        return (np.asarray(q, np.float32), np.asarray(dq, np.float32),
                np.concatenate((gyro, gravity)).astype(np.float32))

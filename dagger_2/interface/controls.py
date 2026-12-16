"""Thread-safe GUI requests; generations cancel old in-flight inference."""
from dataclasses import dataclass, replace
import threading

import numpy as np


@dataclass(frozen=True)
class Settings:
    running: bool = False
    arms: bool = False
    walking: bool = False
    divide_x: float = 1.
    divide_y: float = 1.
    divide_yaw: float = 1.
    arm_speed: float = .5
    waist_speed: float = .2
    finger_speed: float = 2.
    recording: bool = False
    generation: int = 0
    revision: int = 0


class Controls:
    def __init__(self, **values):
        self.lock = threading.Lock()
        self.value = Settings()
        self.update(**values)

    def read(self):
        with self.lock:
            return self.value

    def update(self, **changes):
        with self.lock:
            old = self.value
            value = replace(old, **changes)
            if not value.arms:
                value = replace(value, walking=False)
            if value.running and not value.arms:
                raise ValueError('Pro řízení nejprve vyber paže + pas.')
            if old.running and value.running and (value.arms, value.walking) != (old.arms, old.walking):
                raise ValueError('Před změnou režimu zastav řízení.')
            divisors = [value.divide_x, value.divide_y, value.divide_yaw]
            speeds = [value.arm_speed, value.waist_speed, value.finger_speed]
            if not np.isfinite(divisors).all() or min(divisors) < 1:
                raise ValueError('Děliče rychlosti musí být konečné a alespoň 1.')
            if not np.isfinite(speeds).all() or min(speeds) < 0:
                raise ValueError('Rychlosti musí být konečné a nezáporné; 0 vypíná klientský limit.')
            generation = old.generation + int(value.running != old.running)
            self.value = replace(value, generation=generation, revision=old.revision + 1)
            return self.value

    def current(self, settings):
        with self.lock:
            return self.value.running and self.value.generation == settings.generation and self.value.revision == settings.revision

"""Both absent Dex3 hands as bounded, velocity-limited virtual joints."""
import numpy as np


class DummyHands:
    def __init__(self, config, speed=2.):
        self.config, self.speed = config, speed
        self.q = {n: float(v) for n, v in config.defaults.items() if '_hand_' in n}
        if len(self.q) != 14:
            raise ValueError('DummyHands očekává 14 kloubů prstů.')
        self.dq = dict.fromkeys(self.q, 0.)
        self.targets = self.q.copy()

    def hold(self):
        self.targets = self.q.copy()
        self.dq = dict.fromkeys(self.q, 0.)

    def command(self, targets):
        for name in self.q:
            value = float(targets[name])
            if not np.isfinite(value):
                raise ValueError('Neplatný virtuální prst: ' + name)
            self.targets[name] = float(np.clip(value, *self.config.limits[name]))

    def advance(self, dt):
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(self.speed) or self.speed < 0:
            raise ValueError('Neplatné dt/rychlost virtuálních rukou.')
        for name, old in self.q.items():
            delta = self.targets[name] - old
            if self.speed:
                delta = float(np.clip(delta, -self.speed * dt, self.speed * dt))
            self.q[name] = old + delta
            self.dq[name] = delta / dt

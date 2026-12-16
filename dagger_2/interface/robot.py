"""WalkingArms lifecycle with independent deadline watchdog and bounded I/O."""
import threading
import time

import numpy as np

from robot_client.external_control_client import WalkingArms
from .sensors import request_json


class RobotSession:
    def __init__(self, args):
        self.args = args
        self.failure = ''
        self.deadline = None
        self.release_problem = ''
        self.io_lock = threading.RLock()
        owner = self

        class BoundedWalkingArms(WalkingArms):
            def _request(self, path, value):
                timeout = args.startup_timeout if path.endswith('/enable') else args.command_timeout
                return request_json(args.server_url, path, value, timeout)

            def _heartbeat_loop(self):
                while not self.stop_event.wait(min(.1, args.max_age / 4)):
                    try:
                        with owner.io_lock:
                            if self.stop_event.is_set():
                                return
                            if owner.deadline is not None and time.monotonic() > owner.deadline:
                                owner.failure = 'Watchdog: policy přestala aktualizovat příkazy.'
                                owner._disable()
                                return
                            self._request('/api/external-control/heartbeat', {'session_id': self.session_id})
                    except Exception as exc:
                        owner.failure = 'Heartbeat/watchdog: ' + str(exc)
                        self.stop_event.set()
                        # Worker retries close(); the server also has an ownership timeout.
                        return

        self.client = BoundedWalkingArms(args.server_url, self_collision=args.self_collision)
        self.maxima = None

    def start(self):
        state = request_json(self.args.server_url, '/api/robot-command', timeout=self.args.command_timeout)['state']
        api = request_json(self.args.server_url, '/api/external-control/status', timeout=self.args.command_timeout)
        if state.get('current_fsm') != 501:
            raise RuntimeError('Před startem připrav robota do Regular FSM 501. Aplikace FSM sama nemění.')
        raw = state.get('arm_raw', {})
        if ('waist_target_q' not in raw or not all(n in raw.get('waist_actual_q', {})
                for n in ('waist_yaw', 'waist_roll', 'waist_pitch')) or not api.get('waist_targets_api')):
            raise RuntimeError('Server/NX neposkytuje řízení a měření pasu.')
        if api.get('enabled'):
            raise RuntimeError('Externí řízení již vlastní jiná session.')
        self.maxima = np.array([state['limits'][n] for n in ('vx', 'vy', 'yaw')], dtype=np.float32)
        if not np.isfinite(self.maxima).all() or (self.maxima <= 0).any():
            raise RuntimeError('Neplatné limity rychlostí serveru.')
        with self.io_lock:
            self.client.start()
            self.deadline = time.monotonic() + self.args.max_age

    def send(self, arms, waist, velocity):
        with self.io_lock:
            if self.failure or self.client.stop_event.is_set():
                raise RuntimeError(self.failure or 'Řídicí session je zastavená.')
            walk = None if velocity is None else dict(zip(('x', 'y', 'yaw'), velocity))
            reply = self.client.step(arms=arms, waist=waist, velocity=walk)
            self.deadline = time.monotonic() + self.args.max_age
            return reply

    def _disable(self):
        self.client.stop_event.set()
        if self.client.session_id:
            # Keep the token on errors so a later close can retry the release.
            try:
                reply = self.client._request('/api/external-control/disable', {'session_id': self.client.session_id})
            except Exception:
                # A prior disable may have succeeded but its response was lost.
                status = request_json(self.args.server_url, '/api/external-control/status', timeout=self.args.command_timeout)
                if status.get('enabled') is not False:
                    raise
                reply = status
            self.client.session_id = None
            self.release_problem = reply.get('last_error', '')
        if self.release_problem:
            state = request_json(self.args.server_url, '/api/robot-command', timeout=self.args.command_timeout)['state']
            if state.get('walk_enabled') or state.get('arm_raw', {}).get('enabled') is not False:
                raise RuntimeError('Server nepotvrdil uvolnění řízení: ' + self.release_problem)
            self.release_problem = ''

    def close(self):
        with self.io_lock:
            self._disable()  # server sends stop + walk_disable + arm_raw_disable
        thread = self.client.heartbeat_thread
        if thread and thread is not threading.current_thread():
            thread.join(timeout=self.args.command_timeout + .2)

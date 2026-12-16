"""Single owner of inference and motion I/O; the Tk thread only posts requests."""
from dataclasses import dataclass
import json
from pathlib import Path
import queue
import sys
import threading
import time

import numpy as np

from .recording import InputVideoRecorder
from .bar_recording import ActionBarRecorder
from hand.dummy import DummyHands
from .observation import ObservationBuilder
from .robot import RobotSession


WALK_COMMAND_PERIOD_S = .1  # NX is configured to update SetVelocity at 10 Hz.


@dataclass
class Snapshot:
    frame: object = None
    policy_frame: object = None
    raw: object = None
    candidate: object = None
    applied: object = None
    active: bool = False
    walking: bool = False
    status: str = 'Čekám na vstupy…'
    error: bool = False
    cycle_s: float = 0.
    interval_s: float = 0.
    telemetry_age_s: float = 0.
    camera_age_s: float = 0.
    recording: bool = False
    recording_path: str = ''
    recording_frames: int = 0
    fault: str = ''
    joint_positions: object = None
    bar_recording_status: str = ''
    command: dict | None = None
    command_confirmation: dict | None = None
    failed_step: 'Snapshot | None' = None


class Engine:
    def __init__(self, args, policy, config, controls, session_factory=None, clock=time.monotonic):
        self.args, self.policy, self.config, self.controls = args, policy, config, controls
        self.clock = clock
        self.hands = DummyHands(config, controls.read().finger_speed)
        self.observation = ObservationBuilder(policy.joint_names, config, self.hands)
        self.recorder = InputVideoRecorder(args.record_dir, 1 / policy.period)
        self.session_factory = session_factory or (lambda: RobotSession(args))
        self.session = None
        self.generation = controls.read().generation
        self.last_tick = self.last_command = None
        self.next_walk_command = None
        self.previous_targets = None
        self.physical = [n for n in policy.names[:-3] if '_hand_' not in n]
        self.action_joint_indices = [policy.joint_names.index(name) for name in policy.names[:-3]]
        self.applied = np.full(34, np.nan)
        self.last_command_context = None
        self.step_snapshot = None

    def release(self):
        self.policy.reset()
        self.hands.hold()
        self.previous_targets = None
        self.last_command = self.last_tick = None
        self.next_walk_command = None
        if self.session is not None:
            # Retain the object if close fails; worker retries instead of hiding the failure.
            self.session.close()
            self.session = None
        self.applied[-3:] = 0

    def sync(self):
        settings = self.controls.read()
        # Release robot ownership before waiting for any video flush.
        if settings.generation != self.generation:
            self.release()
            self.generation = settings.generation
        if not settings.running and self.session is not None:
            self.release()
        if not settings.recording:
            self.recorder.close()
        else:
            try:
                self.recorder.check()
            except Exception:
                self.controls.update(recording=False)
                self.recorder.close()
                raise
        return settings

    def measured(self, state):
        targets = {name: self.config.measured(name, state.q) for name in self.physical}
        for name, value in targets.items():
            low, high = self.config.limits[name]
            if not low <= value <= high:
                raise ValueError(f'Naměřený {name}={value:.4f} je mimo tréninkové meze [{low}, {high}].')
        return targets

    def step(self, frame, camera_received, state):
        self.step_snapshot = None
        started = self.clock()
        settings = self.sync()
        state.check_age(self.args.max_age)
        if started - camera_received > self.args.max_age:
            raise RuntimeError('Přenos kamery je zastaralý.')
        measured = self.measured(state)
        interval = self.policy.period if self.last_tick is None else started - self.last_tick
        if interval < 0 or interval > self.args.max_age:
            if settings.running:
                raise RuntimeError('Řídicí smyčka byla příliš dlouho přerušená.')
            self.policy.reset()
            interval = self.policy.period
        self.last_tick = started
        self.hands.speed = settings.finger_speed
        self.hands.advance(interval)
        if settings.running and self.session is None:
            self.policy.reset()  # discard the entire preview rollout before activation
            self.hands.hold()
            self.session = self.session_factory()
            self.last_command_context = {'phase': 'activation', 'time_unix': time.time()}
            self.session.start()
            self.previous_targets = measured.copy()  # rate limit from the captured physical pose
            self.last_command = self.clock()
            if not self.controls.current(settings):
                self.release()
                return Snapshot(frame=frame, status='Start zrušen; řízení uvolněno.')
        q, dq, imu = self.observation.read(state)
        raw, clipped, pixels = self.policy.predict(frame, q, dq, imu)
        snapshot = Snapshot(frame=frame, policy_frame=pixels, raw=raw, applied=self.applied.copy(),
                            interval_s=interval, joint_positions=q[self.action_joint_indices])
        self.step_snapshot = snapshot
        if self.controls.read().recording:
            try:
                self.recorder.write(pixels)
            except Exception:
                self.controls.update(recording=False)
                self.recorder.close()
                raise
        if self.controls.read().generation != settings.generation:
            self.sync()
            snapshot.status = 'Změna řízení během inference; akce se neodeslala.'
            return snapshot
        # Original source times are checked again after inference/recording.
        state.check_age(self.args.max_age)
        if self.clock() - started > self.args.max_age or self.clock() - camera_received > self.args.max_age:
            raise RuntimeError('Inference/vstupy překročily maximální stáří; akce se neodeslala.')
        command_dt = self.policy.period if self.last_command is None else self.clock() - self.last_command
        if command_dt < 0 or command_dt > self.args.max_age:
            raise RuntimeError('Překročen maximální interval příkazů.')
        baseline = self.previous_targets if self.session is not None else measured
        candidate = clipped.copy()
        targets = {}
        for index, name in enumerate(self.policy.names[:-3]):
            if name not in self.physical:
                continue
            speed = settings.waist_speed if name.startswith('waist_') else settings.arm_speed
            target = float(clipped[index])
            if speed:
                target = float(np.clip(target, baseline[name] - speed * command_dt, baseline[name] + speed * command_dt))
            targets[name] = target
            candidate[index] = target
        maxima = self.session.maxima if self.session is not None else self.config.walk_max
        divided = clipped[-3:] / np.array([settings.divide_x, settings.divide_y, settings.divide_yaw])
        velocity = np.clip(divided, -maxima, maxima) if settings.walking else np.zeros(3)
        candidate[-3:] = velocity
        snapshot.candidate = candidate
        selected = dict(zip(self.policy.names, clipped))
        if self.session is not None and self.controls.current(settings):
            arms, waist = {}, {}
            for name, value in targets.items():
                real, value = self.config.target(name, value)
                (waist if name.startswith('waist_') else arms)[real] = value
            state.check_age(self.args.max_age)
            send_at = self.clock()
            send_velocity = (not settings.walking or self.next_walk_command is None
                             or send_at >= self.next_walk_command)
            normalized = velocity / maxima if send_velocity else None
            self.last_command_context = {
                'phase': 'command', 'time_unix': time.time(),
                'arms': {n: float(v) for n, v in arms.items()},
                'waist': {n: float(v) for n, v in waist.items()},
                'normalized_velocity': normalized.tolist() if send_velocity else None,
                'requested_physical_velocity': velocity.tolist() if send_velocity else None,
            }
            snapshot.command = self.last_command_context
            reply = self.session.send(arms, waist, normalized)
            accepted = reply.get('safe_targets', {})
            confirmed = {name: self.config.measured(name, accepted) for name in self.physical}
            for name, value in confirmed.items():
                low, high = self.config.limits[name]
                if not np.isfinite(value) or not low <= value <= high:
                    raise RuntimeError('Neplatné safe_targets serveru: ' + name)
            # Keep the last acknowledged velocity in the recurrent input between updates.
            confirmed_velocity = self.applied[-3:]
            if send_velocity:
                confirmed_velocity = np.asarray(reply['velocity']['state']['desired_velocity'], np.float32)
                if confirmed_velocity.shape != (3,) or not np.isfinite(confirmed_velocity).all():
                    raise RuntimeError('Server nepotvrdil fyzikální rychlost chůze.')
                if not settings.walking and np.any(np.abs(confirmed_velocity) > 1e-6):
                    raise RuntimeError('Server nepotvrdil nulovou rychlost při vypnuté chůzi.')
                self.next_walk_command = send_at + WALK_COMMAND_PERIOD_S
            snapshot.command_confirmation = {
                'joint_targets': {n: float(accepted[n]) for n in (*arms, *waist)},
                'physical_velocity': confirmed_velocity.tolist() if send_velocity else None,
            }
            self.previous_targets = confirmed
            self.last_command = self.clock()
            self.hands.command(selected)
            executed = np.array([confirmed.get(n, selected[n]) for n in self.policy.names[:-3]]
                                + list(confirmed_velocity), np.float32)
            self.policy.accept(executed)
            self.applied = executed.copy()
            snapshot.applied = executed
            snapshot.active = True
            snapshot.walking = settings.walking
            snapshot.status = 'ŘÍZENÍ: paže + pas' + (' + chůze' if settings.walking else '; chůze vypnutá')
        elif self.session is None:
            self.hands.command(selected)
            # Only virtual fingers execute policy targets in preview; physical joints are measured.
            executed = np.array([measured.get(n, selected[n]) for n in self.policy.names[:-3]] + [0., 0., 0.], np.float32)
            self.policy.accept(executed)
            snapshot.status = 'NÁHLED — řízení vypnuté; paměť náhledu se při startu zahodí.'
        else:
            snapshot.active = True
            snapshot.status = 'Změna parametrů během inference; tento příkaz se vynechal.'
        snapshot.cycle_s = self.clock() - started
        snapshot.telemetry_age_s = state.check_age(self.args.max_age)
        snapshot.camera_age_s = self.clock() - camera_received
        return snapshot


class PolicyWorker(threading.Thread):
    def __init__(self, args, engine, camera, telemetry, mailbox):
        super().__init__(daemon=True, name='dagger2-policy')
        self.args, self.engine, self.camera, self.telemetry, self.mailbox = args, engine, camera, telemetry, mailbox
        self.stop = threading.Event()
        self.bar_recording = threading.Event()
        self.bar_recorder = None
        self.last_snapshot = None
        self.latest_data = None
        self.success_count = self.error_count = 0
        self.error_messages = []
        self.first_data_at = self.last_data_at = None
        self.cycle_total = 0.
        self.last_fault = ''

    def publish(self, snapshot):
        if self.bar_recorder is not None:
            self.bar_recorder.update(self.bar_recording.is_set(), snapshot, time.monotonic(), self.engine.policy)
            snapshot.bar_recording_status = self.bar_recorder.status
        if snapshot.raw is not None:
            self.latest_data = snapshot
            self.success_count += 1
            self.last_data_at = time.monotonic()
            if self.first_data_at is None:
                self.first_data_at = self.last_data_at
            self.cycle_total += snapshot.cycle_s
        if snapshot.error:
            self.error_count += 1
            self.error_messages = (self.error_messages + [snapshot.status])[-10:]
            self.last_fault = snapshot.status
            print(snapshot.status, file=sys.stderr, flush=True)
            error_log = getattr(self.args, 'error_log', None)
            if error_log:
                try:
                    path = Path(error_log)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    record = {'time_unix': time.time(), 'error': snapshot.status,
                              'last_command': self.engine.last_command_context}
                    with path.open('a', encoding='utf-8') as file:
                        file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                except Exception as exc:
                    print(f'Nelze uložit diagnostiku: {exc}', file=sys.stderr, flush=True)
        elif snapshot.active:
            self.last_fault = ''
        snapshot.fault = self.last_fault
        recorder = self.engine.recorder
        snapshot.recording, snapshot.recording_path = recorder.writer is not None, str(recorder.path or '')
        snapshot.recording_frames = recorder.frames
        self.last_snapshot = snapshot
        try:
            self.mailbox.put_nowait(snapshot)
        except queue.Full:
            try:
                self.mailbox.get_nowait()
            except queue.Empty:
                pass
            self.mailbox.put_nowait(snapshot)

    def run(self):
        began = time.monotonic()
        self.bar_recorder = ActionBarRecorder(self.args.record_dir)
        seen_data = False
        terminal_error = ''
        try:
            self.telemetry.start()
            if self.args.enable_camera_stream:
                self.camera.enable()
            self.camera.start()
            while not self.stop.is_set():
                if self.args.duration and time.monotonic() - began >= self.args.duration:
                    break
                started = time.monotonic()
                self.engine.step_snapshot = None
                try:
                    self.engine.sync()  # releases motion even when sensors disappear
                    try:
                        frame, received = self.camera.read()
                        state = self.telemetry.read()
                    except RuntimeError as exc:
                        if not seen_data and not self.engine.controls.read().running and time.monotonic() - began < self.args.startup_timeout:
                            self.publish(Snapshot(status='Čekám na vstupy: ' + str(exc)))
                            self.stop.wait(.03)
                            continue
                        raise
                    seen_data = True
                    snapshot = self.engine.step(frame, received, state)
                    self.publish(snapshot)
                except Exception as exc:
                    self.engine.controls.update(running=False)
                    message = str(exc)
                    try:
                        self.engine.release()
                    except Exception as release_error:
                        message += ' | Uvolnění řízení selhalo: ' + str(release_error)
                    self.publish(Snapshot(status='CHYBA: ' + message, error=True, failed_step=self.engine.step_snapshot))
                    self.stop.wait(.1)
                if self.args.duration and time.monotonic() - began >= self.args.duration:
                    self.stop.set()
                # Never run a burst of catch-up steps after an overrun.
                self.stop.wait(max(0., self.engine.policy.period - (time.monotonic() - started)))
        except Exception as exc:
            terminal_error = str(exc)
            self.publish(Snapshot(status='CHYBA: ' + str(exc), error=True))
        finally:
            self.engine.controls.update(running=False, recording=False)
            message, failed = ('CHYBA: ' + terminal_error, True) if terminal_error else ('Program zastaven; řízení uvolněno.', False)
            try:
                self.engine.release()
            except Exception as exc:
                message, failed = 'CHYBA při ukončení session: ' + str(exc), True
            try:
                self.engine.recorder.close()
            except Exception as exc:
                message, failed = 'CHYBA při dokončení videa: ' + str(exc) + ' | ' + message, True
            finally:
                self.camera.close()
                self.telemetry.close()
            self.bar_recording.clear()
            self.bar_recorder.close()
            self.publish(Snapshot(status=message, error=failed, applied=self.engine.applied.copy()))

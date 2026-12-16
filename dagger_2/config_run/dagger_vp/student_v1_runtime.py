"""Policy execution independent of the desktop GUI; one owner of robot I/O."""
from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
import time

import numpy as np
import torch

from config_run.dagger_vp.deployment import (
    JointMapping, VirtualFingers, is_finger, joint_input, limited_targets, walking_velocity,
)
from config_run.dagger_vp.server_v8 import ServerTelemetry, request_json, require_waist_receiver, velocity_maxima
from config_run.dagger_vp.input_video import InputVideoRecorder
from config_run.deploy_dagger_real_camera_sim import ServerCamera, policy_image
from config_run.deploy_dagger_separate_real import WalkingArmsAdapter, telemetry_positions


@dataclass(frozen=True)
class Settings:
    motion: bool = False
    walking: bool = False
    arm_speed: float = .5
    waist_speed: float = .2
    finger_speed: float = 2.
    revision: int = 0
    recording: bool = False


class Controls:
    def __init__(self, arm_speed=.5, waist_speed=.2, finger_speed=2., motion=False, walking=False, recording=False):
        self.lock = threading.Lock()
        self.value = Settings(motion, walking and motion, arm_speed, waist_speed, finger_speed, recording=recording)

    def read(self):
        with self.lock:
            return self.value

    def update(self, *, motion=None, walking=None, arm_speed=None, waist_speed=None, finger_speed=None, recording=None):
        with self.lock:
            old = self.value
            values = dict(old.__dict__)
            for key, value in (('motion', motion), ('walking', walking), ('arm_speed', arm_speed),
                               ('waist_speed', waist_speed), ('finger_speed', finger_speed), ('recording', recording)):
                if value is not None:
                    values[key] = value
            if not values['motion']:
                values['walking'] = False
            for key in ('arm_speed', 'waist_speed', 'finger_speed'):
                if not np.isfinite(values[key]) or values[key] < 0:
                    raise ValueError('Rychlosti musí být konečné a nezáporné; 0 vypíná klientský limit.')
            values['revision'] = old.revision + 1
            self.value = Settings(**values)
            return self.value

    def current(self, settings):
        with self.lock:
            return self.value.motion and self.value.revision == settings.revision


@dataclass
class Snapshot:
    frame: object = None
    policy_frame: object = None
    raw: object = None
    candidate: object = None
    confirmed: object = None
    status: str = 'Čekám na obraz a telemetrii…'
    active: bool = False
    walking: bool = False
    cycle_s: float = 0.
    telemetry_age_s: float | None = None
    error: bool = False
    sent: bool = False
    recording: bool = False
    recording_path: str = ''
    recording_frames: int = 0


class StudentController:
    def __init__(self, args, layout, model, device, controls, mapping=None,
                 adapter_factory=None, status_reader=None, clock=time.monotonic):
        self.args, self.layout, self.model, self.device = args, layout, model, device
        self.controls = controls
        self.mapping = mapping or JointMapping()
        self.clock = clock
        self.adapter_factory = adapter_factory or (lambda: WalkingArmsAdapter(args))
        self.status_reader = status_reader or self._read_status
        self.virtual = VirtualFingers(layout, controls.read().finger_speed)
        self.names = layout['action_names']
        self.arm_names = [n for n in self.names[:-3] if not is_finger(n) and not n.startswith('waist_')]
        self.waist_names = [n for n in self.names[:-3] if n.startswith('waist_')]
        self.physical_names = self.arm_names + self.waist_names
        self.mapping.targets({n: 0. for n in self.physical_names})
        self.period = 1 / args.hz if args.hz else layout['policy_period_s']
        self.recorder = InputVideoRecorder(args.record_dir, 1 / self.period)
        self.adapter = None
        self.previous = None
        self.last_tick = None
        self.last_command = None
        self.maxima = None
        self.confirmed = np.full(len(self.names), np.nan)

    def _read_status(self):
        state = request_json(self.args.server_url, '/api/robot-command', timeout=self.args.command_timeout)['state']
        api = request_json(self.args.server_url, '/api/external-control/status', timeout=self.args.command_timeout)
        return state, api

    def measured(self, positions):
        result = {n: self.mapping.measured(positions, n) for n in self.physical_names}
        for name, value in result.items():
            low, high = self.layout['joint_limits'][name]
            if not low <= value <= high:
                raise ValueError(f'Naměřený {name}={value:.4f} je mimo meze [{low}, {high}].')
        return result

    def release(self):
        adapter, self.adapter = self.adapter, None
        self.previous = self.last_command = None
        if adapter is not None:
            adapter.close()  # zero velocity + disable session/arm SDK ownership
            self.confirmed[-3:] = 0.

    def sync_disabled(self):
        if not self.controls.read().recording:
            self.recorder.close()
        if not self.controls.read().motion:
            self.release()

    def _activate(self, positions):
        state, api = self.status_reader()
        if state.get('current_fsm') != 501:
            raise RuntimeError('WalkingArms vyžaduje připraveného robota v Regular FSM 501.')
        require_waist_receiver(state)
        if api.get('waist_targets_api') is not True:
            raise RuntimeError('Restartuj aktualizovaný PC server s podporou waist.')
        if api.get('enabled'):
            raise RuntimeError('Robota už vlastní jiná externí session.')
        self.maxima = velocity_maxima(state)
        self.previous = self.measured(positions)
        # Do not activate after a stop request received during the status calls.
        if not self.controls.read().motion:
            return
        adapter = self.adapter_factory()
        self.adapter = adapter  # cleanup also covers partially successful start()
        adapter.start()
        self.last_command = self.clock()
        self.last_tick = self.clock()

    def step(self, frame, payload):
        started = self.clock()
        self.sync_disabled()
        positions = telemetry_positions(payload, self.args.max_data_age)
        measured = self.measured(positions)
        settings = self.controls.read()
        dt = self.period if self.last_tick is None else started - self.last_tick
        if dt < 0 or dt > self.args.max_data_age:
            raise RuntimeError('Smyčka policy byla příliš dlouho přerušená.')
        self.last_tick = started
        self.virtual.speed = settings.finger_speed
        self.virtual.advance(dt)
        policy_frame, images = policy_image(frame, self.layout['image']['width'], self.layout['image']['height'], self.device)
        joints = torch.from_numpy(joint_input(self.layout, self.mapping, positions, self.virtual)).to(self.device)
        with torch.inference_mode():
            raw = self.model(images, joints).detach().cpu().numpy()
        if self.controls.read().recording:
            self.recorder.write(policy_frame)
        if raw.shape != (1, len(self.names)) or not np.isfinite(raw).all():
            raise ValueError('Model vrátil neplatné akce.')
        raw = raw[0]
        clipped = np.clip(raw, self.layout['action_low'], self.layout['action_high'])
        outputs = dict(zip(self.names, clipped))
        telemetry_positions(payload, self.args.max_data_age)
        if self.clock() - started > self.args.max_data_age:
            raise RuntimeError('Inference trvala příliš dlouho; žádný cíl se neodeslal.')
        settings = self.controls.read()  # honor GUI changes made during inference
        if not settings.motion:
            self.release()
        snapshot = Snapshot(frame, policy_frame, raw.copy(), clipped.copy(), self.confirmed.copy())
        self.virtual.set_targets(outputs)
        if settings.motion and self.adapter is None:
            self._activate(positions)
            self.sync_disabled()
            for index, name in enumerate(self.names[:-3]):
                if name in measured:
                    snapshot.candidate[index] = self.previous[name] if self.previous is not None else measured[name]
            snapshot.candidate[-3:] = 0.
            snapshot.active = self.adapter is not None
            snapshot.status = 'Session aktivována; první cíle v dalším kroku.' if snapshot.active else 'NÁHLED — pohyb vypnutý.'
            snapshot.cycle_s = self.clock() - started
            return snapshot
        now = self.clock()
        command_dt = self.period if self.last_command is None else now - self.last_command
        if command_dt < 0 or command_dt > self.args.max_data_age:
            raise RuntimeError('Překročen interval mezi příkazy.')
        baseline = self.previous if self.adapter is not None else measured
        targets = limited_targets(baseline, {n: outputs[n] for n in self.arm_names}, settings.arm_speed, command_dt)
        targets.update(limited_targets(baseline, {n: outputs[n] for n in self.waist_names}, settings.waist_speed, command_dt))
        for index, name in enumerate(self.names[:-3]):
            if name in targets:
                snapshot.candidate[index] = targets[name]
        walk_enabled = settings.motion and settings.walking and self.adapter is not None
        velocity = walking_velocity(clipped, walk_enabled, 'normalized', self.maxima)
        snapshot.candidate[-3:] = np.array(list(velocity.values())) * self.maxima if walk_enabled else 0.
        snapshot.status = 'NÁHLED — pohyb vypnutý.'
        if self.adapter is not None and self.controls.current(settings):
            telemetry_positions(payload, self.args.max_data_age)
            arms = self.mapping.targets({n: targets[n] for n in self.arm_names})
            waist = self.mapping.targets({n: targets[n] for n in self.waist_names})
            reply = self.adapter.send(arms, waist, velocity)
            accepted = reply.get('safe_targets') if reply else None
            if not accepted:
                raise RuntimeError('Server nepotvrdil safe_targets; řízení ukončeno.')
            self.previous = {n: self.mapping.measured(accepted, n) for n in self.physical_names}
            self.last_command = self.clock()
            for index, name in enumerate(self.names[:-3]):
                if name in self.previous:
                    self.confirmed[index] = self.previous[name]
            self.confirmed[-3:] = snapshot.candidate[-3:]
            snapshot.confirmed = self.confirmed.copy()
            snapshot.sent = True
            snapshot.status = 'POHYB — paže + pas' + (' + chůze.' if walk_enabled else '; chůze vypnutá.')
        else:
            self.sync_disabled()
            if settings.motion:
                snapshot.status = 'Změna nastavení; krok se neodeslal.'
        snapshot.active = self.adapter is not None
        snapshot.walking = walk_enabled and snapshot.active
        snapshot.cycle_s = self.clock() - started
        if 'timestamp_unix_s' in payload:
            snapshot.telemetry_age_s = time.time() - payload['timestamp_unix_s']
        return snapshot


class PolicyWorker(threading.Thread):
    """Keep network/inference off the Tk thread; publish only the latest frame."""

    def __init__(self, args, controller, mailbox):
        super().__init__(daemon=True, name='dagger-v1-policy')
        self.args, self.controller, self.mailbox = args, controller, mailbox
        self.stop = threading.Event()

    def publish(self, snapshot):
        snapshot.recording = self.controller.recorder.writer is not None
        snapshot.recording_path = str(self.controller.recorder.path or '')
        snapshot.recording_frames = self.controller.recorder.frames
        try:
            self.mailbox.put_nowait(snapshot)
        except queue.Full:
            try:
                self.mailbox.get_nowait()
            except queue.Empty:
                pass
            self.mailbox.put_nowait(snapshot)

    def run(self):
        source = ServerTelemetry(self.args.server_url, self.args.camera_startup_timeout, self.args.max_data_age)
        camera = ServerCamera(self.args.server_url, self.args.camera_timeout)
        source.start()
        began = time.monotonic()
        try:
            if self.args.enable_camera_stream:
                camera.enable()
            while not self.stop.is_set():
                started = time.monotonic()
                try:
                    self.controller.sync_disabled()
                    ok, frame = camera.read()
                    if not ok or frame is None:
                        raise RuntimeError('D455 neposkytuje obraz.')
                    snapshot = self.controller.step(frame, source.read_positions())
                    self.publish(snapshot)
                except Exception as exc:
                    self.controller.controls.update(motion=False)
                    message = str(exc)
                    try:
                        self.controller.release()
                    except Exception as release_error:
                        message += f' | Ukončení session: {release_error}'
                    self.controller.last_tick = None
                    self.publish(Snapshot(status='CHYBA: ' + message, error=True, confirmed=self.controller.confirmed.copy()))
                    self.stop.wait(.2)
                if self.args.duration and time.monotonic() - began >= self.args.duration:
                    self.controller.controls.update(motion=False)
                    self.stop.set()
                self.stop.wait(max(0., self.controller.period - (time.monotonic() - started)))
        except Exception as exc:
            self.controller.controls.update(motion=False)
            self.publish(Snapshot(status='CHYBA: ' + str(exc), error=True, confirmed=self.controller.confirmed.copy()))
        finally:
            try:
                self.controller.release()
            except Exception as exc:
                self.publish(Snapshot(status='CHYBA při ukončení: ' + str(exc), error=True))
            self.controller.recorder.close()
            self.controller.controls.update(recording=False)
            camera.release()
            source.close()
            if self.stop.is_set():
                self.publish(Snapshot(status='Program zastaven; řízení vypnuto.', confirmed=self.controller.confirmed.copy()))

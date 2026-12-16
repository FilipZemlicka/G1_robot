#!/usr/bin/env python3
"""Standalone DAgger 2 deployment. Starts with motion OFF; only GUI can start it."""
import argparse
import json
from pathlib import Path
import queue
import time

import numpy as np

from interface.controls import Controls
from interface.observation import RobotConfig
from interface.runtime import Engine, PolicyWorker
from interface.sensors import CameraStream, TelemetryStream, request_json
from policy.student import StudentPolicy

ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / 'dagger_separate_l40s_inline_640x360_404/recurrent/student_model_step_49999.pth'


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--config', type=Path, default=ROOT / 'robot_config.json')
    parser.add_argument('--server-url', default='http://192.168.124.101:8080')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--arm-speed', type=float, default=.5, help='rad/s; 0 disables client limiter')
    parser.add_argument('--waist-speed', type=float, default=.2)
    parser.add_argument('--finger-speed', type=float, default=2.)
    parser.add_argument('--command-timeout', type=float, default=.7)
    parser.add_argument('--sensor-timeout', type=float, default=1.)
    parser.add_argument('--startup-timeout', type=float, default=10.)
    parser.add_argument('--max-age', type=float, default=.5)
    parser.add_argument('--self-collision', action=argparse.BooleanOptionalAction, default=False,
                        help='Enable the external-session collision filter (default: disabled)')
    parser.add_argument('--enable-camera-stream', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--record-input', action='store_true')
    parser.add_argument('--record-dir', type=Path, default=ROOT / 'recordings')
    parser.add_argument('--duration', type=float, default=0., help='Stop worker after N seconds; GUI stays open')
    parser.add_argument('--check-model', action='store_true', help='Offline model load and inference only')
    parser.add_argument('--check-sensors', action='store_true', help='Read sensors and server status without motion')
    parser.add_argument('--headless', action='store_true', help='Preview only, without GUI or motion; default duration 10s')
    parser.add_argument('--report', type=Path, help='Save model/sensor/headless check results as JSON')
    parser.add_argument('--error-log', type=Path, default=ROOT / 'logs/errors.jsonl',
                        help='Append errors and last attempted targets, without session tokens')
    args = parser.parse_args(argv)
    if args.cpu_threads < 1:
        parser.error('--cpu-threads must be positive')
    if any(not np.isfinite(v) or v <= 0 for v in (args.command_timeout, args.sensor_timeout, args.startup_timeout, args.max_age)):
        parser.error('Timeouts must be finite and positive')
    if any(not np.isfinite(v) or v < 0 for v in (args.arm_speed, args.waist_speed, args.finger_speed, args.duration)):
        parser.error('Speeds/duration must be finite and nonnegative')
    if args.headless and not args.duration:
        args.duration = 10.
    return args


def model_report(policy):
    checkpoint = dict(policy.meta)
    if isinstance(checkpoint.get('visual_augmentation'), dict):
        # Training RNG state contains tensors and is unused during deployment.
        augmentation = dict(checkpoint['visual_augmentation'])
        augmentation.pop('rollout_rng', None)
        augmentation.pop('replay_rng', None)
        checkpoint['visual_augmentation'] = augmentation
    return dict(checkpoint=checkpoint, device=str(policy.device),
                visual_precision='float32', warmup_ms=policy.warmup_s * 1000,
                policy_hz=1 / policy.period, motion_started=False)


def emit(report, path):
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + '\n')


def check_sensors(args, engine, camera, telemetry):
    telemetry.start()
    try:
        if args.enable_camera_stream:
            camera.enable()
        camera.start()
        deadline = time.monotonic() + args.startup_timeout
        while True:
            try:
                frame, received = camera.read()
                state = telemetry.read()
                q, dq, imu = engine.observation.read(state)
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.03)
        report = model_report(engine.policy)
        status = request_json(args.server_url, '/api/robot-command', timeout=args.command_timeout)['state']
        api = request_json(args.server_url, '/api/external-control/status', timeout=args.command_timeout)
        report.update(camera_shape=list(frame.shape), joint_positions=len(q), joint_velocities=len(dq),
                      imu=imu.tolist(), projected_gravity_norm=float(np.linalg.norm(imu[3:])),
                      physical_motors=len(state.q), virtual_fingers=len(engine.hands.q),
                      telemetry_age_s=state.check_age(args.max_age), camera_receive_age_s=time.monotonic() - received,
                      fsm=status.get('current_fsm'), external_control_enabled=api.get('enabled'),
                      waist_api=api.get('waist_targets_api'),
                      waist_receiver='waist_target_q' in status.get('arm_raw', {}))
        return report
    finally:
        camera.close()
        telemetry.close()


def main(argv=None):
    args = parse_args(argv)
    config = RobotConfig(args.config)
    policy = StudentPolicy(args.checkpoint, config, args.device, args.cpu_threads)
    if args.check_model:
        emit(model_report(policy), args.report)
        return
    controls = Controls(arm_speed=args.arm_speed, waist_speed=args.waist_speed,
                        finger_speed=args.finger_speed, recording=args.record_input)
    engine = Engine(args, policy, config, controls)
    camera = CameraStream(args.server_url, args.sensor_timeout, args.max_age)
    telemetry = TelemetryStream(args.server_url, args.sensor_timeout, args.max_age)
    if args.check_sensors:
        emit(check_sensors(args, engine, camera, telemetry), args.report)
        return
    mailbox = queue.Queue(maxsize=1)
    worker = PolicyWorker(args, engine, camera, telemetry, mailbox)
    try:
        if args.headless:
            worker.start()
            while worker.is_alive():
                worker.join(timeout=.2)
            report = model_report(policy)
            snapshot = worker.latest_data
            report.update(completed_inferences=worker.success_count, errors=worker.error_count,
                          error_messages=worker.error_messages,
                          last_status=worker.last_snapshot.status,
                          recording_path=str(engine.recorder.path or ''), recording_frames=engine.recorder.frames)
            if snapshot:
                report.update(last_cycle_ms=snapshot.cycle_s * 1000, last_interval_ms=snapshot.interval_s * 1000,
                              last_telemetry_age_s=snapshot.telemetry_age_s,
                              mean_cycle_ms=worker.cycle_total / worker.success_count * 1000,
                              observed_hz=(worker.success_count - 1) / max(1e-9, worker.last_data_at - worker.first_data_at))
            emit(report, args.report)
            if not worker.success_count:
                raise RuntimeError('Nebylo možné provést žádnou inferenci; viz hlášené chyby.')
        else:
            from vizualization.gui import DeploymentGUI
            DeploymentGUI(args, policy, controls, worker, mailbox).run()
    finally:
        controls.update(running=False)
        worker.stop.set()
        if worker.is_alive():
            worker.join(timeout=args.startup_timeout + args.command_timeout * 4 + 3)


if __name__ == '__main__':
    main()

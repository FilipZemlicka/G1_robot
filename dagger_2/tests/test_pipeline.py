"""Offline invariants: these tests never open a real robot session."""
import json
from pathlib import Path
import queue
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from hand.dummy import DummyHands
from interface.bar_recording import ActionBarRecorder
from interface.controls import Controls
from interface.observation import ObservationBuilder, RobotConfig
from interface.runtime import Engine, PolicyWorker
from interface.sensors import MOTOR_NAMES, RobotState, decode_packet

ROOT = Path(__file__).resolve().parents[1]


class FakePolicy:
    period = .01
    def __init__(self, config):
        fingers = [name for side in ('left', 'right') for name in config.defaults if name.startswith(side + '_hand_')]
        self.joint_names = [n + '_joint' for n in MOTOR_NAMES] + fingers
        physical = [n + '_joint' for n in MOTOR_NAMES[12:]]
        self.names = physical + fingers + ['walk_vx', 'walk_vy', 'walk_yaw_rate']
        bounds = [config.limits[name] for name in self.names[:-3]]
        bounds += list(zip(-config.walk_max, config.walk_max))
        self.low, self.high = np.asarray(bounds).T
        self.action = np.array([config.defaults[n] for n in self.names[:-3]] + [.6, -.4, .8], np.float32)
        self.action[self.names.index('left_elbow_joint')] += .3
        self.action[self.names.index('waist_yaw_joint')] += .2
        self.resets = 0
        self.reset()
        self.hook = None
        self.incoming_previous = []

    def reset(self):
        self.resets += 1
        self.previous = np.zeros(34)

    def predict(self, frame, q, dq, imu):
        self.incoming_previous.append(self.previous.copy())
        if self.hook:
            self.hook()
        return self.action.copy(), self.action.copy(), cv2.resize(frame, (640, 360))

    def accept(self, executed):
        self.previous = executed.copy()


class FakeSession:
    def __init__(self):
        self.maxima = np.array([.8, .8, .8])
        self.sent = []
        self.started = self.closed = 0
        self.on_start = None

    def start(self):
        self.started += 1
        if self.on_start:
            self.on_start()

    def send(self, arms, waist, velocity):
        self.sent.append((arms.copy(), waist.copy(), None if velocity is None else velocity.copy()))
        safe = {**arms, **waist}
        safe['left_elbow'] += .001  # emulate an accepted adjustment
        reply = {'safe_targets': safe}
        if velocity is not None:
            reply['velocity'] = {'state': {'desired_velocity': (velocity * self.maxima).tolist()}}
        return reply

    def close(self):
        self.closed += 1


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.args = SimpleNamespace(record_dir=Path(self.temp.name), max_age=.5, duration=0., startup_timeout=0., enable_camera_stream=False)
        self.config = RobotConfig(ROOT / 'robot_config.json')
        self.controls = Controls()
        self.policy = FakePolicy(self.config)
        self.session = FakeSession()
        self.now = 10.
        self.engine = Engine(self.args, self.policy, self.config, self.controls,
                             session_factory=lambda: self.session, clock=lambda: self.now)
        q = {n: self.config.defaults[n + '_joint'] for n in MOTOR_NAMES}
        self.state = RobotState(q, dict.fromkeys(q, 0.), np.zeros(3), np.array([1., 0., 0., 0.]), time.time())
        self.frame = np.zeros((360, 640, 3), np.uint8)
        self.frame[..., 2] = 180

    def tick(self):
        self.now += .01
        return self.engine.step(self.frame, self.now, self.state)

    def test_preview_has_no_robot_session_and_both_hands_have_velocity(self):
        self.state.q['left_elbow'] = .42
        snapshot = self.tick()
        self.assertFalse(snapshot.active)
        self.assertEqual(self.session.started, 0)
        self.assertEqual(len(self.engine.hands.q), 14)
        elbow = self.policy.names.index('left_elbow_joint')
        self.assertAlmostEqual(snapshot.joint_positions[elbow], .42)
        self.assertNotEqual(snapshot.joint_positions[elbow], snapshot.raw[elbow])
        for name, value in self.engine.hands.q.items():
            self.assertAlmostEqual(snapshot.joint_positions[self.policy.names.index(name)], value)
        targets = {n: max(self.config.limits[n], key=lambda bound: abs(bound - value))
                   for n, value in self.engine.hands.q.items()}
        self.engine.hands.command(targets)
        old = self.engine.hands.q.copy()
        self.engine.hands.advance(.01)
        for name, q in self.engine.hands.q.items():
            self.assertAlmostEqual(abs(q - old[name]), .02)
            self.assertAlmostEqual(abs(self.engine.hands.dq[name]), 2.)

    def test_no_walk_only_mode_and_validation_is_atomic(self):
        self.controls.update(walking=True)
        self.assertFalse(self.controls.read().walking)
        with self.assertRaises(ValueError):
            self.controls.update(running=True)
        for value in (0, -.1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                self.controls.update(divide_x=value)
        self.assertEqual(self.controls.read().divide_x, 1.)
        self.controls.update(arms=True, running=True)
        with self.assertRaises(ValueError):
            self.controls.update(walking=True)

    def test_three_divisors_and_accepted_actions_are_fed_back(self):
        self.controls.update(arms=True, walking=True, divide_x=2., divide_y=4., divide_yaw=8.)
        self.tick()  # preview memory must not leak into control
        self.controls.update(running=True)
        first = self.tick()
        self.assertTrue(first.active)
        arms, waist, normalized = self.session.sent[-1]
        self.assertEqual((len(arms), len(waist)), (14, 3))
        self.assertFalse(any('hand_' in n for n in arms))
        np.testing.assert_allclose(normalized * self.session.maxima, [.3, -.1, .1], atol=1e-6)
        np.testing.assert_array_equal(self.policy.incoming_previous[-1], np.zeros(34))
        self.assertAlmostEqual(self.policy.previous[self.policy.names.index('left_elbow_joint')], arms['left_elbow'] + .001)
        previous = self.policy.previous.copy()
        self.tick()
        np.testing.assert_array_equal(self.policy.incoming_previous[-1], previous)
        self.controls.update(running=False)
        resets = self.policy.resets
        self.engine.sync()
        self.assertGreater(self.policy.resets, resets)
        np.testing.assert_array_equal(self.policy.previous, np.zeros(34))
        self.assertEqual(self.session.closed, 1)

    def test_arms_only_sends_zero_walk_and_limits_arm_and_waist(self):
        self.controls.update(arms=True, running=True)
        self.tick()
        self.tick()
        arms, waist, velocity = self.session.sent[-1]
        np.testing.assert_array_equal(velocity, 0)
        self.assertLessEqual(arms['left_elbow'] - self.state.q['left_elbow'], .007)
        self.assertLessEqual(waist['waist_yaw'] - self.state.q['waist_yaw'], .0021)

    def test_walk_updates_use_elapsed_time_and_keep_confirmed_velocity_in_gru(self):
        self.controls.update(arms=True, walking=True, running=True)
        first = self.tick()
        self.policy.action[-3:] = [-.1, .2, -.3]
        for _ in range(9):
            snapshot = self.tick()
            arms, waist, velocity = self.session.sent[-1]
            self.assertEqual((len(arms), len(waist)), (14, 3))
            self.assertIsNone(velocity)
            np.testing.assert_array_equal(snapshot.applied[-3:], first.applied[-3:])
            np.testing.assert_array_equal(self.policy.incoming_previous[-1][-3:], first.applied[-3:])
        self.now += .002  # step past the 100 ms boundary
        updated = self.tick()
        np.testing.assert_allclose(updated.applied[-3:], [-.1, .2, -.3])
        np.testing.assert_array_equal(self.policy.incoming_previous[-1][-3:], first.applied[-3:])

        self.now += .22  # a slow cycle yields one update, without sending missed ones
        self.tick()
        self.assertIsNotNone(self.session.sent[-1][2])
        self.tick()
        self.assertIsNone(self.session.sent[-1][2])
        np.testing.assert_array_equal(self.policy.incoming_previous[-1][-3:], updated.applied[-3:])

        self.controls.update(running=False)
        self.tick()
        self.assertEqual(self.session.closed, 1)
        self.controls.update(running=True)
        self.tick()
        self.assertIsNotNone(self.session.sent[-1][2])
        np.testing.assert_array_equal(self.policy.incoming_previous[-1][-3:], np.zeros(3))

    def test_stop_during_inference_never_sends_old_action_and_resets(self):
        self.controls.update(arms=True, running=True)
        self.tick()
        count = len(self.session.sent)
        self.policy.hook = lambda: self.controls.update(running=False)
        self.tick()
        self.assertEqual(len(self.session.sent), count)
        self.assertIsNone(self.engine.session)
        np.testing.assert_array_equal(self.policy.previous, np.zeros(34))

    def test_cancel_during_enable_releases_before_first_command(self):
        self.controls.update(arms=True, running=True)
        self.session.on_start = lambda: self.controls.update(running=False)
        self.tick()
        self.assertEqual(self.session.sent, [])
        self.assertEqual(self.session.closed, 1)

    def test_fast_stop_start_cancels_old_inference_generation(self):
        self.controls.update(arms=True, running=True)
        self.tick()
        count = len(self.session.sent)
        def restart():
            self.controls.update(running=False)
            self.controls.update(running=True)
        self.policy.hook = restart
        self.tick()
        self.assertEqual(len(self.session.sent), count)
        self.assertIsNone(self.engine.session)
        np.testing.assert_array_equal(self.policy.previous, np.zeros(34))
        self.policy.hook = None
        self.tick()
        self.assertEqual(self.session.started, 2)

    def test_stale_data_prevents_activation_and_slow_inference_prevents_send(self):
        self.controls.update(arms=True, running=True)
        self.state = RobotState(self.state.q, self.state.dq, self.state.gyro, self.state.quaternion, time.time() - 2)
        with self.assertRaisesRegex(RuntimeError, 'telemetrie'):
            self.tick()
        self.assertEqual(self.session.started, 0)
        self.state = RobotState(self.state.q, self.state.dq, self.state.gyro, self.state.quaternion, time.time())
        self.policy.hook = lambda: setattr(self, 'now', self.now + 1.)
        with self.assertRaisesRegex(RuntimeError, 'Inference'):
            self.tick()
        self.assertEqual(self.session.sent, [])

    def test_failed_release_is_retained_for_retry(self):
        self.controls.update(arms=True, running=True)
        self.tick()
        self.controls.update(running=False)
        with patch.object(self.session, 'close', side_effect=RuntimeError('offline')):
            with self.assertRaises(RuntimeError):
                self.engine.sync()
        self.assertIs(self.engine.session, self.session)
        self.engine.sync()
        self.assertIsNone(self.engine.session)

    def test_decode_and_imu_frame_and_calibration(self):
        packet = {'schema': 'g1_telemetry_v3', 'source_age_s': {'lowstate': .01}, 'time_unix': time.time(),
                  'motors': [{'i': i, 'q': .1, 'dq': .2, 'populated': True} for i in range(29)],
                  'imu': {'gyroscope': [1, 2, 3], 'quaternion_wxyz': [2**-.5, 2**-.5, 0, 0]}}
        state = decode_packet(packet)
        q, dq, imu = self.engine.observation.read(state)
        np.testing.assert_allclose(imu, [1, 2, 3, 0, -1, 0], atol=1e-6)
        self.assertEqual((q.shape, dq.shape), ((43,), (43,)))
        self.config.mapping['left_shoulder_pitch_joint'] = {'sign': -1, 'offset': .2}
        self.assertAlmostEqual(self.config.measured('left_shoulder_pitch_joint', state.q), .1)
        self.assertAlmostEqual(self.config.measured('left_shoulder_pitch_joint', state.dq, True), -.2)
        self.assertAlmostEqual(self.config.target('left_shoulder_pitch_joint', .1)[1], .1)
        packet['motors'].pop()
        with self.assertRaisesRegex(ValueError, 'Chybí motory'):
            decode_packet(packet)

    def test_lossless_recording_works_in_preview_and_restarts_file(self):
        self.controls.update(recording=True)
        snapshot = self.tick()
        path = self.engine.recorder.path
        self.controls.update(recording=False)
        self.engine.sync()
        capture = cv2.VideoCapture(str(path))
        try:
            ok, decoded = capture.read()
            self.assertTrue(ok)
            np.testing.assert_array_equal(decoded, snapshot.policy_frame)
        finally:
            capture.release()
        self.controls.update(recording=True)
        self.tick()
        self.assertNotEqual(path, self.engine.recorder.path)
        self.engine.recorder.close()
        self.assertEqual(self.session.started, 0)

    def test_bar_recording_keeps_every_sample_even_when_gui_mailbox_overwrites(self):
        worker = PolicyWorker(self.args, self.engine, None, None, queue.Queue(maxsize=1))
        worker.bar_recorder = ActionBarRecorder(self.args.record_dir)
        first = self.tick()
        self.state.q['left_elbow'] = .42
        self.policy.action[-1] = .37
        second = self.tick()
        worker.bar_recording.set()
        with patch('interface.runtime.time.monotonic', return_value=10.):
            worker.publish(first)
        with patch('interface.runtime.time.monotonic', return_value=10.247):
            worker.publish(second)
        worker.bar_recording.clear()
        worker.bar_recorder.close()
        self.assertFalse(worker.bar_recorder.error)
        content = worker.bar_recorder.path.read_text(encoding='utf-8')
        data = content.split('<script id="samples" type="application/x-ndjson">\n', 1)[1]
        layout, *frames = [json.loads(line) for line in data.split('</script>', 1)[0].splitlines()]
        self.assertEqual(layout[0], self.policy.names)
        self.assertEqual([frame[0] for frame in frames], [0., .247])
        elbow = self.policy.names.index('left_elbow_joint')
        self.assertAlmostEqual(frames[1][1][elbow], .42)
        self.assertAlmostEqual(frames[1][2][-1], .37)
        metadata, *trajectory = map(json.loads, worker.bar_recorder.path.with_suffix('.trajectory.jsonl')
                                    .read_text(encoding='utf-8').splitlines())
        self.assertEqual(metadata['action_names'], self.policy.names)
        self.assertEqual([frame['elapsed_s'] for frame in trajectory], [0., .247])
        self.assertEqual(trajectory[1]['policy_output'], second.raw.tolist())
        self.assertEqual(trajectory[1]['client_target'], second.candidate.tolist())
        self.assertIsNone(trajectory[1]['command_attempt'])
        self.assertIsNone(trajectory[1]['command_confirmation'])
        self.assertIs(worker.mailbox.get_nowait(), second)
        self.assertEqual(self.session.started, 0)

    def test_action_trajectory_retains_acknowledged_and_failed_command_attempts(self):
        self.controls.update(arms=True, walking=True, running=True)

        def camera_read():
            self.now += .01
            return self.frame, self.now

        camera = SimpleNamespace(start=lambda: None, close=lambda: None, read=camera_read)
        telemetry = SimpleNamespace(start=lambda: None, close=lambda: None, read=lambda: self.state)
        worker = PolicyWorker(self.args, self.engine, camera, telemetry, queue.Queue(maxsize=1))
        send, publish = self.session.send, worker.publish

        def fail_third_command(arms, waist, velocity):
            if len(self.session.sent) == 2:
                raise RuntimeError('fake receiver timeout')
            return send(arms, waist, velocity)

        def stop_on_error(snapshot):
            publish(snapshot)
            if snapshot.error:
                worker.stop.set()

        self.session.send = fail_third_command
        worker.publish = stop_on_error
        worker.bar_recording.set()
        worker.run()
        path = worker.bar_recorder.path.with_suffix('.trajectory.jsonl')
        _, first, second, failed = map(json.loads, path.read_text(encoding='utf-8').splitlines())
        sent = first['command_attempt']
        ack = first['command_confirmation']
        self.assertIsNotNone(sent['normalized_velocity'])
        self.assertAlmostEqual(ack['joint_targets']['left_elbow'], sent['arms']['left_elbow'] + .001)
        self.assertIsNone(second['command_attempt']['normalized_velocity'])
        self.assertIsNone(second['command_confirmation']['physical_velocity'])
        self.assertEqual(failed['step'], 2)
        self.assertTrue(failed['error'])
        self.assertIn('fake receiver timeout', failed['status'])
        self.assertEqual(failed['policy_output'], self.policy.action.tolist())
        self.assertIsNotNone(failed['command_attempt'])
        self.assertIsNone(failed['command_confirmation'])
        self.assertEqual(self.session.closed, 1)

    def test_worker_camera_failure_releases_and_disarms(self):
        self.controls.update(arms=True, running=True)
        self.tick()
        camera = SimpleNamespace(start=lambda: None, close=lambda: None, read=lambda: (_ for _ in ()).throw(RuntimeError('camera lost')))
        telemetry = SimpleNamespace(start=lambda: None, close=lambda: None)
        worker = PolicyWorker(self.args, self.engine, camera, telemetry, queue.Queue(maxsize=1))
        publish = worker.publish
        def stop_on_error(snapshot):
            publish(snapshot)
            if snapshot.error:
                worker.stop.set()
        worker.publish = stop_on_error
        worker.run()
        self.assertFalse(self.controls.read().running)
        self.assertIsNone(self.engine.session)
        self.assertEqual(self.session.closed, 1)


if __name__ == '__main__':
    unittest.main()

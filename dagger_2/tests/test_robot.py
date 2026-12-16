"""Exercise the real WalkingArms transport/watchdog using an in-memory server."""
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from interface.robot import RobotSession


class RobotSessionTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(server_url='http://fake', command_timeout=.1,
                                    startup_timeout=.1, max_age=.08, self_collision=True)
        self.calls = []
        self.disabled = threading.Event()
        self.state = {'current_fsm': 501, 'limits': {'vx': .8, 'vy': .5, 'yaw': .6},
                      'arm_raw': {'waist_target_q': {}, 'waist_actual_q': {
                          'waist_yaw': 0., 'waist_pitch': 0., 'waist_roll': 0.}}}

    def request(self, url, path, body=None, timeout=None):
        self.calls.append((path, body))
        if path == '/api/robot-command':
            return {'state': self.state}
        if path.endswith('/status'):
            return {'enabled': False, 'waist_targets_api': True}
        if path.endswith('/enable'):
            return {'session_id': 'test-only'}
        if path.endswith('/robot-state'):
            return {'waist_targets_api': True, 'waist_targets_supported': True}
        if path.endswith('/disable'):
            self.disabled.set()
            return {'enabled': False}
        return {'ok': True}

    def test_watchdog_disables_when_inference_stalls(self):
        with patch('interface.robot.request_json', side_effect=self.request):
            session = RobotSession(self.args)
            try:
                session.start()
                self.assertTrue(self.disabled.wait(.8))
                self.assertIn('Watchdog', session.failure)
            finally:
                session.close()
        self.assertEqual(sum(path.endswith('/disable') for path, _ in self.calls), 1)

    def test_wrong_fsm_never_enables(self):
        self.state['current_fsm'] = 0
        with patch('interface.robot.request_json', side_effect=self.request):
            with self.assertRaisesRegex(RuntimeError, 'Regular'):
                RobotSession(self.args).start()
        self.assertFalse(any(path.endswith('/enable') for path, _ in self.calls))

    def test_client_sends_waist_and_arms_as_one_command(self):
        with patch('interface.robot.request_json', side_effect=self.request):
            session = RobotSession(self.args)
            try:
                session.start()
                session.send({'left_elbow': .3}, {'waist_yaw': .1}, [.2, -.1, 0])
                session.send({'left_elbow': .4}, {'waist_yaw': .2}, None)
            finally:
                session.close()
        command, arms_only = [body for path, body in self.calls if path.endswith('/command')]
        self.assertEqual(command['arms'], {'left_elbow': .3})
        self.assertEqual(command['waist'], {'waist_yaw': .1})
        self.assertEqual(command['velocity'], {'x': .2, 'y': -.1, 'yaw': 0})
        self.assertEqual(arms_only['arms'], {'left_elbow': .4})
        self.assertEqual(arms_only['waist'], {'waist_yaw': .2})
        self.assertNotIn('velocity', arms_only)


if __name__ == '__main__':
    unittest.main()

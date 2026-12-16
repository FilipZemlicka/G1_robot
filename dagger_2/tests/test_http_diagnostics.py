"""Server rejection details must survive HTTPError and automatic cleanup."""
import io
import json
from pathlib import Path
import queue
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.error

from interface.runtime import PolicyWorker, Snapshot
from interface.sensors import request_json


class HttpDiagnosticsTests(unittest.TestCase):
    def test_json_http_error_contains_rejected_endpoint_and_server_reason(self):
        body = io.BytesIO(b'{"ok":false,"error":"self-collision blocked: left wrist / torso"}')
        error = urllib.error.HTTPError('http://fake/api/external-control/command', 400, 'Bad Request', {}, body)
        with patch('interface.sensors.urllib.request.urlopen', side_effect=error):
            with self.assertRaises(RuntimeError) as result:
                request_json('http://fake', '/api/external-control/command', {'session_id': 'secret'})
        self.assertIn('POST /api/external-control/command: HTTP 400', str(result.exception))
        self.assertIn('self-collision blocked: left wrist / torso', str(result.exception))
        self.assertNotIn('secret', str(result.exception))
        self.assertTrue(body.closed)

    def test_non_json_error_is_not_hidden(self):
        error = urllib.error.HTTPError('http://fake/events', 503, 'Unavailable', {}, io.BytesIO(b'gateway unavailable'))
        with patch('interface.sensors.urllib.request.urlopen', side_effect=error):
            with self.assertRaisesRegex(RuntimeError, 'GET /events: HTTP 503 Unavailable: gateway unavailable'):
                request_json('http://fake', '/events')

    def test_error_and_attempted_targets_persist_after_preview_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'errors.jsonl'
            recorder = SimpleNamespace(writer=None, path=None, frames=0)
            engine = SimpleNamespace(recorder=recorder, last_command_context={
                'phase': 'command', 'arms': {'left_elbow': .3}, 'waist': {'waist_yaw': .1}})
            worker = PolicyWorker(SimpleNamespace(error_log=path), engine, None, None, queue.Queue(maxsize=1))
            with patch('interface.runtime.sys.stderr', new=io.StringIO()):
                worker.publish(Snapshot(status='POST /command: HTTP 400: self-collision blocked', error=True))
            preview = Snapshot(status='NÁHLED')
            worker.publish(preview)
            record = json.loads(path.read_text())
            self.assertIn('self-collision blocked', record['error'])
            self.assertEqual(record['last_command']['waist'], {'waist_yaw': .1})
            self.assertIn('self-collision blocked', preview.fault)


if __name__ == '__main__':
    unittest.main()

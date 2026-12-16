"""Write an offline HTML replay and its per-step action trajectory."""
from datetime import datetime
import json
from pathlib import Path
import queue
import threading
from uuid import uuid4


class ActionBarRecorder:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.thread = None
        self.path = None
        self.error = ''

    def update(self, enabled, snapshot, now, policy):
        if not enabled:
            self.stop()
            if self.thread is not None and not self.thread.is_alive():
                self.thread = None
            return
        if self.thread is not None:
            if self.error or (self.finish.is_set() and self.thread.is_alive()):
                return
            if not self.thread.is_alive():
                self.thread = None
        step = snapshot.failed_step or snapshot
        if step.raw is None and self.thread is None:
            return
        if self.thread is None:
            self.path = self.directory / f'action_bars_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}.html'
            self.error = ''
            self.started = now
            self.samples = queue.Queue(maxsize=256)
            self.finish = threading.Event()
            layout = [list(policy.names), policy.low.tolist(), policy.high.tolist()]
            self.thread = threading.Thread(target=self.write, args=(layout,), daemon=True, name='dagger2-bars')
            self.thread.start()
        try:
            self.samples.put_nowait({
                'elapsed_s': round(now - self.started, 6),
                'joint_positions': step.joint_positions,
                'policy_output': step.raw,
                'client_target': step.candidate,
                'command_attempt': step.command,
                'command_confirmation': step.command_confirmation,
                'active': snapshot.active,
                'walking': snapshot.walking,
                'status': snapshot.status,
                'error': snapshot.error,
            })
        except queue.Full:
            self.error = 'Disk nestíhá ukládat pruhy.'
            self.stop()

    def stop(self):
        if self.thread is not None:
            self.finish.set()

    @property
    def status(self):
        if self.error:
            return self.error
        if self.path is None:
            return ''
        if self.thread is not None and self.thread.is_alive():
            return ('Ukládám' if self.finish.is_set() else 'Nahrávám') + ' · ' + self.path.name
        return 'Uloženo · ' + self.path.name

    def close(self):
        self.stop()
        if self.thread is not None:
            self.thread.join(timeout=3.)
            if self.thread.is_alive():
                self.error = 'Ukládání pruhů nedoběhlo. Záznam může být neúplný.'

    def write(self, layout):
        partial = self.path.with_suffix('.html.part')
        trajectory_path = self.path.with_suffix('.trajectory.jsonl')
        partial_trajectory = trajectory_path.with_suffix('.jsonl.part')
        try:
            template = Path(__file__).with_name('bar_replay.html').read_text(encoding='utf-8')
            self.directory.mkdir(parents=True, exist_ok=True)
            with partial.open('x', encoding='utf-8') as file, partial_trajectory.open('x', encoding='utf-8') as trajectory:
                file.write(template)
                file.write(json.dumps(layout).replace('<', '\\u003c') + '\n')
                names, low, high = layout
                trajectory.write(json.dumps({
                    'schema': 'dagger2.action_trajectory.v1',
                    'action_names': names,
                    'joint_position_names': names[:-3],
                    'action_units': ['rad'] * (len(names) - 3) + ['m/s', 'm/s', 'rad/s'],
                    'action_low': low,
                    'action_high': high,
                }, allow_nan=False, separators=(',', ':')) + '\n')
                index = 0
                while not self.finish.is_set() or not self.samples.empty():
                    try:
                        sample = self.samples.get(timeout=.03)
                    except queue.Empty:
                        continue
                    joints, raw = sample['joint_positions'], sample['policy_output']
                    file.write(json.dumps([
                        sample['elapsed_s'], None if joints is None or sample['error'] else joints.round(6).tolist(),
                        None if raw is None or sample['error'] else raw.astype(float).round(6).tolist(),
                        sample['active'], sample['walking'],
                    ], allow_nan=False, separators=(',', ':')) + '\n')
                    for key in ('joint_positions', 'policy_output', 'client_target'):
                        if sample[key] is not None:
                            sample[key] = sample[key].tolist()
                    trajectory.write(json.dumps(dict(step=index, **sample), ensure_ascii=False,
                                                allow_nan=False, separators=(',', ':')) + '\n')
                    index += 1
                file.write('</script>\n')
            partial_trajectory.replace(trajectory_path)
            partial.replace(self.path)
        except (OSError, ValueError) as exc:
            self.error = str(exc)

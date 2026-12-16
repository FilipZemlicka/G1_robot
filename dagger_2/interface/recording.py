"""Bounded background FFV1 recording; input timestamps precede disk I/O."""
import csv
from datetime import datetime
from pathlib import Path
import queue
import threading
import time
from uuid import uuid4

import cv2


class InputVideoRecorder:
    def __init__(self, directory, fps):
        self.directory, self.fps = Path(directory), fps
        self.thread = None
        self.path = None
        self.frames = 0
        self.error = None

    @property
    def writer(self):
        return self.thread

    def check(self):
        if self.error:
            raise RuntimeError('Nahrávání: ' + str(self.error))

    def write(self, frame):
        self.check()
        if self.thread is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.path = self.directory / f'policy_input_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}.avi'
            self.frames = 0
            self.items = queue.Queue(maxsize=32)
            self.finish = threading.Event()
            self.started = time.monotonic()
            self.thread = threading.Thread(target=self._run, args=(frame.shape[:2],), daemon=True, name='dagger2-video')
            self.thread.start()
        try:
            self.items.put_nowait((frame.copy(), time.time(), time.monotonic() - self.started))
        except queue.Full as exc:
            raise RuntimeError('Disk nestíhá nahrávání; fronta 32 snímků se zaplnila.') from exc

    def _run(self, size):
        height, width = size
        writer = None
        try:
            writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'FFV1'), self.fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError('OpenCV nemůže otevřít FFV1 zapisovač.')
            with self.path.with_suffix('.csv').open('w', newline='', encoding='utf-8') as file:
                rows = csv.writer(file)
                rows.writerow(('frame', 'unix_s', 'elapsed_s'))
                while not self.finish.is_set() or not self.items.empty():
                    try:
                        frame, unix, elapsed = self.items.get(timeout=.03)
                    except queue.Empty:
                        continue
                    if frame.shape[:2] != size:
                        raise ValueError('Během nahrávání se změnilo rozlišení.')
                    writer.write(frame)
                    rows.writerow((self.frames, f'{unix:.6f}', f'{elapsed:.6f}'))
                    file.flush()
                    self.frames += 1
        except Exception as exc:
            self.error = exc
        finally:
            if writer is not None:
                writer.release()

    def close(self):
        if self.thread:
            self.finish.set()
            self.thread.join(timeout=5.)
            if self.thread.is_alive():
                raise RuntimeError('Zapisovač videa nedokončil soubor během 5 s.')
            self.thread = None
        error, self.error = self.error, None
        if error:
            raise RuntimeError('Nahrávání: ' + str(error))

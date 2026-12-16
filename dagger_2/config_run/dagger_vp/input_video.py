"""Lossless recordings of the resized images actually passed to the student."""
import csv
from datetime import datetime
from pathlib import Path
import time
from uuid import uuid4

import cv2


class InputVideoRecorder:
    def __init__(self, directory, fps):
        self.directory = Path(directory)
        self.fps = fps
        self.writer = None
        self.timestamps = None
        self.path = None
        self.frames = 0
        self.started = None

    def write(self, frame):
        if self.writer is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            name = f'policy_input_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
            self.path = self.directory / (name + '.avi')
            height, width = frame.shape[:2]
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'FFV1'), self.fps, (width, height))
            if not self.writer.isOpened():
                self.close()
                raise RuntimeError('Nelze otevřít bezztrátový FFV1 zapisovač videa: ' + str(self.path))
            try:
                self.timestamps = self.path.with_suffix('.csv').open('w', newline='', encoding='utf-8')
                self.rows = csv.writer(self.timestamps)
                self.rows.writerow(('frame', 'unix_s', 'elapsed_s'))
            except Exception:
                self.close()
                raise
            self.frames = 0
            self.started = time.monotonic()
        self.writer.write(frame)  # OpenCV BGR; decoding reproduces the RGB input pixels exactly.
        self.rows.writerow((self.frames, f'{time.time():.6f}', f'{time.monotonic() - self.started:.6f}'))
        self.timestamps.flush()
        self.frames += 1

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.timestamps is not None:
            self.timestamps.close()
            self.timestamps = None

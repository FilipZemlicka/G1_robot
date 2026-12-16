"""Run explicitly on a desktop; fake worker, no network or robot commands."""
from pathlib import Path
import queue
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from interface.controls import Controls
from interface.observation import RobotConfig
from interface.runtime import Snapshot
from main import parse_args
from tests.test_pipeline import FakePolicy
from vizualization.gui import DeploymentGUI


def main():
    args = parse_args([])
    config = RobotConfig(args.config)
    policy = FakePolicy(config)
    policy.width, policy.height, policy.device, policy.warmup_s = 640, 360, 'fake', .01
    mailbox = queue.Queue(maxsize=1)
    worker = SimpleNamespace(ident=None, is_alive=lambda: False, stop=threading.Event(), bar_recording=threading.Event())
    controls = Controls()
    app = DeploymentGUI(args, policy, controls, worker, mailbox)
    app.root.withdraw()
    try:
        app.poll()
        assert str(app.walk_button['state']) == 'disabled'
        app.arms_button.invoke()
        app.poll()
        assert str(app.walk_button['state']) == 'normal'
        app.walk_button.invoke()
        image = np.zeros((360, 640, 3), np.uint8)
        image[..., 1] = 120
        joints = np.zeros(31)
        joints[0] = policy.high[0] / 2
        raw = np.zeros(34)
        raw[0] = policy.low[0] * 2  # raw target is limited to the track only for display
        mailbox.put(Snapshot(frame=image, policy_frame=image, raw=raw, joint_positions=joints, interval_s=.01))
        app.poll()
        app.root.update()
        assert len(app.action_rows) == 34
        track, zero, bar, marker = app.action_rows[0]
        canvas = app.action_canvas
        assert canvas.itemcget(bar, 'state') == 'normal'
        assert canvas.itemcget(marker, 'state') == 'normal'
        assert canvas.coords(marker)[0] == canvas.coords(track)[0]
        assert canvas.coords(bar)[2] > canvas.coords(zero)[0]
        assert canvas.itemcget(app.action_rows[-1][2], 'state') == 'hidden'
        assert str(app.start_button['state']) == 'normal'
        app.start_button.invoke()
        assert controls.read().running and controls.read().walking
        app.poll()
        assert str(app.arms_button['state']) == 'disabled'
        app.stop()
        assert not controls.read().running
        app.record_button.invoke()
        assert controls.read().recording
        app.bar_record_button.invoke()
        assert worker.bar_recording.is_set()
        app.bar_record_button.invoke()
        assert not worker.bar_recording.is_set()
        replay = args.record_dir / 'action_bars_example.html'
        with patch('tkinter.filedialog.askopenfilename', return_value=str(replay)):
            with patch('vizualization.gui.webbrowser.open', return_value=True) as open_browser:
                app.open_bar_recording()
                open_browser.assert_called_once_with(replay.as_uri())
        print('GUI OK: camera views, 34 actions, mode selection, start/stop, both recordings; no network.')
    finally:
        app.root.destroy()


if __name__ == '__main__':
    main()

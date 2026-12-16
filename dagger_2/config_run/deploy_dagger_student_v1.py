#!/usr/bin/env python3
"""Desktop deployment of student_model_step_98125.pth on the real G1.

Starts in preview mode. GUI switches enable arms/waist and walking separately.
The historical 31-value observation slice is preserved exactly.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import queue
import sys

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from config_run.dagger_vp.deployment import JointMapping, is_finger, load_layout
from config_run.dagger_vp.student_v1_runtime import Controls, PolicyWorker, StudentController
from config_run.deploy_dagger_real_camera_sim import load_student

DEFAULT_MODEL = Path('/home/student/G1/dagger/model/student_model_step_98125.pth')
DEFAULT_LAYOUT = REPO_ROOT / 'config_run/output/dagger_separate/deployment_layout.json'


class DeploymentGUI:
    def __init__(self, args, layout, controls, mailbox, worker, device):
        import tkinter as tk
        from tkinter import ttk
        from PIL import Image, ImageTk

        self.tk, self.ttk, self.Image, self.ImageTk = tk, ttk, Image, ImageTk
        self.args, self.layout, self.controls = args, layout, controls
        self.mailbox, self.worker = mailbox, worker
        self.closing = False
        self.root = tk.Tk()
        self.root.title('G1 · DAgger student v1')
        self.root.geometry('1400x940')
        self.root.minsize(1100, 760)
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.bind('<Escape>', lambda event: self.stop_motion())
        header = ttk.Frame(self.root, padding=12)
        header.pack(fill='x')
        ttk.Label(header, text='G1 · DAgger student v1', font=('TkDefaultFont', 17, 'bold')).pack(anchor='w')
        ttk.Label(header, text=f'{args.model.name}  |  {device.upper()}  |  RGB + 31 kloubových vstupů → 34 akcí').pack(anchor='w')
        bar = ttk.Frame(self.root, padding=(12, 0, 12, 10))
        bar.pack(fill='x')
        self.motion = tk.BooleanVar(value=controls.read().motion)
        self.walking = tk.BooleanVar(value=controls.read().walking)
        self.motion_button = ttk.Checkbutton(bar, text='Povolit pohyb: paže + pas', variable=self.motion,
                                             command=self.change_motion)
        self.motion_button.pack(side='left', padx=(0, 20))
        self.walk_button = ttk.Checkbutton(bar, text='Povolit chůzi', variable=self.walking, command=self.change_walking)
        self.walk_button.pack(side='left')
        tk.Button(bar, text='VYPNOUT POHYB  [Esc]', command=self.stop_motion, bg='#b82f3c', fg='white',
                  activebackground='#8c2030', font=('TkDefaultFont', 11, 'bold'), padx=16, pady=7).pack(side='right')
        speedbar = ttk.Frame(self.root, padding=(12, 0, 12, 10))
        speedbar.pack(fill='x')
        self.speed_values = []
        for label, value in (('Paže [rad/s]', args.max_joint_speed), ('Pas [rad/s]', args.max_waist_speed),
                             ('Virtuální prsty [rad/s]', args.finger_speed)):
            ttk.Label(speedbar, text=label).pack(side='left', padx=(0, 6))
            variable = tk.StringVar(value=str(value))
            self.speed_values.append(variable)
            ttk.Spinbox(speedbar, from_=0, to=10, increment=.1, textvariable=variable, width=6).pack(side='left', padx=(0, 14))
        ttk.Button(speedbar, text='Použít rychlosti', command=self.apply_speeds).pack(side='left')
        ttk.Label(speedbar, text='0 = bez klientského limitu; limity NX zůstávají.').pack(side='left', padx=12)
        recordbar = ttk.Frame(self.root, padding=(12, 0, 12, 10))
        recordbar.pack(fill='x')
        self.recording = tk.BooleanVar(value=controls.read().recording)
        self.record_button = ttk.Checkbutton(recordbar, text='Nahrávat vstup neuronky', variable=self.recording,
                                             command=lambda: self.controls.update(recording=self.recording.get()))
        self.record_button.pack(side='left', padx=(0, 12))
        self.record_status = tk.StringVar(value=f'Video + časové značky: {args.record_dir}')
        ttk.Label(recordbar, textvariable=self.record_status, wraplength=1000).pack(side='left')
        self.status = tk.StringVar(value='NÁHLED — pohyb je při spuštění vypnutý.' if not args.enable_robot else 'Čekám na vstupy před aktivací…')
        self.status_label = tk.Label(self.root, textvariable=self.status, anchor='w', padx=12, pady=8,
                                     bg='#e3eff6', fg='#173d59', font=('TkDefaultFont', 11, 'bold'))
        self.status_label.pack(fill='x')
        main = ttk.Panedwindow(self.root, orient='horizontal')
        main.pack(fill='both', expand=True, padx=12, pady=10)
        left, right = ttk.Frame(main), ttk.Frame(main)
        main.add(left, weight=2)
        main.add(right, weight=3)
        ttk.Label(left, text='D455 · zdrojový obraz', font=('TkDefaultFont', 11, 'bold')).pack(anchor='w')
        self.camera_label = ttk.Label(left, text='Čekám na kameru…', anchor='center')
        self.camera_label.pack(fill='both', expand=True, pady=6)
        ttk.Label(left, text=f'Přesný vstup policy · RGB {layout["image"]["width"]} × {layout["image"]["height"]}').pack(anchor='w')
        self.policy_label = ttk.Label(left, anchor='center')
        self.policy_label.pack(pady=6)
        ttk.Label(left, text='Historický vstup zachován: pravé prsty ani dvě osy\npravého zápěstí nejsou ve vstupu sítě.\nPrsty jsou virtuální a nikdy se neposílají na hardware.',
                  justify='left').pack(anchor='w', pady=8)
        ttk.Label(right, text='Akce · klouby [rad], chůze [m/s, m/s, rad/s]', font=('TkDefaultFont', 11, 'bold')).pack(anchor='w')
        ttk.Label(right, text='Návrh policy → ořez + rychlostní limit → potvrzení serveru.\nPotvrzený cíl není měření skutečné polohy.', justify='left').pack(anchor='w', pady=5)
        table_frame = ttk.Frame(right)
        table_frame.pack(fill='both', expand=True)
        self.table = ttk.Treeview(table_frame, columns=('name', 'raw', 'next', 'sent', 'state'), show='headings', height=34)
        for key, title, width in (('name', 'Akce', 220), ('raw', 'Policy', 85), ('next', 'Příští cíl', 85),
                                   ('sent', 'Posl. potvrzeno', 105), ('state', 'Použití', 105)):
            self.table.heading(key, text=title)
            self.table.column(key, width=width, minwidth=60, stretch=key in ('name', 'state'), anchor='w' if key in ('name', 'state') else 'e')
        scroll = ttk.Scrollbar(table_frame, orient='vertical', command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side='left', fill='both', expand=True)
        scroll.pack(side='right', fill='y')
        self.table.tag_configure('virtual', foreground='#74787e')
        self.table.tag_configure('waist', foreground='#764193')
        self.table.tag_configure('walking', foreground='#14637d')
        for index, name in enumerate(layout['action_names']):
            tag = 'virtual' if is_finger(name) else 'waist' if name.startswith('waist_') else 'walking' if name.startswith('walk_') else ''
            self.table.insert('', 'end', iid=str(index), values=(name.removesuffix('_joint'), '—', '—', '—', 'virtuální' if is_finger(name) else 'náhled'), tags=(tag,))
        self.metrics = tk.StringVar(value=f'Cílová frekvence: {1/worker.controller.period:g} Hz  |  žádné cíle se zatím neposlaly.')
        ttk.Label(self.root, textvariable=self.metrics, padding=(12, 3)).pack(fill='x')
        ttk.Label(self.root, text='Vypnutí pohybu ukončí session; předchozí již odeslaný příkaz může dobíhat. Toto tlačítko nenahrazuje nouzové zastavení robota.',
                  padding=(12, 3, 12, 10)).pack(fill='x')
        self.root.after(60, self.poll)

    def change_motion(self):
        self.controls.update(motion=self.motion.get())
        if not self.motion.get():
            self.walking.set(False)
            self.status.set('Vypínám pohyb a uvolňuji session…')

    def change_walking(self):
        self.controls.update(walking=self.walking.get())

    def stop_motion(self):
        self.controls.update(motion=False)
        self.motion.set(False)
        self.walking.set(False)
        self.status.set('Vypínám pohyb a uvolňuji session…')

    def apply_speeds(self):
        try:
            arm, waist, finger = (float(v.get().replace(',', '.')) for v in self.speed_values)
            self.controls.update(arm_speed=arm, waist_speed=waist, finger_speed=finger)
        except ValueError as exc:
            self.status.set(f'Neplatné rychlosti: {exc}')

    def show_image(self, label, bgr, size, nearest=False):
        image = self.Image.fromarray(np.ascontiguousarray(bgr[..., ::-1]))
        if nearest:
            scale = min(size[0] / image.width, size[1] / image.height)
            image = image.resize((round(image.width * scale), round(image.height * scale)), self.Image.Resampling.NEAREST)
        else:
            image.thumbnail(size, self.Image.Resampling.LANCZOS)
        photo = self.ImageTk.PhotoImage(image)
        label.configure(image=photo, text='')
        label.image = photo

    @staticmethod
    def number(values, index):
        return '—' if values is None or not np.isfinite(values[index]) else f'{values[index]:+.4f}'

    def poll(self):
        settings = self.controls.read()
        ended = getattr(self.worker, 'ident', None) is not None and not self.worker.is_alive()
        if ended:
            if settings.motion:
                settings = self.controls.update(motion=False)
            self.motion_button.configure(state='disabled')
        self.motion.set(settings.motion)
        self.walking.set(settings.walking)
        self.recording.set(settings.recording)
        self.record_button.configure(state='disabled' if ended or self.closing else 'normal')
        self.walk_button.configure(state='normal' if settings.motion and not self.closing and not ended else 'disabled')
        snapshot = None
        while True:
            try:
                snapshot = self.mailbox.get_nowait()
            except queue.Empty:
                break
        if snapshot is not None:
            if snapshot.recording_path:
                state = 'NAHRÁVÁM' if snapshot.recording else 'Uloženo'
                self.record_status.set(f'{state} · {snapshot.recording_frames} snímků · {snapshot.recording_path}')
            settings = self.controls.read()
            stopping = snapshot.active and not settings.motion
            if not self.closing:
                self.status.set('Vypínám pohyb a uvolňuji session…' if stopping else snapshot.status)
            color = '#f8e0e1' if snapshot.error else '#def2e4' if snapshot.active and not stopping else '#e3eff6'
            self.status_label.configure(bg=color)
            if snapshot.frame is not None:
                self.show_image(self.camera_label, snapshot.frame, (520, 350))
                self.show_image(self.policy_label, snapshot.policy_frame, (256, 256), nearest=True)
            for index, name in enumerate(self.layout['action_names']):
                if is_finger(name):
                    use = 'virtuální'
                elif stopping:
                    use = 'vypínání'
                elif name.startswith('walk_'):
                    use = 'chůze ON' if snapshot.walking and settings.walking else 'chůze OFF'
                else:
                    use = 'odesílání' if snapshot.active else 'náhled'
                old = self.table.item(str(index), 'values')
                confirmed = old[3] if snapshot.confirmed is None else self.number(snapshot.confirmed, index)
                self.table.item(str(index), values=(name.removesuffix('_joint'), self.number(snapshot.raw, index),
                                                   self.number(snapshot.candidate, index), confirmed, use))
            age = '—' if snapshot.telemetry_age_s is None else f'{snapshot.telemetry_age_s:.3f} s'
            self.metrics.set(f'Cyklus: {snapshot.cycle_s*1000:.1f} ms  |  cíl: {self.worker.controller.period*1000:.1f} ms  |  stáří kloubů: {age}')
        if self.closing and not self.worker.is_alive():
            self.root.destroy()
            return
        self.root.after(60, self.poll)

    def close(self):
        self.closing = True
        self.stop_motion()
        self.status.set('Zavírám program; ukončuji řídicí session…')
        self.worker.stop.set()

    def run(self):
        self.worker.start()
        self.root.mainloop()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--layout', type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument('--server-url', default='http://192.168.124.101:8080')
    parser.add_argument('--client-dir', type=Path, default=Path('/home/student/G1/server_v8/pc_server'))
    parser.add_argument('--motion', '--enable-robot', dest='enable_robot', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--walking', '--enable-walking', dest='enable_walking', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--max-joint-speed', type=float, default=.5)
    parser.add_argument('--max-waist-speed', type=float, default=.2)
    parser.add_argument('--finger-speed', type=float, default=2.)
    parser.add_argument('--hz', type=float)
    parser.add_argument('--joint-map', type=Path)
    parser.add_argument('--command-timeout', type=float, default=.5)
    parser.add_argument('--camera-timeout', type=float, default=.3)
    parser.add_argument('--camera-startup-timeout', type=float, default=10.)
    parser.add_argument('--max-data-age', type=float, default=.5)
    parser.add_argument('--self-collision', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--enable-camera-stream', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--duration', type=float, default=0.)
    parser.add_argument('--record-input', action=argparse.BooleanOptionalAction, default=False,
                        help='Record the resized network input as lossless AVI plus frame timestamps')
    parser.add_argument('--record-dir', type=Path, default=REPO_ROOT / 'config_run/output/student_v1_videos')
    parser.add_argument('--check-model', action='store_true', help='Validate the real checkpoint and run one dummy inference; no GUI or network')
    args = parser.parse_args()
    args.waist_route = 'keyword'
    positive = [args.command_timeout, args.camera_timeout, args.camera_startup_timeout, args.max_data_age]
    if args.hz is not None:
        positive.append(args.hz)
    if any(not np.isfinite(x) or x <= 0 for x in positive):
        parser.error('Frequencies and timeouts must be positive and finite')
    if any(not np.isfinite(x) or x < 0 for x in (args.max_joint_speed, args.max_waist_speed, args.finger_speed, args.duration)):
        parser.error('Speeds and duration must be nonnegative and finite')
    if args.enable_walking and not args.enable_robot:
        parser.error('--walking requires --motion; walking starts disabled in the GUI')
    return args


def load_policy(args):
    layout = load_layout(args.layout)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, actions, joints = load_student(args.model, device)
    if (actions, joints) != (len(layout['action_names']), len(layout['input_joint_names'])):
        raise ValueError('Model dimensions do not match the training layout')
    with torch.inference_mode():
        result = model(torch.zeros(1, 3, layout['image']['height'], layout['image']['width'], device=device),
                       torch.zeros(1, joints, device=device))
    if result.shape != (1, actions) or not torch.isfinite(result).all():
        raise ValueError('Invalid model output during warmup')
    return layout, model, device


def main():
    args = parse_args()
    layout, model, device = load_policy(args)
    if args.check_model:
        print(f'OK: {args.model}\nInput: RGB + {len(layout["input_joint_names"])} joints; output: {len(layout["action_names"])} actions; device: {device}')
        return
    controls = Controls(args.max_joint_speed, args.max_waist_speed, args.finger_speed, args.enable_robot,
                        args.enable_walking, recording=args.record_input)
    mapping = JointMapping(yaml.safe_load(args.joint_map.read_text()) if args.joint_map else {})
    controller = StudentController(args, layout, model, device, controls, mapping)
    mailbox = queue.Queue(maxsize=1)
    worker = PolicyWorker(args, controller, mailbox)
    app = DeploymentGUI(args, layout, controls, mailbox, worker, device)
    try:
        app.run()
    finally:
        controls.update(motion=False)
        worker.stop.set()
        if worker.is_alive():
            worker.join(timeout=args.camera_startup_timeout + 2)


if __name__ == '__main__':
    main()

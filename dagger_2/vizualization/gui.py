"""Desktop operator interface. Only the worker owns robot I/O."""
import queue
from pathlib import Path
import webbrowser

import numpy as np


class DeploymentGUI:
    ACTION_ROW_HEIGHT = 23

    def __init__(self, args, policy, controls, worker, mailbox):
        import tkinter as tk
        from tkinter import ttk
        from PIL import Image, ImageTk

        self.tk, self.Image, self.ImageTk = tk, Image, ImageTk
        self.args, self.policy, self.controls = args, policy, controls
        self.worker, self.mailbox = worker, mailbox
        self.closing = False
        self.sensor_ready = False
        self.last_active = False
        self.root = tk.Tk()
        self.root.title('G1 · DAgger 2 · rekurentní student')
        self.root.geometry('1450x1000')
        self.root.minsize(1100, 800)
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.bind('<Escape>', lambda event: self.stop())
        header = ttk.Frame(self.root, padding=10)
        header.pack(fill='x')
        ttk.Label(header, text='DAgger 2 · ResNet-18 + GRU', font=('TkDefaultFont', 17, 'bold')).pack(anchor='w')
        ttk.Label(header, text=f'{args.checkpoint.name} | {policy.device} | RGB {policy.width}×{policy.height} + 43 q + 43 dq + IMU + předchozí akce').pack(anchor='w')
        ttk.Label(header, text='Kolizní filtr externí session: ' + ('ZAPNUTÝ' if args.self_collision else 'VYPNUTÝ')).pack(anchor='w')
        bar = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        bar.pack(fill='x')
        self.arms = tk.BooleanVar(value=False)
        self.walking = tk.BooleanVar(value=False)
        self.arms_button = ttk.Checkbutton(bar, text='Řídit paže + pas', variable=self.arms, command=self.change_mode)
        self.arms_button.pack(side='left', padx=(0, 20))
        self.walk_button = ttk.Checkbutton(bar, text='Řídit také chůzi', variable=self.walking, command=self.change_mode)
        self.walk_button.pack(side='left', padx=(0, 20))
        self.start_button = ttk.Button(bar, text='SPUSTIT ŘÍZENÍ POLICY', command=self.start)
        self.start_button.pack(side='left')
        tk.Button(bar, text='ZASTAVIT ŘÍZENÍ [Esc]', command=self.stop, bg='#b82f3c', fg='white',
                  padx=14, pady=6, font=('TkDefaultFont', 11, 'bold')).pack(side='right')
        parameters = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        parameters.pack(fill='x')
        self.parameters = {}
        for key, text, value in [('divide_x', 'Dělič vpřed', 1), ('divide_y', 'Dělič do boku', 1),
                                  ('divide_yaw', 'Dělič otáčení', 1), ('arm_speed', 'Paže rad/s', args.arm_speed),
                                  ('waist_speed', 'Pas rad/s', args.waist_speed), ('finger_speed', 'Prsty rad/s', args.finger_speed)]:
            ttk.Label(parameters, text=text).pack(side='left', padx=(0, 4))
            variable = tk.StringVar(value=str(value))
            self.parameters[key] = variable
            ttk.Spinbox(parameters, from_=1 if key.startswith('divide') else 0, to=100,
                        increment=.1, textvariable=variable, width=5).pack(side='left', padx=(0, 10))
        ttk.Button(parameters, text='Použít', command=self.apply_parameters).pack(side='left')
        recordbar = ttk.Frame(self.root, padding=(10, 0, 10, 6))
        recordbar.pack(fill='x')
        self.recording = tk.BooleanVar(value=controls.read().recording)
        self.record_button = ttk.Checkbutton(recordbar, text='Nahrávat vstup policy', variable=self.recording,
                                             command=lambda: controls.update(recording=self.recording.get()))
        self.record_button.pack(side='left', padx=(0, 15))
        self.record_status = tk.StringVar(value=str(args.record_dir))
        ttk.Label(recordbar, textvariable=self.record_status, wraplength=1080).pack(side='left')
        self.status = tk.StringVar(value='Načteno; čekám na kameru a telemetrii. Pohyb je vypnutý.')
        self.status_label = tk.Label(self.root, textvariable=self.status, anchor='w', padx=10, pady=8,
                                     wraplength=1380, bg='#e3eff6', font=('TkDefaultFont', 11, 'bold'))
        self.status_label.pack(fill='x')
        self.fault = tk.StringVar(value='')
        ttk.Label(self.root, textvariable=self.fault, foreground='#a02030', wraplength=1380,
                  padding=(10, 0)).pack(fill='x')
        main = ttk.Panedwindow(self.root, orient='horizontal')
        main.pack(fill='both', expand=True, padx=10, pady=8)
        left, right = ttk.Frame(main), ttk.Frame(main)
        main.add(left, weight=2)
        main.add(right, weight=3)
        ttk.Label(left, text='D455 · zdrojový obraz').pack(anchor='w')
        self.camera_label = ttk.Label(left, text='Čekám na obraz…')
        self.camera_label.pack(fill='both', expand=True)
        ttk.Label(left, text=f'Vstup policy · RGB {policy.width} × {policy.height}').pack(anchor='w')
        self.policy_label = ttk.Label(left)
        self.policy_label.pack(fill='both', expand=True)
        ttk.Label(left, text='Prsty obou rukou jsou virtuální.\nZměna režimu: zastavit → vybrat → spustit.\nRychlost 0 = bez klientského limitu; limity serveru zůstávají.', justify='left').pack(anchor='w', pady=6)
        self.build_action_bars(right, ttk)
        self.metrics = tk.StringVar(value=f'Trénink: {1/policy.period:g} Hz | warmup: {policy.warmup_s*1000:.1f} ms')
        ttk.Label(self.root, textvariable=self.metrics, padding=(10, 4), wraplength=1400).pack(fill='x')
        ttk.Label(self.root, text='Stop uvolní externí řízení; robot může dále regulovat postoj. Nejde o nouzové zastavení.',
                  padding=(10, 0, 10, 8)).pack(fill='x')
        self.root.after(60, self.poll)

    def change_mode(self):
        try:
            settings = self.controls.update(arms=self.arms.get(), walking=self.walking.get())
            self.walking.set(settings.walking)
        except ValueError as exc:
            self.status.set(str(exc))

    def apply_parameters(self):
        try:
            self.controls.update(**{key: float(value.get().replace(',', '.')) for key, value in self.parameters.items()})
            return True
        except ValueError as exc:
            self.status.set('Neplatné parametry: ' + str(exc))
            return False

    def start(self):
        if self.apply_parameters():
            try:
                self.controls.update(running=True)
                self.status.set('Aktivuji WalkingArms; čekám na potvrzení…')
            except ValueError as exc:
                self.status.set(str(exc))

    def stop(self):
        self.controls.update(running=False)
        self.status.set('Zastavuji policy, uvolňuji řízení a resetuji GRU…')

    def show_image(self, label, bgr):
        image = self.Image.fromarray(np.ascontiguousarray(bgr[..., ::-1]))
        resampling = getattr(self.Image, 'Resampling', self.Image)
        image.thumbnail((530, 280), resampling.LANCZOS)
        photo = self.ImageTk.PhotoImage(image)
        label.configure(image=photo, text='')
        label.image = photo

    def build_action_bars(self, parent, ttk):
        ttk.Label(parent, text='Poloha kloubů [rad] a povely chůze').pack(anchor='w')
        actions = ttk.Frame(parent, padding=(0, 4))
        actions.pack(fill='x')
        self.record_bars = self.tk.BooleanVar(value=self.worker.bar_recording.is_set())
        self.bar_record_button = ttk.Checkbutton(actions, text='Nahrávat pruhy', variable=self.record_bars,
                                                 command=self.toggle_bar_recording)
        self.bar_record_button.pack(side='left', padx=(0, 12))
        ttk.Button(actions, text='Přehrát záznam…', command=self.open_bar_recording).pack(side='left')
        self.bar_record_status = self.tk.StringVar()
        ttk.Label(parent, textvariable=self.bar_record_status, wraplength=480).pack(anchor='w')
        legend = ttk.Frame(parent, padding=(0, 4))
        legend.pack(fill='x')
        ttk.Label(legend, text='▬  Aktuální poloha', foreground='#187648').pack(side='left', padx=(0, 18))
        ttk.Label(legend, text='│  Cíl policy', foreground='#bd2437').pack(side='left')

        frame = ttk.Frame(parent)
        frame.pack(fill='both', expand=True)
        canvas = self.tk.Canvas(frame, width=530, bg='#ffffff', highlightthickness=0, borderwidth=0)
        self.action_canvas = canvas
        scroll = ttk.Scrollbar(frame, orient='vertical', command=canvas.yview)
        scroll.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        canvas.configure(yscrollcommand=scroll.set, yscrollincrement=self.ACTION_ROW_HEIGHT,
                         scrollregion=(0, 0, 0, self.ACTION_ROW_HEIGHT * len(self.policy.names)))
        canvas.bind('<Button-4>', lambda event: canvas.yview_scroll(-3, 'units'))
        canvas.bind('<Button-5>', lambda event: canvas.yview_scroll(3, 'units'))
        canvas.bind('<MouseWheel>', lambda event: canvas.yview_scroll(-3 if event.delta > 0 else 3, 'units'))

        self.action_snapshot = None
        self.action_rows = []
        walk_labels = ('Vpřed [m/s]', 'Do strany [m/s]', 'Otáčení [rad/s]')
        joint_count = len(self.policy.names) - len(walk_labels)
        for index, name in enumerate(self.policy.names):
            y = (index + .5) * self.ACTION_ROW_HEIGHT
            label = name.removesuffix('_joint') if index < joint_count else walk_labels[index - joint_count]
            canvas.create_text(8, y, text=label, anchor='w',
                               fill='#734695' if '_hand_' in name else '#253341')
            track = canvas.create_rectangle(0, 0, 0, 0, fill='#e8edf2', outline='')
            zero = canvas.create_line(0, 0, 0, 0, fill='#8392a0')
            bar = canvas.create_rectangle(0, 0, 0, 0, fill='#23945d', outline='', state='hidden')
            marker = canvas.create_line(0, 0, 0, 0, fill='#bd2437', width=3, state='hidden')
            self.action_rows.append((track, zero, bar, marker))
        canvas.bind('<Configure>', lambda event: self.draw_action_bars())

    def toggle_bar_recording(self):
        if self.record_bars.get():
            self.worker.bar_recording.set()
            self.bar_record_status.set('Čekám na první vzorek…')
        else:
            self.worker.bar_recording.clear()

    def open_bar_recording(self):
        from tkinter import filedialog, messagebox

        directory = Path(self.args.record_dir)
        path = filedialog.askopenfilename(parent=self.root, title='Přehrát záznam pruhů',
                                          initialdir=str(directory if directory.is_dir() else directory.parent),
                                          filetypes=[('Záznam pruhů', 'action_bars_*.html')])
        if path and not webbrowser.open(Path(path).resolve().as_uri()):
            messagebox.showerror('Přehrát záznam pruhů', f'Otevři soubor v prohlížeči:\n{path}', parent=self.root)

    def draw_action_bars(self):
        canvas = self.action_canvas
        start = 205
        end = max(start + 1, canvas.winfo_width() - 12)
        snapshot = self.action_snapshot
        joints = None if snapshot is None else snapshot.joint_positions
        targets = None if snapshot is None else snapshot.raw
        for index, (track, zero, bar, marker) in enumerate(self.action_rows):
            y = (index + .5) * self.ACTION_ROW_HEIGHT
            low, high = float(self.policy.low[index]), float(self.policy.high[index])
            scale = (end - start) / (high - low)
            origin = start + (min(high, max(low, 0.)) - low) * scale
            canvas.coords(track, start, y - 5, end, y + 5)
            canvas.coords(zero, origin, y - 7, origin, y + 7)
            if joints is not None and index < len(joints) and np.isfinite(joints[index]):
                current = start + (min(high, max(low, joints[index])) - low) * scale
                canvas.coords(bar, max(start, min(origin, current) - 1), y - 4,
                              min(end, max(origin, current) + 1), y + 4)
                canvas.itemconfigure(bar, state='normal')
            else:
                canvas.itemconfigure(bar, state='hidden')
            if targets is not None and np.isfinite(targets[index]):
                target = start + (min(high, max(low, targets[index])) - low) * scale
                canvas.coords(marker, target, y - 8, target, y + 8)
                canvas.itemconfigure(marker, state='normal')
            else:
                canvas.itemconfigure(marker, state='hidden')

    def poll(self):
        snapshot = None
        while True:
            try:
                snapshot = self.mailbox.get_nowait()
            except queue.Empty:
                break
        if snapshot is not None:
            self.fault.set('Poslední chyba: ' + snapshot.fault if snapshot.fault else '')
            settings = self.controls.read()
            self.sensor_ready = snapshot.frame is not None and not snapshot.error
            self.last_active = snapshot.active
            stopping = snapshot.active and not settings.running
            if not self.closing:
                self.status.set('Zastavuji a uvolňuji řízení…' if stopping else snapshot.status)
            self.status_label.configure(bg='#f8e0e1' if snapshot.error else '#def2e4' if snapshot.active and not stopping else '#e3eff6')
            if snapshot.frame is not None:
                self.show_image(self.camera_label, snapshot.frame)
            if snapshot.policy_frame is not None:
                self.show_image(self.policy_label, snapshot.policy_frame)
            self.action_snapshot = snapshot
            self.draw_action_bars()
            if snapshot.raw is not None:
                hz = 1 / snapshot.interval_s if snapshot.interval_s > 0 else 0
                slow = ' | NESTÍHÁ TRÉNINKOVOU PERIODU' if snapshot.cycle_s > self.policy.period * 1.2 else ''
                self.metrics.set(f'Cyklus {snapshot.cycle_s*1000:.1f} ms | kroky {hz:.1f} Hz | trénink {1/self.policy.period:g} Hz | '
                                 f'telemetrie {snapshot.telemetry_age_s*1000:.0f} ms | příjem kamery {snapshot.camera_age_s*1000:.0f} ms{slow}')
            if snapshot.recording_path:
                self.record_status.set(f'{"NAHRÁVÁM" if snapshot.recording else "Uloženo"} · {snapshot.recording_frames} snímků · {snapshot.recording_path}')
            if snapshot.bar_recording_status:
                self.bar_record_status.set(snapshot.bar_recording_status)
        settings = self.controls.read()
        ended = self.worker.ident is not None and not self.worker.is_alive()
        locked = settings.running or self.last_active or self.closing or ended
        self.arms.set(settings.arms)
        self.walking.set(settings.walking)
        self.recording.set(settings.recording)
        self.arms_button.configure(state='disabled' if locked else 'normal')
        self.walk_button.configure(state='normal' if settings.arms and not locked else 'disabled')
        self.start_button.configure(state='normal' if settings.arms and self.sensor_ready and not locked else 'disabled')
        self.record_button.configure(state='disabled' if ended or self.closing else 'normal')
        self.record_bars.set(self.worker.bar_recording.is_set())
        self.bar_record_button.configure(state='disabled' if ended or self.closing else 'normal')
        if self.closing and not self.worker.is_alive():
            self.root.destroy()
            return
        self.root.after(60, self.poll)

    def close(self):
        self.closing = True
        self.stop()
        self.worker.stop.set()

    def run(self):
        self.worker.start()
        self.root.mainloop()

"""Stateful one-robot inference, using the original recurrent architecture."""
from pathlib import Path
import time

import numpy as np
import torch

from config_run.dagger_recurrent.student_net import RecurrentVisionStudent
from config_run.student_vision import preprocess_student_rgb
from interface.sensors import MOTOR_NAMES


class StudentPolicy:
    def __init__(self, checkpoint, config, device='auto', cpu_threads=2):
        torch.set_num_threads(cpu_threads)
        self.device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device)
        payload = torch.load(Path(checkpoint), map_location='cpu', weights_only=True)
        if payload.get('format') != 'chairman_recurrent_v2':
            raise ValueError('Je vyžadován checkpoint chairman_recurrent_v2.')
        self.meta = payload['metadata']
        self.names = list(self.meta['action_names'])
        self.joint_names = list(self.meta['joint_names'])
        expected_joints = set(n + '_joint' for n in MOTOR_NAMES) | set(n for n in config.defaults if '_hand_' in n)
        expected_actions = [n + '_joint' for n in MOTOR_NAMES if not any(s in n for s in ('hip_', 'knee', 'ankle_'))]
        expected_actions += [n for side in ('left', 'right') for n in self.joint_names if n.startswith(side + '_hand_')]
        expected_actions += ['walk_vx', 'walk_vy', 'walk_yaw_rate']
        if len(self.joint_names) != 43 or set(self.joint_names) != expected_joints:
            raise ValueError('Checkpoint musí popisovat všech 43 unikátních kloubů.')
        if len(self.names) != 34 or self.names != expected_actions:
            raise ValueError('Nepodporované pořadí 34 akcí checkpointu.')
        if (self.meta.get('imu_layout') != 'body_angular_velocity_xyz_projected_gravity_xyz'
                or self.meta.get('imu_body_name') != 'imu_in_pelvis'):
            raise ValueError('Nepodporovaná konvence IMU checkpointu.')
        if self.meta.get('image_preprocessing') != 'center_crop_to_aspect_area_resize_rgb_v2':
            raise ValueError('Nepodporovaný RGB preprocessing checkpointu.')
        channels, self.height, self.width = self.meta['image_shape']
        self.period = float(self.meta['control_dt'])
        if channels != 3 or min(self.height, self.width) < 32 or not np.isfinite(self.period) or self.period <= 0:
            raise ValueError('Neplatné rozlišení/perioda checkpointu.')
        kwargs = dict(self.meta['model_kwargs'])
        kwargs['pretrained_visual'] = False  # weights are complete; never download on deployment
        # This checkpoint option controls visual compute precision. The deploy
        # network runs in FP32 and loads the original weights strictly.
        kwargs.pop('visual_bfloat16', None)
        if kwargs.get('num_joints') != 43:
            raise ValueError('Nesouhlasí rozměr modelu a joint_names.')
        self.model = RecurrentVisionStudent(**kwargs).to(self.device)
        self.model.load_state_dict(payload['student_state_dict'], strict=True)
        self.model.eval()
        if (not torch.isfinite(self.model.proprio_std).all() or (self.model.proprio_std <= 0).any()
                or not torch.isfinite(self.model.proprio_mean).all()
                or not torch.isfinite(self.model.image_std).all() or (self.model.image_std <= 0).any()):
            raise ValueError('Neplatné normalizační buffery modelu.')
        self.low = np.array([config.limits[n][0] for n in self.names[:-3]] + list(-config.walk_max), np.float32)
        self.high = np.array([config.limits[n][1] for n in self.names[:-3]] + list(config.walk_max), np.float32)
        self.reset()
        # Warm up on synthetic inputs, then discard all synthetic state.
        started = time.monotonic()
        self.predict(np.zeros((self.height, self.width, 3), np.uint8), np.zeros(43), np.zeros(43), np.array([0, 0, 0, 0, 0, -1]))
        self.warmup_s = time.monotonic() - started
        self.reset()

    def reset(self):
        self.hidden = self.model.initial_hidden(1)
        self.previous = np.zeros(34, np.float32)
        self.reset_next = True

    def accept(self, executed):
        value = np.asarray(executed, np.float32)
        if value.shape != (34,) or not np.isfinite(value).all():
            raise ValueError('Neplatná předchozí aplikovaná akce.')
        self.previous = value.copy()

    @torch.inference_mode()
    def predict(self, frame, q, dq, imu):
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError('Kamera musí poskytovat uint8 BGR.')
        rgb = torch.from_numpy(np.ascontiguousarray(frame[..., ::-1]))[None]
        pixels = preprocess_student_rgb(rgb, device=self.device, output_size=(self.height, self.width))
        tensors = []
        for value, size in ((q, 43), (dq, 43), (imu, 6), (self.previous, 34)):
            array = np.asarray(value, np.float32)
            if array.shape != (size,) or not np.isfinite(array).all():
                raise ValueError('Neplatný senzorový vstup modelu.')
            tensors.append(torch.as_tensor(array, device=self.device)[None])
        actions, hidden = self.model(pixels.float() / 255., *tensors, hidden=self.hidden,
                                     reset_mask=torch.tensor([self.reset_next], device=self.device))
        raw = actions[0].cpu().numpy()
        if raw.shape != (34,) or not np.isfinite(raw).all() or not torch.isfinite(hidden).all():
            raise RuntimeError('Model vrátil neplatné akce nebo GRU stav.')
        self.hidden, self.reset_next = hidden.detach(), False
        # Unannotated, exact post-crop/resize pixels for GUI/recording (OpenCV BGR).
        policy_bgr = np.ascontiguousarray(pixels[0].permute(1, 2, 0).cpu().numpy()[..., ::-1])
        return raw.copy(), np.clip(raw, self.low, self.high), policy_bgr

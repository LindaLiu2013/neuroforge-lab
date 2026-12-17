"""Minimal, headless Shadow Hand actuator probe, not a grasping benchmark."""
from pathlib import Path

import mujoco
import numpy as np

from tufe.domain import ObserverSpec
from tufe.robotics.interactive import StepResult


class JointMeanObserver(ObserverSpec):
    def __init__(self):
        super().__init__('joint_mean', 'Average normalized actuator setpoint')

    def discretize(self, raw):
        return f'b{int(np.clip(float(raw) * 16, 0, 15)):02d}'


class ObjectHeightObserver(ObserverSpec):
    def __init__(self):
        super().__init__('object_height', 'Object world height')

    def discretize(self, raw):
        return f'b{int(np.clip((float(raw) + 0.5) * 8, 0, 15)):02d}'


class ShadowHandProbe:
    """Controls actuator setpoints in a MuJoCo scene through three crude actions.

    Actions are hold/increase/decrease the normalized setpoints by a fixed
    increment. The names do not imply coordinated closing or grasping.
    Viability only checks finite simulation state and is not a task success or
    physical safety metric. Run headless; do not use with real hardware.
    """
    action_count = 3

    def __init__(self, scene_path, *, max_steps=200, frames_per_step=5):
        self.model = mujoco.MjModel.from_xml_path(str(Path(scene_path)))
        self.data = mujoco.MjData(self.model)
        if self.model.nu < 1 or not np.all(self.model.actuator_ctrllimited):
            raise ValueError('model requires bounded actuators')
        self.object_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'object')
        if self.object_id < 0 or max_steps < 1 or frames_per_step < 1:
            raise ValueError('scene object and positive step limits required')
        self.max_steps, self.frames_per_step = max_steps, frames_per_step
        self._done = True

    def _observation(self):
        return {'joint_mean': float(self.targets.mean()),
                'object_height': float(self.data.xpos[self.object_id, 2])}

    def reset(self, seed):
        # No randomization yet; seed is accepted for API consistency only.
        del seed
        mujoco.mj_resetData(self.model, self.data)
        self.targets = np.full(self.model.nu, 0.5)
        self.data.ctrl[:] = self.model.actuator_ctrlrange[:, 0] + self.targets * np.ptp(self.model.actuator_ctrlrange, axis=1)
        mujoco.mj_forward(self.model, self.data)
        self.steps, self._done = 0, False
        return self._observation()

    def step(self, action):
        if self._done:
            raise RuntimeError('reset required before stepping')
        if not isinstance(action, int) or isinstance(action, bool) or action not in (0, 1, 2):
            raise ValueError('invalid action')
        self.targets = np.clip(self.targets + (0.05 if action == 1 else -0.05 if action == 2 else 0), 0, 1)
        self.data.ctrl[:] = self.model.actuator_ctrlrange[:, 0] + self.targets * np.ptp(self.model.actuator_ctrlrange, axis=1)
        for _ in range(self.frames_per_step):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        viable = bool(np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all())
        self._done = not viable or self.steps >= self.max_steps
        return StepResult(self._observation(), viable, terminated=not viable,
                          truncated=self.steps >= self.max_steps)

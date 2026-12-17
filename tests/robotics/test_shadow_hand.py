from pathlib import Path

import pytest

pytest.importorskip('mujoco')

from tufe import TUFEAgent
from tufe.robotics.interactive import SimulatedHandDomain
from tufe.robotics.simulation.shadow_hand import (
    JointMeanObserver,
    ObjectHeightObserver,
    ShadowHandProbe,
)

SCENE = Path('data/raw/models/shadow_hand/scene_right.xml')


@pytest.mark.skipif(not SCENE.exists(), reason='Shadow Hand assets are not installed')
def test_shadow_hand_is_interactive_and_reproducible():
    env = ShadowHandProbe(SCENE, max_steps=3)
    initial = env.reset(42)
    after = env.step(1)
    changed_qpos = env.data.qpos.copy()
    assert after.observation['joint_mean'] > initial['joint_mean']
    env.reset(42)
    env.step(0)
    assert not (env.data.qpos == changed_qpos).all()
    env.reset(42)
    assert env.step(1).observation == after.observation
    domain = SimulatedHandDomain(env, [JointMeanObserver(), ObjectHeightObserver()], seed=42)
    agent = TUFEAgent(domain, seed=42)
    assert env.steps == 0
    agent.run_cycle()
    assert env.steps == 1

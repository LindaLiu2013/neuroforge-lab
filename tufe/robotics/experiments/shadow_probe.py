"""Run a short action-dependent Shadow Hand smoke test, not a benchmark."""
import argparse
import json
from collections import Counter

import mujoco

from tufe import TUFEAgent
from tufe.robotics.interactive import SimulatedHandDomain
from tufe.robotics.simulation.shadow_hand import (
    JointMeanObserver,
    ObjectHeightObserver,
    ShadowHandProbe,
)


def run(scene, *, seed=42, cycles=50):
    if cycles < 1:
        raise ValueError('cycles must be positive')
    env = ShadowHandProbe(scene, max_steps=cycles)
    domain = SimulatedHandDomain(env, [JointMeanObserver(), ObjectHeightObserver()], seed=seed)
    agent = TUFEAgent(domain, seed=seed)
    initial = domain.observe()
    results = [agent.run_cycle() for _ in range(cycles)]
    return {'seed': seed, 'cycles': cycles, 'mujoco_version': mujoco.__version__,
            'initial_observation': initial, 'final_observation': domain.observe(),
            'actions': dict(Counter(str(r['action_id']) for r in results)),
            'finite_state_cycles': sum(r['viable'] for r in results),
            'scope': 'API and physics smoke test only; no grasping, safety or learning advantage claim'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene')
    parser.add_argument('--cycles', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run(args.scene, seed=args.seed, cycles=args.cycles), indent=2))


if __name__ == '__main__':
    main()

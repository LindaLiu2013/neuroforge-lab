"""Reproducible offline linear behavior-cloning baseline, not an online rollout."""
import argparse
import json

import numpy as np

from ..adapters.robomimic import RoboMimicSource

FEATURES = ('obs.robot0_joint_pos', 'obs.robot0_joint_vel', 'obs.robot0_gripper_qpos',
            'obs.robot0_gripper_qvel', 'obs.object')


def collect(source, split):
    xs, ys, ids = [], [], []
    for episode in source.iter_episodes(split):
        ids.append(episode.episode_id)
        xs.append(np.concatenate([episode.streams[k].values.reshape(len(episode.streams[k].values), -1)
                                  for k in FEATURES], axis=1))
        ys.append(episode.streams['action'].values)
    if not xs:
        raise ValueError('empty split')
    return np.concatenate(xs), np.concatenate(ys), ids


def evaluate(path, license_text):
    source = RoboMimicSource(path, license_text=license_text)
    xtrain, ytrain, train_ids = collect(source, 'train')
    xvalid, yvalid, valid_ids = collect(source, 'valid')
    if set(train_ids) & set(valid_ids):
        raise ValueError('source train/valid masks overlap')
    # Fit scaling on train only. Ridge penalty and baseline are fixed in code.
    mean, std = xtrain.mean(axis=0), xtrain.std(axis=0)
    std = np.where(std > 1e-8, std, 1)
    a = np.column_stack(((xtrain - mean) / std, np.ones(len(xtrain))))
    b = np.column_stack(((xvalid - mean) / std, np.ones(len(xvalid))))
    penalty = np.eye(a.shape[1]) * 1.0
    penalty[-1, -1] = 0
    weights = np.linalg.solve(a.T @ a + penalty, a.T @ ytrain)
    pred = b @ weights
    return {'dataset': 'robomimic_lift_ph_v1.5', 'sha256': source.sha256,
            'split': 'source train/valid (validation is not a final test)',
            'train_episodes': len(train_ids), 'validation_episodes': len(valid_ids),
            'train_steps': len(xtrain), 'validation_steps': len(xvalid),
            'features': FEATURES, 'ridge_lambda': 1.0,
            'constant_action_mse': float(np.mean((yvalid - ytrain.mean(axis=0)) ** 2)),
            'linear_action_mse': float(np.mean((yvalid - pred) ** 2)),
            'scope': 'offline imitation error only; no control, success, skill or TUF-E learning claim'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('--license-status', required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.dataset, args.license_status), indent=2))


if __name__ == '__main__':
    main()

"""Load Bristol TacTip pin coordinates without inventing times or labels."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat


@dataclass(frozen=True)
class TacTipRecording:
    recording_id: str
    split: str
    coordinates_px: np.ndarray


def iter_recordings(root, split):
    """Yield source train/test recordings, indexed by frame, not by time.

    Original files do not provide verified timestamps, rate or per-frame slip
    onset labels. No real-time warning or supervised event score can be inferred.
    """
    if split not in ('train', 'test'):
        raise ValueError('split must be train or test')
    files = sorted((Path(root) / split).glob('*.mat'))
    if not files:
        raise ValueError(f'no MATLAB recordings in {split}')
    for path in files:
        coords = np.asarray(loadmat(path)['new_mat'])
        if coords.ndim != 3 or coords.shape[-1] != 2 or not np.isfinite(coords).all():
            raise ValueError(f'invalid pin coordinates: {path.name}')
        coords.setflags(write=False)
        yield TacTipRecording(path.stem, split, coords)

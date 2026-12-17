"""Read-only RoboMimic v1.5 low-dimensional episode adapter."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from ..schema import Episode, Stream


class RoboMimicSource:
    """Use official HDF5 episode masks, with no invented tactile channels.

    Timestamps are nominal simulation step times derived from the recorded
    environment's control frequency, not measured capture timestamps.
    """

    def __init__(self, path, *, license_text: str):
        self.path = Path(path)
        if not license_text.strip():
            raise ValueError("Specify the dataset license status")
        self.license_text = license_text
        digest = hashlib.sha256()
        with self.path.open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(chunk)
        self.sha256 = digest.hexdigest()
        with h5py.File(self.path, 'r') as f:
            metadata = json.loads(f['data'].attrs['env_args'])
            frequency = metadata.get('env_kwargs', {}).get('control_freq')
            if not isinstance(frequency, (float, int)) or frequency <= 0:
                raise ValueError('a positive recorded control_freq is required')
            self.frequency = frequency
            self.env_name = metadata['env_name']
            self.env_version = metadata.get('env_version', 'unknown')

    def iter_episodes(self, split):
        if split not in ('train', 'valid'):
            raise ValueError('Only source train and valid masks are supported')
        with h5py.File(self.path, 'r') as f:
            if f'mask/{split}' not in f:
                raise ValueError(f'missing source split: {split}')
            names = [x.decode() if isinstance(x, bytes) else str(x) for x in f[f'mask/{split}'][:]]
            for name in names:
                demo = f[f'data/{name}']
                actions = np.asarray(demo['actions'])
                count = len(actions)
                nominal_ns = np.rint(np.arange(count) * (1e9 / self.frequency)).astype(np.int64)
                mask = np.ones(count, dtype=bool)
                streams = {'action': Stream('action', nominal_ns, actions, mask, 'source_action', 'nominal_simulation')}
                for key in sorted(demo['obs']):
                    values = np.asarray(demo['obs'][key])
                    if len(values) != count:
                        raise ValueError(f'{name}/{key} length does not match actions')
                    # Units are not assumed for source-defined observations.
                    stream_name = f'obs.{key}'
                    streams[stream_name] = Stream(stream_name, nominal_ns, values, mask, 'source_units', 'nominal_simulation')
                yield Episode('1.0', name, 'robomimic_lift_ph', streams,
                              {'source_version': self.env_version, 'license': self.license_text,
                               'adapter_version': '1', 'sha256': self.sha256, 'split': split,
                               'time_basis': 'nominal_control_frequency', 'control_freq_hz': str(self.frequency),
                               'environment': self.env_name})

"""Audit downloaded sources without loading untrusted pickle files."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import h5py

from ..adapters.bristol import iter_recordings
from ..adapters.oakink2 import read_program

SEQUENCE = 'scene_01__A001++seq__62681ca151e80e850ded__2023-04-27-19-15-13'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def audit(root):
    root = Path(root)
    sources = {}
    for path in sorted(root.rglob('*')):
        if path.is_file() and (path.suffix in ('.zip', '.pkl', '.tar', '.hdf5')):
            sources[str(path.relative_to(root))] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
    bristol = {}
    for split in ('train', 'test'):
        recs = list(iter_recordings(root / 'bristol_tactip', split))
        bristol[split] = {'recordings': len(recs), 'shapes': dict(Counter(str(r.coordinates_px.shape) for r in recs))}
    with h5py.File(root / 'robomimic/low_dim_v15.hdf5', 'r') as f:
        robo = {'episodes': len(f['data']), 'samples': int(f['data'].attrs['total']),
                'train_episodes': len(f['mask/train']), 'validation_episodes': len(f['mask/valid'])}
    program = read_program(root / 'oakink2/program.tar', SEQUENCE)
    return {'files': sources, 'bristol': bristol, 'robomimic': robo,
            'oakink2_sample_sequence': SEQUENCE, 'oakink2_program': program,
            'limitations': ['Bristol files lack verified per-frame labels and timestamps',
                            'RoboMimic train/valid masks are not an untouched test set',
                            'OakInk2 and Sparsh pickle files were not loaded or trained on',
                            'Source commercial rights must be reviewed separately']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw_directory')
    print(json.dumps(audit(p.parse_args().raw_directory), indent=2))


if __name__ == '__main__':
    main()

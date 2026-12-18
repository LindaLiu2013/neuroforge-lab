import io
import json
import tarfile

import h5py
import numpy as np
import pytest
from scipy.io import savemat

from tufe.robotics.adapters.bristol import iter_recordings
from tufe.robotics.adapters.oakink2 import read_program
from tufe.robotics.adapters.robomimic import RoboMimicSource
from tufe.robotics.replay import recorded_transitions


def test_robomimic_reads_only_split_and_marks_nominal_clock(tmp_path):
    path = tmp_path / 'demo.hdf5'
    with h5py.File(path, 'w') as f:
        data = f.create_group('data')
        data.attrs['env_args'] = json.dumps({'env_name': 'Lift', 'env_kwargs': {'control_freq': 20}})
        for i in range(2):
            demo = data.create_group(f'demo_{i}')
            demo.create_dataset('actions', data=np.array([[0.], [1.], [2.]]))
            demo.create_group('obs').create_dataset('joint', data=np.array([[0.], [1.], [2.]]))
        masks = f.create_group('mask')
        masks['train'] = [b'demo_0']
        masks['valid'] = [b'demo_1']
    source = RoboMimicSource(path, license_text='test')
    e = next(source.iter_episodes('train'))
    assert e.episode_id == 'demo_0'
    assert e.metadata['time_basis'] == 'nominal_control_frequency'
    assert list(e.streams['action'].timestamps_ns) == [0, 50_000_000, 100_000_000]
    assert len(list(recorded_transitions(e, 'obs.joint', 'action'))) == 2
    with pytest.raises(ValueError, match='train and valid'):
        list(source.iter_episodes('test'))


def test_bristol_has_frame_indexes_not_invented_time(tmp_path):
    (tmp_path / 'test').mkdir()
    savemat(tmp_path / 'test/c01_01.mat', {'new_mat': np.zeros((2, 3, 2))})
    [record] = list(iter_recordings(tmp_path, 'test'))
    assert record.coordinates_px.shape == (2, 3, 2)
    assert not hasattr(record, 'timestamps_ns')


def test_oakink_program_parses_frame_intervals_safely(tmp_path):
    path = tmp_path / 'program.tar'
    payload = json.dumps({'(None, (10, 20))': {'primitive': 'wipe', 'interaction_mode': 'rh_main'}}).encode()
    with tarfile.open(path, 'w') as tar:
        info = tarfile.TarInfo('program/program_info/seq.json')
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    entry, = read_program(path, "seq")
    assert entry["lh"] is None and entry["primitive"] == "wipe"
    assert entry["rh"] == {"start_frame": 10, "end_frame": 20, "primitive": None, "objects": None}
    with pytest.raises(ValueError):
        read_program(path, '../seq')

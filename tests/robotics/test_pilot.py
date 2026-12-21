"""Camera index tests use dummy bytes only."""

import hashlib
import io
import json
import tarfile

import numpy as np
import pytest

from tufe.robotics.annotations.pilot import index_archive, project_trails, trajectories
from tufe.robotics.experiments.oakink_inventory import digest


def test_camera_offsets_and_alignment(tmp_path):
    path = tmp_path / "demo.tar"
    with tarfile.open(path, "w") as tar:
        for camera in range(4):
            for frame in (1, 5, 8):
                data = bytes([camera, frame])
                info = tarfile.TarInfo(f"demo/camera{camera}/{frame:06d}.png")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    views = index_archive(path, [1, 5, 8])
    offset, size, checksum = views[3][8]
    payload = path.read_bytes()[offset : offset + size]
    assert payload == bytes([3, 8])
    assert hashlib.sha256(payload).hexdigest() == checksum
    with pytest.raises(ValueError, match="camera ID mismatch"):
        index_archive(path, [1, 5, 9])
    with pytest.raises(ValueError, match="invalid image IDs"):
        index_archive(path, [1, 5, 5])


def test_reproject_history_in_display_camera():
    xyz = np.array([[0.0, 0.0, 2.0], [4.0, 0.0, 2.0], [2.0, 0.0, 2.0]])
    intr = np.tile(np.eye(3), (2, 1, 1))
    intr[1, 0] = [10, 0, 20]
    extr = np.tile(np.eye(4), (2, 1, 1))
    extr[1, 0, 3] = 2
    rows = np.array([0, 2])
    ok = np.ones(3, dtype=bool)
    paths = project_trails(xyz, ok, rows, intr, extr)
    assert paths == [[[0, 0]], [[30, 0], [40, 0]]]
    ok[1] = False
    assert project_trails(xyz, ok, rows, intr, extr)[1] == [[40, 0]]
    xyz[2, 2] = -1
    assert project_trails(xyz, ok, rows, intr, extr) == [[[0, 0]], []]
    xyz[2, 2] = np.nan
    assert project_trails(xyz, ok, rows, intr, extr)[1] == []


def test_trajectory_inputs(tmp_path):
    ids = {"mocap_frame_id_list": [0, 1], "frame_id_list": [1]}
    args = (tmp_path, "demo", ids, ["1", "2", "3", "4"], "pose", "ids")
    assert trajectories(*args) is None
    path = tmp_path / "demo.npz"
    report = tmp_path / "report.json"
    extr = np.tile(np.eye(4), (4, 1, 1, 1))
    extr[:, 0, 0, 3] = [4, 3, 2, 1]
    data = {
        "camera_serials": np.array([4, 3, 2, 1]),
        "frame_ids": np.arange(2),
        "image_ids": np.array([1]),
        "image_rows": np.array([1]),
        "cam_intr": np.tile(np.eye(3), (4, 1, 1, 1)),
        "cam_extr": extr,
    }
    for h in ("lh", "rh"):
        data[h + "__tsl"] = np.array([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        data[h + "_numeric_ok"] = np.ones(2, dtype=bool)

    def write():
        np.savez(path, **data)
        report.write_text(
            json.dumps(
                {
                    "pilots": {
                        "demo": {
                            "source": {"sha256": "pose"},
                            "ids_sha256": "ids",
                            "npz_sha256": digest(path),
                            "camera_names": ["four", "three", "two", "one"],
                        }
                    }
                }
            )
        )

    write()
    views = trajectories(*args)
    assert views[0] == {"name": "one", "lh": [[[1, 0]]], "rh": [[[1, 0]]]}
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="source mismatch"):
        trajectories(*args)
    data["image_rows"] = np.array([0])
    write()
    with pytest.raises(ValueError, match="alignment"):
        trajectories(*args)

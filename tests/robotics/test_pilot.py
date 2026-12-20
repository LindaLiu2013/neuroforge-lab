"""Camera index tests use dummy bytes only."""

import hashlib
import io
import tarfile

import pytest

from tufe.robotics.annotations.pilot import index_archive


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

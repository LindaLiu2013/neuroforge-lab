"""Build offline, blind pilot pages with a verified index into local PNG tar files."""

import hashlib
import json
import tarfile
from pathlib import Path

from ..experiments.oakink_inventory import digest
from . import MODES


def index_archive(path, frames):
    cameras = {}
    if not frames or frames != sorted(set(frames)):
        raise ValueError("invalid image IDs")
    with tarfile.open(path, "r:") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".png"):
                continue
            name = Path(member.name)
            if name.parent.parent.name != path.stem or not 0 < member.size <= 16000000:
                raise ValueError("invalid camera member")
            camera = cameras.setdefault(name.parent.name, {})
            frame = int(name.stem)
            if frame in camera:
                raise ValueError("duplicate image")
            with tar.extractfile(member) as stream:
                checksum = hashlib.sha256(stream.read()).hexdigest()
            camera[frame] = [member.offset_data, member.size, checksum]
    if len(cameras) != 4 or any(sorted(view) != frames for view in cameras.values()):
        raise ValueError("camera ID mismatch")
    return [cameras[k] for k in sorted(cameras)]


def build():
    root = Path("data/raw/oakink2")
    out = Path("data/derived/pilot")
    out.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_name("pilot.html").read_text()
    inventory = json.loads(Path("data/derived/oakink2.json").read_text())
    protocol = json.loads(Path("data/manifests/m1_protocol.json").read_text())
    for key, meta in protocol["downloads"].items():
        if not key.startswith("data/"):
            continue
        path = root / Path(key).name
        seq = path.stem
        ids_path = root / (seq + ".ids.json")
        if (
            digest(path) != meta["sha256"]
            or digest(ids_path) != inventory["inventory"][seq]["ids_sha256"]
        ):
            raise ValueError("source mismatch")
        ids = json.loads(ids_path.read_text())
        frames = ids["frame_id_list"]
        motion = ids["mocap_frame_id_list"]
        if motion != list(range(motion[0], motion[-1] + 1)) or not set(frames) <= set(
            motion
        ):
            raise ValueError("unverified alignment")
        config = {
            "seq": seq,
            "bytes": meta["bytes"],
            "video": meta["sha256"],
            "pose": protocol["downloads"][f"anno_preview/{seq}.pkl"]["sha256"],
            "frames": frames,
            "first": motion[0],
            "end": motion[-1] + 1,
            "views": index_archive(path, frames),
            "modes": [*MODES, "unknown"],
        }
        page = out / (seq + ".html")
        page.write_text(
            template.replace("/*CONFIG*/", json.dumps(config).replace("<", r"\u003c"))
        )
        print(page)


if __name__ == "__main__":
    build()

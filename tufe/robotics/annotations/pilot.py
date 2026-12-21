"""Build offline, blind pilot pages with a verified index into local PNG tar files."""

import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np

from ..experiments.oakink_inventory import digest
from . import MODES


def index_archive(path, frames, *, with_serials=False):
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
    serials = sorted(cameras)
    views = [cameras[k] for k in serials]
    return (serials, views) if with_serials else views


def project_trails(xyz, valid, rows, intr, extr, history=24):
    """Reproject previous image samples in the current camera, including ego motion."""
    if xyz.shape != (len(valid), 3) or valid.dtype != bool or valid.ndim != 1:
        raise ValueError("invalid pose stream")
    if intr.shape != (len(rows), 3, 3) or extr.shape != (len(rows), 4, 4):
        raise ValueError("invalid calibration shape")
    if not np.isfinite(intr).all() or not np.isfinite(extr).all():
        raise ValueError("nonfinite calibration")
    usable = valid & np.isfinite(xyz).all(axis=1)
    breaks = np.cumsum(~usable)
    trails = []
    for i, end in enumerate(rows):
        # Never bridge an invalid mocap sample, including between RGB frames.
        sample = rows[max(0, i - history) : i + 1]
        sample = sample[(breaks[sample] == breaks[end]) & usable[sample]]
        if not usable[end]:
            trails.append([])
            continue
        camera = xyz[sample] @ extr[i, :3, :3].T + extr[i, :3, 3]
        pixels = camera @ intr[i].T
        # Retain only the continuous portion in front of the camera.
        bad = np.flatnonzero((camera[:, 2] <= 0) | (pixels[:, 2] <= 0))
        if bad.size:
            pixels = pixels[bad[-1] + 1 :]
        trails.append((pixels[:, :2] / pixels[:, 2:]).round(2).tolist())
    return trails


def trajectories(folder, seq, ids, serials, pose_hash, ids_hash):
    path = folder / (seq + ".npz")
    report = folder / "report.json"
    if not path.exists() and not report.exists():
        return None
    metadata = json.loads(report.read_text())["pilots"][seq]
    if (
        metadata["source"]["sha256"] != pose_hash
        or metadata["ids_sha256"] != ids_hash
        or digest(path) != metadata["npz_sha256"]
    ):
        raise ValueError("trajectory source mismatch")
    with np.load(path, allow_pickle=False) as data:
        motion = data["frame_ids"]
        rows = data["image_rows"]
        frames = ids["frame_id_list"]
        if (
            not np.array_equal(motion, ids["mocap_frame_id_list"])
            or not np.array_equal(data["image_ids"], frames)
            or rows.dtype.kind not in "iu"
            or not np.array_equal(rows, np.searchsorted(motion, frames))
            or not np.array_equal(motion[rows], frames)
        ):
            raise ValueError("trajectory alignment")
        cameras = list(map(str, data["camera_serials"]))
        if sorted(cameras) != serials:
            raise ValueError("trajectory camera mismatch")
        intr, extr = data["cam_intr"], data["cam_extr"]
        views = []
        for serial in serials:
            c = cameras.index(serial)
            view = {"name": metadata["camera_names"][c].replace("_", " ")}
            for hand in ("lh", "rh"):
                view[hand] = project_trails(
                    data[hand + "__tsl"],
                    data[hand + "_numeric_ok"],
                    rows,
                    intr[c],
                    extr[c],
                )
            views.append(view)
        return views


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
        serials, views = index_archive(path, frames, with_serials=True)
        pose_hash = protocol["downloads"][f"anno_preview/{seq}.pkl"]["sha256"]
        config = {
            "seq": seq,
            "bytes": meta["bytes"],
            "video": meta["sha256"],
            "pose": pose_hash,
            "frames": frames,
            "first": motion[0],
            "end": motion[-1] + 1,
            "views": views,
            "trails": trajectories(
                out.parent / "oakink_numeric",
                seq,
                ids,
                serials,
                pose_hash,
                digest(ids_path),
            ),
            "modes": [*MODES, "unknown"],
        }
        page = out / (seq + ".html")
        page.write_text(
            template.replace(
                "/*CONFIG*/",
                json.dumps(config, allow_nan=False, separators=(",", ":")).replace(
                    "<", r"\u003c"
                ),
            )
        )
        print(page)


if __name__ == "__main__":
    build()

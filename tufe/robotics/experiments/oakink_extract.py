"""Derive local instance groups and safe numeric pilot archives. No training labels."""

import base64
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np

from .oakink_inventory import digest, partition

RAW = Path("data/raw/oakink2")
OUT = Path("data/derived/oakink_numeric")
MANIFESTS = Path("data/manifests")


def hierarchy(tree, instances, flags):
    parents = {}
    for parent, children in tree.items():
        for child in children:
            if child in parents or child not in tree:
                raise ValueError("ambiguous or missing child")
            parents[child] = parent
    roots = set(tree) - parents.keys()
    if (
        roots != set(instances)
        or len(roots) != len(instances)
        or set(flags) != set(tree)
        or roots != {k for k, v in flags.items() if v["is_instance"]}
    ):
        raise ValueError("inconsistent instance metadata")
    mapping = {}
    for node in tree:
        seen = set()
        current = node
        while current in parents:
            if current in seen:
                raise ValueError("cycle in object tree")
            seen.add(current)
            current = parents[current]
        mapping[node] = current
    return mapping


def objects(path, inventory, pilots):
    with tarfile.open(path, "r:") as tar:

        def read(name):
            member = tar.getmember("object_affordance/" + name + ".json")
            if not member.isfile() or member.size > 2_000_000:
                raise ValueError("metadata member")
            with tar.extractfile(member) as stream:
                return json.load(stream)

        tree = read("object_part_tree")
        mapping = hierarchy(tree, read("instance_id"), read("object_affordance"))
        desc = read("part_desc")
    rows = inventory["inventory"]
    by_seq = {s: sorted({mapping[o] for o in r["objects"]}) for s, r in rows.items()}
    screened = {
        s: {"instances": by_seq[s]} for s, r in rows.items() if r["entries"] >= 3
    }
    original, _ = partition(screened, ["instances"])
    if not pilots <= screened.keys():
        raise ValueError("unknown pilots")
    eligible = {s: r for s, r in screened.items() if s not in pilots}
    splits, components = partition(eligible, ["instances"])
    split_groups = {}
    used = set()
    for part, seqs in splits.items():
        group = {o for s in seqs for o in by_seq[s]}
        if group & used:
            raise ValueError("instance overlap")
        used.update(group)
        split_groups[part] = sorted(group)
    return {
        "status": "EXP-01B exploratory instance IDs only, physical aliases unresolved",
        "mapping": mapping,
        "names": {o: desc[o]["obj_name"] for o in mapping},
        "sequence_instances": by_seq,
        "missing_objects": [s for s, v in by_seq.items() if not v],
        "program_roots": len({o for ids in by_seq.values() for o in ids}),
        "screened_ids": len({o for s in screened for o in rows[s]["objects"]}),
        "screened_roots": len({o for s in screened for o in by_seq[s]}),
        "same_screen_membership": original == inventory["splits"],
        "pilot_exclusions": sorted(pilots),
        "component_sizes": [len(c) for c in components],
        "splits": splits,
        "split_instances": split_groups,
    }


def decode(result, ids):
    if (
        result["ids"] != ids["mocap_frame_id_list"]
        or result["images"] != ids["frame_id_list"]
    ):
        raise ValueError("frame IDs changed")
    frame = np.asarray(result["ids"], dtype=np.int64)
    image = np.asarray(result["images"], dtype=np.int64)
    if (
        not frame.size
        or not image.size
        or np.any(np.diff(frame) <= 0)
        or np.any(np.diff(image) <= 0)
        or not np.isin(image, frame).all()
    ):
        raise ValueError("invalid ID alignment")
    if (
        len(result["cameras"]) != 4
        or len(set(result["cameras"])) != 4
        or len(set(result["names"])) != 4
    ):
        raise ValueError("camera mapping")
    arrays = {
        "frame_ids": frame,
        "image_ids": image,
        "image_rows": np.searchsorted(frame, image),
        "camera_serials": np.asarray(result["cameras"], dtype=np.int64),
    }

    def array(key, shape, dtype):
        raw = base64.b64decode(result["buffers"][key], validate=True)
        arrays[key] = np.frombuffer(raw, dtype=dtype).reshape(shape)
        return arrays[key]

    for key, size in (("cam_intr", 3), ("cam_extr", 4)):
        mat = array(key, (4, len(image), size, size), "<f8")
        if not np.isfinite(mat).all() or not np.allclose(
            mat[..., -1, :], np.eye(size)[-1]
        ):
            raise ValueError("invalid calibration matrix")
    rotation = arrays["cam_extr"][..., :3, :3]
    if not np.allclose(
        rotation @ rotation.swapaxes(-1, -2), np.eye(3), atol=1e-5
    ) or not np.allclose(np.linalg.det(rotation), 1, atol=1e-5):
        raise ValueError("invalid camera rotation")
    for hand in ("lh", "rh"):
        finite = np.ones(len(frame), dtype=bool)
        for name, shape in (("tsl", (3,)), ("pose_coeffs", (16, 4)), ("betas", (10,))):
            data = array(hand + "__" + name, (len(frame), *shape), "<f4")
            finite &= np.isfinite(data.reshape(len(frame), -1)).all(axis=1)
        norms = np.linalg.norm(arrays[hand + "__pose_coeffs"], axis=-1)
        arrays[hand + "_numeric_ok"] = finite & (np.abs(norms - 1) < 1e-4).all(axis=1)
    return arrays


def convert(seq, meta, row):
    path = RAW / (seq + ".pkl")
    ids = RAW / (seq + ".ids.json")
    if (
        meta["bytes"] > 25_000_000
        or path.stat().st_size != meta["bytes"]
        or digest(ids) != row["ids_sha256"]
    ):
        raise ValueError("unexpected pilot inputs")
    raw = path.read_bytes()
    if (
        meta != row["files"]["anno_preview/" + seq + ".pkl"]
        or hashlib.sha256(raw).hexdigest() != meta["sha256"]
    ):
        raise ValueError("preview digest")
    worker = Path(__file__).parents[1] / "adapters/oakink2_numeric.py"
    result = json.loads(
        subprocess.check_output(
            [sys.executable, "-IBS", str(worker)], input=raw, env={}, timeout=60
        )
    )
    arrays = decode(result, json.loads(ids.read_text()))
    if {str(c) + ".png" for c in arrays["camera_serials"]} != set(
        row["audit"]["exact_camera_matches"]
    ) or not all(row["audit"]["exact_camera_matches"].values()):
        raise ValueError("camera archive mismatch")
    out = OUT / (seq + ".npz")
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    with np.load(tmp, allow_pickle=False) as saved:
        for key, arr in arrays.items():
            if not np.array_equal(arr, saved[key], equal_nan=True):
                raise ValueError("NPZ round trip")
    tmp.replace(out)
    return {
        "source": meta,
        "ids_sha256": row["ids_sha256"],
        "npz_sha256": digest(out),
        "motion_frames": len(arrays["frame_ids"]),
        "images_per_camera": len(arrays["image_ids"]),
        "camera_names": result["names"],
        "numeric_ok": {h: int(arrays[h + "_numeric_ok"].sum()) for h in ("lh", "rh")},
    }


def main():
    spec = json.loads((MANIFESTS / "m1_extraction.json").read_text())
    protocol = json.loads((MANIFESTS / "m1_protocol.json").read_text())
    pilots = set(
        json.loads((MANIFESTS / "m1_participants.json").read_text())["pilot_exclusions"]
    )
    path = RAW / "object_affordance.tar"
    inv = OUT.parent / "oakink2.json"
    if (
        protocol["revision"] != spec["source_revision"]
        or digest(inv) != spec["inventory_sha256"]
        or digest(path) != spec[path.name]["sha256"]
    ):
        raise ValueError("source mismatch")
    inventory = json.loads(inv.read_text())
    OUT.mkdir(exist_ok=True)
    obj = objects(path, inventory, pilots)
    mapping = OUT / "instances.json"
    mapping.write_text(json.dumps(obj, sort_keys=True, indent=2))
    print(
        len(obj["mapping"]),
        len(set(obj["mapping"].values())),
        len(obj["missing_objects"]),
        obj["same_screen_membership"],
        {k: len(v) for k, v in obj["splits"].items()},
        flush=True,
    )
    report = {"spec": spec, "instances_sha256": digest(mapping), "pilots": {}}
    for seq in sorted(pilots):
        record = convert(
            seq,
            protocol["downloads"]["anno_preview/" + seq + ".pkl"],
            inventory["inventory"][seq],
        )
        report["pilots"][seq] = record
        print(seq, record["numeric_ok"], flush=True)
    (OUT / "report.json").write_text(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()

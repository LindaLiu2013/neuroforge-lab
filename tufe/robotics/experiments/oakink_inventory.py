"""Generate local source-only inventory and provisional splits before windowing."""

import hashlib
import itertools
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx

from ..adapters.oakink2 import read_member

PARTS = ("train", "validation", "test")


def participant(sequence):
    """OakInk2 issue 24 confirms that the prefix is part of the subject ID."""
    match = re.fullmatch(r"scene_[0-9]+__([AO][0-9]{3})\+\+seq__[^/]+", sequence)
    if match is None:
        raise ValueError(f"unknown OakInk2 sequence format: {sequence}")
    return match[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def partition(rows, keys):
    graph = nx.Graph()
    for seq, row in rows.items():
        for key in keys:
            groups = row[key]
            if (
                not isinstance(groups, list)
                or not groups
                or not all(isinstance(g, str) and g.strip() for g in groups)
            ):
                raise ValueError(f"missing {key}")
            for g in groups:
                graph.add_edge(seq, (key, g))
    components = sorted(
        (
            sorted(s for s in c if isinstance(s, str))
            for c in nx.connected_components(graph)
        ),
        key=lambda c: (-len(c), c),
    )
    if len(components) < 3:
        raise ValueError("insufficient independent groups")
    splits = {p: [] for p in PARTS}
    for i, c in enumerate(components):
        p = (
            PARTS[i]
            if i < 3
            else min(PARTS, key=lambda p: len(splits[p]) / (3 if p == "train" else 1))
        )
        splits[p].extend(c)
    return splits, components


def summarize(entries, hand):
    intervals = sorted(
        (e[hand] for e in entries if e[hand]), key=lambda r: r["start_frame"]
    )
    counts = Counter()
    end = None
    previous = None
    for x in intervals:
        start = x["start_frame"]
        if end is not None:
            if start < end:
                counts["overlaps"] += 1
            elif start > end:
                counts["gaps"] += 1
            elif previous and x["primitive"] and previous != x["primitive"]:
                counts["adjacent_changes"] += 1
        if end is None or x["end_frame"] > end:
            end, previous = x["end_frame"], x["primitive"]
    return dict(
        intervals=len(intervals),
        missing=len(entries) - len(intervals),
        classes=Counter(x["primitive"] for x in intervals),
        **counts,
    )


def audit(path, ids, entries):
    video, motion = ids["frame_id_list"], ids["mocap_frame_id_list"]

    def steps(values):
        delta = Counter(b - a for a, b in itertools.pairwise(values))
        if not delta or min(delta) <= 0:
            raise ValueError("clock order")
        return {
            "count": len(values),
            "first": values[0],
            "last": values[-1],
            "steps": delta,
        }

    cameras = defaultdict(list)
    with tarfile.open(path) as tar:
        for m in tar:
            p = Path(m.name)
            if m.isfile() and p.suffix in (".jpg", ".png"):
                cameras[p.parent.name + p.suffix].append(int(p.stem))
    if not cameras or not set(video) <= set(motion):
        raise ValueError("unmatched IDs")
    if any(
        not motion[0] <= r["start_frame"] < r["end_frame"] <= motion[-1] + 1
        for e in entries
        for r in (e["lh"], e["rh"])
        if r
    ):
        raise ValueError("bounds")
    return {
        "image": steps(video),
        "mocap": steps(motion),
        "exact_camera_matches": {k: sorted(v) == video for k, v in cameras.items()},
        "timestamps_ns": None,
    }


def build(root):
    protocol = json.loads(Path("data/manifests/m1_protocol.json").read_text())
    if json.loads((root / "info").read_text())["sha"] != protocol["revision"]:
        raise ValueError("revision")
    files = {
        f["path"]: {"bytes": f["size"], "sha256": f["lfs"]["oid"]}
        for file in ("tree", "data.json", "anno_preview.json")
        for f in json.loads((root / file).read_text())
        if "lfs" in f
    }
    if any(files[k] != v for k, v in protocol["downloads"].items()):
        raise ValueError("unverified LFS metadata")
    program = root / "program.tar"
    if digest(program) != files["program.tar"]["sha256"]:
        raise ValueError("program hash")
    rows = {}
    with tarfile.open(program) as tar:
        for member in tar:
            if not member.name.startswith(
                "program/program_info/"
            ) or not member.name.endswith(".json"):
                continue
            seq = Path(member.name).stem
            if seq in rows:
                raise ValueError("duplicate sequence")
            entries = read_member(tar, member)
            objects = sorted(
                {
                    o
                    for e in entries
                    for group in [e["obj_list"]]
                    + [e[h]["objects"] for h in ("lh", "rh") if e[h]]
                    for o in group or []
                }
            )
            names = [f"data/{seq}.tar", f"anno_preview/{seq}.pkl"]
            row = rows[seq] = {
                "entries": len(entries),
                "objects": objects,
                "subjects": [participant(seq)],
                "sessions": None,
                "files": {k: files[k] for k in names},
                "lh": summarize(entries, "lh"),
                "rh": summarize(entries, "rh"),
            }
            if names[1] in protocol["downloads"]:
                row["ids_sha256"] = digest(root / (seq + ".ids.json"))
                row["source_intervals"] = entries
                for k in names:
                    if digest(root / Path(k).name) != files[k]["sha256"]:
                        raise ValueError(k)
                row["audit"] = audit(
                    root / (seq + ".tar"),
                    json.loads((root / (seq + ".ids.json")).read_text()),
                    entries,
                )
    if set(rows) != {Path(k).stem for k in files if k.startswith("data/")} or set(
        rows
    ) != {Path(k).stem for k in files if k.startswith("anno_preview/")}:
        raise ValueError("incomplete remote sequence inventory")
    selected = {s: r for s, r in rows.items() if r["entries"] >= 3}
    splits, components = partition(selected, ["objects"])
    stats = {}
    for part, seqs in splits.items():
        other = {
            o
            for p, ids in splits.items()
            if p != part
            for s in ids
            for o in rows[s]["objects"]
        }
        if any(other.intersection(rows[s]["objects"]) for s in seqs):
            raise ValueError("object leakage")
    for p, seqs in splits.items():
        hands = [rows[s][h] for s in seqs for h in ("lh", "rh")]
        stats[p] = dict(
            sequences=len(seqs),
            classes=sum((Counter(h["classes"]) for h in hands), Counter()),
            **{
                k: sum(h.get(k, 0) for h in hands)
                for k in (
                    "intervals",
                    "missing",
                    "overlaps",
                    "gaps",
                    "adjacent_changes",
                )
            },
        )
    return {
        "protocol": protocol,
        "program": files["program.tar"],
        "status": "source screen only",
        "inventory": rows,
        "adjacent_candidates": sorted(
            s
            for s, r in selected.items()
            if any(r[h].get("adjacent_changes") for h in ("lh", "rh"))
        ),
        "object_components": components,
        "splits": splits,
        "stats": stats,
    }


if __name__ == "__main__":
    output = Path("data/derived/oakink2.json")
    output.parent.mkdir(exist_ok=True, parents=True)
    result = build(Path("data/raw/oakink2"))
    output.write_text(json.dumps(result, sort_keys=True, indent=2))
    print(len(result["inventory"]), [len(c) for c in result["object_components"]])
    for p, r in result["stats"].items():
        print(p, {**r, "classes": len(r["classes"])})

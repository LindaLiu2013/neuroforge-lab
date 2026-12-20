"""Reproduce bounded public research subset. No tokens or archive extraction."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from .oakink_inventory import digest


def fetch(root, *, objects=False):
    protocol = json.loads(Path("data/manifests/m1_protocol.json").read_text())
    repo = protocol["source"]
    rev = protocol["revision"]
    api = f"https://huggingface.co/api/datasets/{repo}"
    root.mkdir(exist_ok=True, parents=True)

    def download(url, path, limit, expected=None):
        if path.exists() and expected:
            if digest(path) != expected:
                raise ValueError(f"hash mismatch {path}")
            return
        tmp = path.with_suffix(path.suffix + ".part")
        subprocess.run(
            [
                "curl",
                "-q",
                "-fsSL",
                "--proto",
                "=https",
                "--max-filesize",
                str(limit),
                url,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        if expected and digest(tmp) != expected:
            raise ValueError(f"hash mismatch {path}")
        tmp.replace(path)

    download(f"{api}/revision/{rev}", root / "info", 2000000)
    listing = {}
    for folder in ("", "data", "anno_preview"):
        path = root / (folder + ".json" if folder else "tree")
        download(f"{api}/tree/{rev}" + ("/" + folder if folder else ""), path, 2000000)
        listing.update({f["path"]: f for f in json.loads(path.read_text())})
    plans = protocol["downloads"]
    if objects:
        spec = json.loads(Path("data/manifests/m1_extraction.json").read_text())
        if spec["source_revision"] != rev:
            raise ValueError("object metadata revision")
        plans["object_affordance.tar"] = spec["object_affordance.tar"]
    if sum(r["bytes"] for r in plans.values()) > protocol["raw_budget_bytes"]:
        raise ValueError("budget")
    needed = sum(
        r["bytes"] for k, r in plans.items() if not (root / Path(k).name).exists()
    )
    if shutil.disk_usage(root).free < needed + 500000000:
        raise ValueError("disk space")
    for name, r in plans.items():
        remote = listing[name]
        if (remote["size"], remote["lfs"]["oid"]) != (r["bytes"], r["sha256"]):
            raise ValueError("revision mismatch")
        path = root / Path(name).name
        download(
            f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}",
            path,
            r["bytes"],
            r["sha256"],
        )
        if path.suffix == ".pkl":
            worker = Path(__file__).parents[1] / "adapters/oakink2_ids.py"
            with path.open("rb") as stream:
                ids = subprocess.check_output(
                    [sys.executable, "-IBS", str(worker)],
                    stdin=stream,
                    env={},
                    timeout=30,
                )
            path.with_suffix(".ids.json").write_bytes(ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--objects", action="store_true", help="Include object_affordance.tar"
    )
    fetch(Path("data/raw/oakink2"), objects=parser.parse_args().objects)

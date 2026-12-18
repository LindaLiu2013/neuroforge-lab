"""M1 offline preparation. Only train and validation data are opened."""

import copy
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..annotations import MODES, targets
from ..models.action_gru import ActionGRU
from .oakink_inventory import PARTS, digest

K = len(MODES)


@dataclass
class Segment:
    sequence: str
    group: str
    hand: str
    time: np.ndarray
    x: torch.Tensor
    y: torch.Tensor


def segments(seq, group, hand, time, pose, present, quality, labels, gap):
    """No padding. Invalid observations break state. Unknown targets retain history."""
    n = len(time)
    if (
        time.dtype != np.int64
        or time.shape != (n,)
        or not n
        or time[0] < 0
        or np.any(np.diff(time) <= 0)
        or type(gap) != int
        or gap <= 0
    ):
        raise ValueError("clock")
    if (
        pose.ndim != 2
        or len(pose) != n
        or pose.dtype.kind != "f"
        or hand not in ("lh", "rh")
        or any(a.dtype != bool or a.shape != (n,) for a in (present, quality))
        or labels.shape != (n,)
        or labels.dtype != np.int64
        or np.any((labels < -1) | (labels >= K))
    ):
        raise ValueError("feature schema")
    valid = present & quality
    if not np.isfinite(pose[valid]).all():
        raise ValueError("nonfinite pose")
    indices = np.flatnonzero(valid)
    cuts = np.where((np.diff(indices) > 1) | (np.diff(time[indices]) > gap))[0] + 1
    for i in np.split(indices, cuts):
        if not len(i):
            continue
        velocity = np.zeros_like(pose[i])
        velocity[1:] = np.diff(pose[i], axis=0) / (np.diff(time[i])[:, None] * 1e-9)
        features = np.column_stack(
            (
                pose[i],
                velocity,
                np.arange(len(i)) > 0,
                present[i],
                quality[i],
                np.full(len(i), hand == "rh"),
            )
        )
        if not np.isfinite(features.astype(np.float32)).all():
            raise ValueError("nonfinite features")
        yield Segment(
            seq,
            group,
            hand,
            time[i],
            torch.tensor(features, dtype=torch.float32),
            torch.from_numpy(labels[i]),
        )


def check_groups(manifest):
    if manifest["status"] != "reviewed-human-v1":
        raise ValueError("unreviewed manifest")
    seen = set()
    for part in PARTS:
        rows = manifest["splits"][part]
        if not rows:
            raise ValueError("empty split")
        keys = set()
        for seq, r in rows.items():
            keys.add(("seq", seq))
            for key in (
                "subject",
                "session",
                "video_sha256",
                "pose_sha256",
                "features_sha256",
            ):
                if not isinstance(r[key], str) or not r[key].strip():
                    raise ValueError(key)
                if key.endswith("sha256") and not re.fullmatch("[0-9a-f]{64}", r[key]):
                    raise ValueError(key)
                keys.add((key, r[key]))
            if (
                not isinstance(r["objects"], list)
                or not r["objects"]
                or not all(isinstance(o, str) and o.strip() for o in r["objects"])
            ):
                raise ValueError("objects")
            keys.update(("object", o) for o in r["objects"])
        if seen & keys:
            raise ValueError("group leakage")
        seen.update(keys)


def load_split(manifest, part, root):
    check_groups(manifest)
    schema = manifest["features"]
    if not isinstance(schema["pose_columns"], list) or not all(
        schema[k] for k in ("frame", "units", "clock_evidence", "pose_columns")
    ):
        raise ValueError("metadata")
    result = []
    for seq, row in manifest["splits"][part].items():
        path = root / row["file"]
        if digest(path) != row["features_sha256"]:
            raise ValueError("features hash")
        labels = root / row["labels"]
        if digest(labels) != row["labels_sha256"]:
            raise ValueError("label hash")
        records = json.loads(labels.read_text())
        with np.load(path, allow_pickle=False) as f:
            ids = f["frame_ids"]
            if (
                ids.dtype != np.int64
                or ids.ndim != 1
                or not len(ids)
                or ids[0] < 0
                or np.any(np.diff(ids) <= 0)
            ):
                raise ValueError("frame ids")
            for hand in ("lh", "rh"):
                y = targets(
                    records[hand],
                    seq,
                    hand,
                    ids,
                    (row["video_sha256"], row["pose_sha256"]),
                )
                pose = f[hand + "_pose"]
                if pose.shape != (len(ids), len(schema["pose_columns"])):
                    raise ValueError("pose shape")
                result.extend(
                    segments(
                        seq,
                        row["subject"],
                        hand,
                        f["timestamps_ns"],
                        pose,
                        f[hand + "_present"],
                        f[hand + "_quality"],
                        y,
                        schema["max_gap_ns"],
                    )
                )
    return result


def metrics(cm):
    support = cm.sum(1)
    precision = cm.diagonal() / cm.sum(0).clip(min=1)
    recall = cm.diagonal() / support.clip(min=1)
    f1 = 2 * cm.diagonal() / (support + cm.sum(0)).clip(min=1)
    return {
        "macro_f1": float(f1.mean()),
        "support": support.tolist(),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "confusion": cm.tolist(),
    }


def report(predictions, total):
    groups = {}
    brier = 0.0
    for s, prob in predictions:
        keep = s.y >= 0
        true = s.y[keep].numpy()
        p = prob[keep].numpy()
        cm = groups.setdefault(s.group, np.zeros((K, K), dtype=int))
        np.add.at(cm, (true, p.argmax(1)), 1)
        brier += np.square(p - np.eye(K)[true]).sum()
    if not groups:
        return {"coverage": 0}
    cm = sum(groups.values())
    if not cm.sum():
        return {"coverage": 0}
    ci = None
    if sum(m.sum() > 0 for m in groups.values()) > 1:
        rng = np.random.default_rng(42)
        mats = np.stack(list(groups.values()))
        draws = [
            mats[rng.integers(len(mats), size=len(mats))].sum(0) for _ in range(1000)
        ]
        ci = np.percentile(
            [metrics(m)["macro_f1"] for m in draws if m.sum()], [2.5, 97.5]
        ).tolist()
    return dict(
        **metrics(cm),
        coverage=float(cm.sum() / total),
        brier=float(brier / cm.sum()),
        subject_ci95=ci,
        subjects={g: metrics(m) for g, m in groups.items()},
    )


def fit(train, val, totals, out, epochs=5):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    for split in (train, val):
        if not split or set(torch.cat([s.y for s in split]).tolist()) - {-1} != set(
            range(K)
        ):
            raise ValueError("class coverage")
    x = torch.cat([s.x for s in train])
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-6)
    mean[-4:] = 0
    scale[-4:] = 1
    counts = torch.bincount(torch.cat([s.y[s.y >= 0] for s in train]), minlength=K)
    majority = counts.argmax()
    scores = {}
    for name, model in [
        ("majority", None),
        ("persistence", None),
        ("linear", nn.Linear(x.size(1), K)),
        ("gru", ActionGRU(x.size(1), K)),
    ]:

        def logits(s, model=model, name=name):
            z = (s.x - mean) / scale
            return model(z[None])[0][0] if name == "gru" else model(z)

        @torch.no_grad()
        def predict(s, model=model, name=name, logits=logits):
            if model is not None:
                return logits(s).softmax(-1)
            # With no observation updater, persistence repeats its initialization.
            pred = majority
            values = []
            for _ in s.time:
                values.append(pred)
                if name == "persistence":
                    pred = values[-1]
            return nn.functional.one_hot(torch.stack(values), K).float()

        if model is not None:
            opt = torch.optim.Adam(model.parameters(), lr=0.001)
            best = -1
            history = []
            for epoch in range(epochs):
                model.train()
                for s in train:
                    if not (s.y >= 0).any():
                        continue
                    opt.zero_grad()
                    loss = nn.functional.cross_entropy(logits(s), s.y, ignore_index=-1)
                    loss.backward()
                    opt.step()
                model.eval()
                cm = np.zeros((K, K), dtype=int)
                for s in val:
                    keep = s.y >= 0
                    np.add.at(
                        cm, (s.y[keep].numpy(), predict(s)[keep].argmax(1).numpy()), 1
                    )
                score = metrics(cm)["macro_f1"]
                history.append(score)
                if score > best:
                    best, state, chosen = (
                        score,
                        copy.deepcopy(model.state_dict()),
                        epoch + 1,
                    )
            model.load_state_dict(state)
            torch.save(
                {
                    "model": state,
                    "mean": mean,
                    "scale": scale,
                    "classes": MODES,
                    "epoch": chosen,
                    "history": history,
                },
                out / (name + ".pt"),
            )
        predictions = [(s, predict(s)) for s in val]
        scores[name] = {
            h: report([(s, p) for s, p in predictions if h in ("all", s.hand)], n)
            for h, n in totals.items()
        }
        with (out / (name + ".jsonl")).open("w") as f:
            for s, p in predictions:
                for t, v in zip(s.time, p.tolist()):
                    print(
                        json.dumps(
                            {
                                "sequence_id": s.sequence,
                                "hand": s.hand,
                                "timestamp_ns": int(t),
                                "probabilities": v,
                                "confidence": max(v),
                            }
                        ),
                        file=f,
                    )
    return scores


def run(path, out):
    manifest = json.loads(path.read_text())
    train, val = [load_split(manifest, p, path.parent) for p in PARTS[:2]]
    n = 0
    for r in manifest["splits"]["validation"].values():
        with np.load(path.parent / r["file"], allow_pickle=False) as f:
            n += len(f["frame_ids"])
    out.mkdir(parents=True, exist_ok=False)
    scores = fit(train, val, {"all": 2 * n, "lh": n, "rh": n}, out)

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    result = {
        "validation": scores,
        "manifest_sha256": digest(path),
        "classes": MODES,
        "seed": 42,
        "epochs": 5,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": sys.version,
        "git": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "artifacts": {p.name: digest(p) for p in out.iterdir()},
    }
    (out / "report.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))

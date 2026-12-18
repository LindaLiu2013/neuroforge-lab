"""Only synthetic fixtures. Never writes manual validation data."""

import json

import numpy as np
import pytest

from tufe.robotics.adapters.oakink2 import parse_program
from tufe.robotics.annotations import MODES, targets
from tufe.robotics.experiments.oakink_inventory import digest, partition, summarize


def test_independent_hands():
    rows = parse_program(
        {
            "((0, 5), None)": {"primitive_lh": "hold", "obj_list_lh": ["x"]},
            "((2, 6), (5, 7))": {
                "primitive_lh": "a",
                "primitive_rh": "b",
                "obj_list_rh": ["y"],
            },
        }
    )
    assert rows[0]["rh"] is None
    assert rows[1]["rh"]["primitive"] == "b"
    assert rows[0]["lh"]["objects"] == ["x"]
    assert summarize(rows, "lh")["overlaps"] == 1
    for key in ["((True,2),None)", "(None,(2,2))", "((-1,2),None)"]:
        with pytest.raises(ValueError):
            parse_program({key: {}})


def test_connected_groups():
    rows = {
        str(i): {"objects": list(o)} for i, o in enumerate(["a", "ab", "b", "c", "d"])
    }
    splits, _ = partition(rows, ["objects"])
    assert splits["train"] == ["0", "1", "2"]
    assert partition(dict(reversed(list(rows.items()))), ["objects"])[0] == splits
    rows["4"]["objects"] = ["c"]
    with pytest.raises(ValueError):
        partition(rows, ["objects"])
    rows["4"]["objects"] = None
    with pytest.raises(ValueError):
        partition(rows, ["objects"])


def test_reject_source_as_manual():
    r = {
        "sequence_id": "s",
        "hand": "lh",
        "start_frame": 0,
        "end_frame": 2,
        "mode": "hold",
        "annotator_id": "fixture",
        "ontology_version": "hand-state-v1",
        "review_status": "adjudicated",
        "provenance": "source",
        "uncertainty": "",
        "video_sha256": "a",
        "pose_sha256": "b",
    }
    with pytest.raises(ValueError, match="provenance"):
        targets([r], "s", "lh", np.arange(2), ("a", "b"))


def test_causal_stream():
    torch = pytest.importorskip("torch")
    from tufe.robotics.experiments.m1_m2 import segments
    from tufe.robotics.models.action_gru import ActionGRU, StreamPredictor

    t = np.array([0, 10, 20, 40, 50, 60])
    x = np.arange(6, dtype=float)[:, None]
    mask = np.ones(6, bool)
    quality = mask.copy()
    quality[4] = False

    def make():
        return list(segments("seq", "a", "lh", t, x, mask, quality, np.arange(6), 10))

    first, second, third = make()
    assert len(first.y) == 3 and second.x[0, 1] == third.x[0, 1] == 0
    x[2] = 99
    assert torch.equal(first.x[:2], make()[0].x[:2])
    t[1] = 0
    with pytest.raises(ValueError):
        make()
    model = ActionGRU(6, 6)
    stream = StreamPredictor(model, 10)
    z = torch.randn(3, 6)
    p = model(z[None])[0][0].softmax(-1)
    for i, v in enumerate(z):
        assert stream.step("a", "lh", i, v)["probabilities"] == pytest.approx(
            p[i].tolist()
        )
    for seq, h, time in [("a", "lh", 100), ("a", "rh", 101), ("b", "rh", 102)]:
        assert stream.step(seq, h, time, z[0])["probabilities"] == pytest.approx(
            p[0].tolist()
        )
    assert stream.step("b", "rh", 103, z[0], False) is None


def test_synthetic_training_only(tmp_path):
    torch = pytest.importorskip("torch")
    from tufe.robotics.experiments.m1_m2 import fit, segments
    from tufe.robotics.models.action_gru import ActionGRU

    def fixtures(group, offset):
        m = np.ones(7, bool)
        return list(
            segments(
                group,
                group,
                "lh",
                np.arange(7),
                np.arange(7, dtype=float)[:, None] + offset,
                m,
                m,
                np.arange(-1, 6),
                1,
            )
        )

    result = fit(
        fixtures("a", 0),
        fixtures("b", 10) + fixtures("c", 20),
        {"all": 14},
        tmp_path,
        epochs=1,
    )
    assert result["majority"] == result["persistence"]
    assert result["gru"]["all"]["coverage"] == pytest.approx(6 / 7)
    assert result["linear"]["all"]["support"] == [2] * 6
    checkpoint = torch.load(tmp_path / "gru.pt", weights_only=True)
    assert checkpoint["mean"][0] == 3
    model = ActionGRU(6, len(MODES))
    model.load_state_dict(checkpoint["model"])
    assert torch.isfinite(model(torch.zeros(1, 3, 6))[0]).all()


def test_manifest_guards_and_safe_loader(tmp_path):
    pytest.importorskip("torch")
    from hashlib import sha256

    from tufe.robotics.experiments.m1_m2 import check_groups, load_split

    def sha(s):
        return sha256(s.encode()).hexdigest()

    rows = {
        p: {
            p: {
                "subject": p,
                "session": p,
                "objects": [p],
                "video_sha256": sha(p + "v"),
                "pose_sha256": sha(p + "p"),
                "features_sha256": sha(p + "f"),
            }
        }
        for p in ("train", "validation", "test")
    }
    m = {
        "status": "reviewed-human-v1",
        "features": {
            "frame": "fixture",
            "units": "m",
            "clock_evidence": "fixture",
            "pose_columns": ["x"],
            "max_gap_ns": 10,
        },
        "splits": rows,
    }
    check_groups(m)
    rows["test"]["test"]["subject"] = "train"
    with pytest.raises(ValueError, match="leakage"):
        check_groups(m)
    rows["test"]["test"]["subject"] = "test"
    path = tmp_path / "dummy.npz"
    np.savez(
        path,
        frame_ids=np.arange(2),
        timestamps_ns=np.arange(2),
        **{
            h + "_" + k: v
            for h in ("lh", "rh")
            for k, v in {
                "pose": np.ones((2, 1)),
                "present": np.ones(2, bool),
                "quality": np.ones(2, bool),
            }.items()
        },
    )
    labels = tmp_path / "dummy.json"
    row = rows["train"]["train"]
    labels.write_text(
        json.dumps(
            {
                h: [
                    {
                        "sequence_id": "train",
                        "hand": h,
                        "start_frame": 0,
                        "end_frame": 2,
                        "mode": "unknown",
                        "annotator_id": "unit-test-only",
                        "ontology_version": "hand-state-v1",
                        "review_status": "adjudicated",
                        "provenance": "human",
                        "uncertainty": "schema fixture",
                        "video_sha256": row["video_sha256"],
                        "pose_sha256": row["pose_sha256"],
                    }
                ]
                for h in ("lh", "rh")
            }
        )
    )
    row.update(
        file=path.name,
        features_sha256=digest(path),
        labels=labels.name,
        labels_sha256=digest(labels),
    )
    assert all(s.y.tolist() == [-1, -1] for s in load_split(m, "train", tmp_path))
    labels.write_text("[]")
    with pytest.raises(ValueError, match="label hash"):
        load_split(m, "train", tmp_path)


def test_inventory_clock_and_camera_names(tmp_path):
    import io
    import tarfile

    from tufe.robotics.experiments.oakink_inventory import audit

    path = tmp_path / "camera.tar"
    with tarfile.open(path, "w") as tar:
        for frame in (1, 5, 8):
            tar.addfile(tarfile.TarInfo(f"s/cam/{frame}.png"), io.BytesIO())
    ids = {"frame_id_list": [1, 5, 8], "mocap_frame_id_list": list(range(9))}
    result = audit(path, ids, [])
    assert result["exact_camera_matches"] == {"cam.png": True}
    assert result["timestamps_ns"] is None
    ids["frame_id_list"] = [1, 5, 5]
    with pytest.raises(ValueError, match="clock order"):
        audit(path, ids, [])


def test_provisional_manifest_cannot_train():
    pytest.importorskip("torch")
    from tufe.robotics.experiments.m1_m2 import check_groups

    with pytest.raises(ValueError, match="unreviewed"):
        check_groups({"status": "source screen only"})

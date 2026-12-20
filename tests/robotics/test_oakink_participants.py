"""Synthetic source metadata only. No video or annotations required."""

from collections import Counter
from hashlib import sha256

import pytest

from tufe.robotics.experiments.oakink_inventory import participant
from tufe.robotics.experiments.oakink_participants import design


def fixture():
    rows = {}
    for i, p in enumerate(("A001", "O001", "A002", "A001", "O003")):
        s = f"scene_0{i}__{p}++seq__example"
        rows[s] = {
            "subjects": [p],
            "entries": 1 if p == "O003" else 3,
            "objects": ["shared"],
            "files": {
                k: {"sha256": sha256(k.encode()).hexdigest()}
                for k in [f"data/{s}.tar", f"anno_preview/{s}.pkl"]
            },
            "lh": {"classes": {"hold": 1}, "intervals": 1},
            "rh": {"classes": {}, "intervals": 0},
        }
    config = {
        "participant_order": ["A001", "A002", "O001"],
        "source_revision": "v1",
        "pilot_exclusions": [next(iter(rows))],
        "minimum_program_entries": 3,
    }
    return {"protocol": {"revision": "v1"}, "inventory": rows}, config


def test_subject_folds():
    inv, cfg = fixture()
    result = design(inv, cfg)
    expected = set(inv["inventory"]) - set(cfg["pilot_exclusions"])
    expected = {s for s in expected if participant(s) != "O003"}
    for part in ("test", "validation"):
        assert Counter(
            s for f in result["folds"] for s in f["splits"][part]
        ) == Counter(expected)
    for fold in result["folds"]:
        assert (
            sorted(participant(s) for ids in fold["splits"].values() for s in ids)
            == cfg["participant_order"]
        )
        assert fold["stats"]["test"]["shared_train_objects"] == ["shared"]
    inv["inventory"] = dict(reversed(list(inv["inventory"].items())))
    assert design(inv, cfg) == result


def test_bad_source():
    with pytest.raises(ValueError):
        participant("scene_01__001++seq__example")
    inv, cfg = fixture()
    row = next(iter(inv["inventory"].values()))
    row["subjects"] = ["O001"]
    with pytest.raises(ValueError, match="participant mismatch"):
        design(inv, cfg)
    row["subjects"] = ["A001"]
    first, second = row["files"].values()
    first.update(second)
    with pytest.raises(ValueError, match="duplicate"):
        design(inv, cfg)

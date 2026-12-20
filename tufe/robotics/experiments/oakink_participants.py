"""EXP-01A metadata design. No recordings, human labels or model outputs read."""

import json
from collections import Counter
from pathlib import Path

from .oakink_inventory import digest, participant


def support(ids, rows):
    hands = [rows[s][h] for s in ids for h in ("lh", "rh")]
    return {
        "subjects": sorted({participant(s) for s in ids}),
        "sequences": len(ids),
        "adjacent_candidates": sum(
            any(rows[s][h].get("adjacent_changes") for h in ("lh", "rh")) for s in ids
        ),
        "source_intervals": sum(h["intervals"] for h in hands),
        "source_primitives": sum((Counter(h["classes"]) for h in hands), Counter()),
        "object_ids": sorted({o for s in ids for o in rows[s]["objects"]}),
    }


def design(inventory, protocol):
    if inventory["protocol"]["revision"] != protocol["source_revision"]:
        raise ValueError("source revision changed")
    rows = inventory["inventory"]
    pilots = set(protocol["pilot_exclusions"])
    if not pilots <= rows.keys():
        raise ValueError("pilot exclusion missing from inventory")
    groups = {}
    hashes = set()
    for seq, row in rows.items():
        person = participant(seq)
        if row["subjects"] != [person]:
            raise ValueError("participant mismatch")
        for key in (f"data/{seq}.tar", f"anno_preview/{seq}.pkl"):
            value = row["files"][key]["sha256"]
            if not value or value in hashes:
                raise ValueError("missing or duplicate source hash")
            hashes.add(value)
        if row["entries"] >= protocol["minimum_program_entries"] and seq not in pilots:
            groups.setdefault(person, []).append(seq)
    order = protocol["participant_order"]
    if len(order) < 3 or sorted(groups) != order:
        raise ValueError("participant roster changed")
    folds = []
    for i, test in enumerate(order):
        val = order[(i + 1) % len(order)]
        splits = {
            "train": sorted(
                s for p in order if p not in (test, val) for s in groups[p]
            ),
            "validation": sorted(groups[val]),
            "test": sorted(groups[test]),
        }
        stats = {k: support(v, rows) for k, v in splits.items()}
        subjects = [p for info in stats.values() for p in info["subjects"]]
        if sorted(subjects) != order:
            raise ValueError("participant leakage")
        train = stats["train"]
        for part in ("validation", "test"):
            info = stats[part]
            info["shared_train_objects"] = sorted(
                set(info["object_ids"]).intersection(train["object_ids"])
            )
            info["unseen_primitives"] = sorted(
                info["source_primitives"].keys() - train["source_primitives"].keys()
            )
        folds.append({"held_out": test, "splits": splits, "stats": stats})
    return {
        "protocol": protocol,
        "all_participants": Counter(map(participant, rows)),
        "eligible": {p: len(groups[p]) for p in order},
        "folds": folds,
    }


def main():
    path = Path("data/derived/oakink2.json")
    config = Path("data/manifests/m1_participants.json")
    result = design(json.loads(path.read_text()), json.loads(config.read_text()))
    result.update(inventory_sha256=digest(path), protocol_sha256=digest(config))
    out = path.with_name("m1_participants.json")
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        "test validation train_n validation_n test_n adjacent_test_n shared_objects unseen_primitives"
    )
    for fold in result["folds"]:
        stats = fold["stats"]
        test = stats["test"]
        print(
            fold["held_out"],
            stats["validation"]["subjects"][0],
            *(stats[k]["sequences"] for k in ("train", "validation", "test")),
            test["adjacent_candidates"],
            len(test["shared_train_objects"]),
            len(test["unseen_primitives"]),
        )
    print(path, digest(path))
    print(out, digest(out))


if __name__ == "__main__":
    main()

"""OakInk2 program intervals, in source IDs. None means unavailable."""

import ast
import json
import tarfile


def parse_program(data):
    entries = []
    for key, item in data.items():
        pair = ast.literal_eval(key)
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError("invalid hand pair")
        entry = {k: item.get(k) for k in ("primitive", "interaction_mode", "obj_list")}
        for hand, bounds in zip(("lh", "rh"), pair):
            entry[hand] = None
            if bounds is None:
                continue
            if (
                not isinstance(bounds, tuple)
                or len(bounds) != 2
                or any(type(v) is not int for v in bounds)
                or not 0 <= bounds[0] < bounds[1]
            ):
                raise ValueError("invalid source frame interval")
            entry[hand] = {
                "start_frame": bounds[0],
                "end_frame": bounds[1],
                "primitive": item.get("primitive_" + hand),
                "objects": item.get("obj_list_" + hand),
            }
        entries.append(entry)
    return entries


def read_member(tar, member):
    if not member.isfile() or member.size > 2_000_000:
        raise ValueError("invalid program member")
    with tar.extractfile(member) as stream:
        return parse_program(json.load(stream))


def read_program(archive_path, sequence_id):
    if not sequence_id or "/" in sequence_id:
        raise ValueError("invalid sequence id")
    with tarfile.open(archive_path, "r") as tar:
        return read_member(
            tar, tar.getmember(f"program/program_info/{sequence_id}.json")
        )

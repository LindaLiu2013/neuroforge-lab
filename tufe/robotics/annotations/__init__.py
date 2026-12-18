"""Separate reviewed human records from program labels and test fixtures."""

from dataclasses import dataclass

import numpy as np

MODES = ("idle", "approach", "grasp", "hold", "adjust", "release")


@dataclass(frozen=True)
class Interval:
    sequence_id: str
    hand: str
    start_frame: int
    end_frame: int
    mode: str
    annotator_id: str
    ontology_version: str
    review_status: str
    provenance: str
    uncertainty: str
    video_sha256: str
    pose_sha256: str


def targets(records, seq, hand, frames, hashes):
    labels = np.full(len(frames), -1, dtype=np.int64)
    cursor = int(frames[0])
    for data in records:
        r = Interval(**data)
        if (
            r.sequence_id != seq
            or r.hand != hand
            or hand not in ("lh", "rh")
            or r.ontology_version != "hand-state-v1"
            or r.provenance != "human"
            or not r.annotator_id.strip()
            or r.review_status != "adjudicated"
            or (r.video_sha256, r.pose_sha256) != hashes
        ):
            raise ValueError("human annotation provenance")
        if (
            type(r.start_frame) != int
            or type(r.end_frame) != int
            or r.start_frame != cursor
            or not cursor < r.end_frame <= frames[-1] + 1
        ):
            raise ValueError("interval gap, overlap or bounds")
        if r.mode != "unknown":
            labels[(frames >= cursor) & (frames < r.end_frame)] = MODES.index(r.mode)
        cursor = r.end_frame
    if cursor != frames[-1] + 1:
        raise ValueError("incomplete hand annotation")
    return labels

"""Validated, source-neutral contracts for recorded robotics data.

Timestamps are integer nanoseconds on the clock identified by each stream.
Arrays are copied and made read-only to avoid mutating source evidence.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class Stream:
    name: str
    timestamps_ns: np.ndarray
    values: np.ndarray
    valid: np.ndarray
    units: str
    clock: str
    frame: str | None = None

    def __post_init__(self):
        if not all(isinstance(x, str) and x.strip() for x in (self.name, self.units, self.clock)):
            raise ValueError("stream name, units and clock must be nonempty")
        ts = np.asarray(self.timestamps_ns)
        values = np.asarray(self.values)
        valid = np.asarray(self.valid)
        if ts.ndim != 1 or ts.dtype.kind not in "iu" or len(ts) == 0:
            raise ValueError("timestamps_ns must be a nonempty integer vector")
        if np.any(ts[1:] <= ts[:-1]):
            raise ValueError("timestamps_ns must be strictly increasing")
        if values.ndim == 0 or values.shape[0] != len(ts):
            raise ValueError("values first dimension must match timestamps")
        if values.dtype.kind not in "biuf":
            raise ValueError("values must have a real numeric dtype")
        if valid.dtype.kind != "b" or valid.shape != (len(ts),):
            raise ValueError("valid must be a boolean vector matching timestamps")
        if not np.all(np.isfinite(values[valid])):
            raise ValueError("valid samples must contain finite values")
        for key, arr in (("timestamps_ns", ts), ("values", values), ("valid", valid)):
            arr = arr.copy()
            arr.setflags(write=False)
            object.__setattr__(self, key, arr)


@dataclass(frozen=True)
class Episode:
    schema_version: str
    episode_id: str
    source_id: str
    streams: Mapping[str, Stream]
    metadata: Mapping[str, str]
    subject_id: str | None = None
    object_id: str | None = None
    session_id: str | None = None

    def __post_init__(self):
        if self.schema_version != "1.0":
            raise ValueError("unsupported schema_version")
        if not all(isinstance(x, str) and x.strip() for x in (self.episode_id, self.source_id)):
            raise ValueError("episode_id and source_id must be nonempty")
        streams = dict(self.streams)
        if not streams or any(not isinstance(v, Stream) or k != v.name for k, v in streams.items()):
            raise ValueError("streams must be nonempty and keyed by stream name")
        metadata = dict(self.metadata)
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
            raise ValueError("metadata keys and values must be strings")
        for key in ("source_version", "license", "adapter_version"):
            if not metadata.get(key, "").strip():
                raise ValueError(f"missing metadata: {key}")
        object.__setattr__(self, "streams", MappingProxyType(streams))
        object.__setattr__(self, "metadata", MappingProxyType(metadata))

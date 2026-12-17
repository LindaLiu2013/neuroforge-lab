"""Read-only recorded transitions; no counterfactual actions are implied."""
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

from .schema import Episode


class EpisodeSource(Protocol):
    def iter_episodes(self, split: str) -> Iterator[Episode]: ...


@dataclass(frozen=True)
class RecordedTransition:
    episode_id: str
    timestamp_ns: int
    next_timestamp_ns: int
    state: object
    action: object
    next_state: object


def recorded_transitions(episode: Episode, state_stream: str, action_stream: str) -> Iterator[RecordedTransition]:
    """Yield transitions only for aligned and valid adjacent recorded samples.

    This intentionally performs no resampling or imputation. Each action at t
    corresponds to the next state at t+1; the final action has no transition.
    """
    states, actions = episode.streams[state_stream], episode.streams[action_stream]
    if states.clock != actions.clock or not (states.timestamps_ns.shape == actions.timestamps_ns.shape and
                                            (states.timestamps_ns == actions.timestamps_ns).all()):
        raise ValueError("recorded transition streams must share a clock and timestamps")
    for i in range(len(states.timestamps_ns) - 1):
        if states.valid[i] and states.valid[i + 1] and actions.valid[i]:
            yield RecordedTransition(episode.episode_id, int(states.timestamps_ns[i]),
                                     int(states.timestamps_ns[i + 1]), states.values[i],
                                     actions.values[i], states.values[i + 1])

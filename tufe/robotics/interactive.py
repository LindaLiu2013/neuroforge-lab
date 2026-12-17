"""Contracts and bridge for a resettable interactive *simulation*.

Never connect this research bridge directly to a physical controller.
"""
from dataclasses import dataclass
from typing import Any, Protocol

from tufe.domain import ActionResult, ConsensusConfig, DomainSpec, ObserverSpec


@dataclass(frozen=True)
class StepResult:
    observation: dict[str, Any]
    viable: bool
    terminated: bool = False
    truncated: bool = False


class InteractiveHandEnv(Protocol):
    action_count: int

    def reset(self, seed: int) -> dict[str, Any]: ...
    def step(self, action: int) -> StepResult: ...


class SimulatedHandDomain(DomainSpec):
    """Explicitly initialized, fixed-consensus bridge; never probes during setup.

    The caller must stop on termination/truncation and reset explicitly. The
    returned state and viability are from the same immediate simulation step.
    No environmental dissipation is introduced by this bridge.
    """
    def __init__(self, env: InteractiveHandEnv, observers: list[ObserverSpec], seed: int):
        if env.action_count < 1 or not observers or len({o.name for o in observers}) != len(observers):
            raise ValueError("positive action count and uniquely named observers required")
        self.env, self._observers = env, tuple(observers)
        self._observation = self._validate(env.reset(seed))
        self._done = False

    def _validate(self, observation: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(observation, dict) or any(observation.get(o.name) is None for o in self._observers):
            raise ValueError("simulation must provide every observer; missing values are not b00")
        return dict(observation)

    def reset(self, seed: int) -> None:
        self._observation = self._validate(self.env.reset(seed))
        self._done = False

    def name(self) -> str:
        return "SimulatedHandDomain"

    def observers(self) -> list[ObserverSpec]:
        return list(self._observers)

    def observe(self) -> dict[str, Any]:
        return dict(self._observation)

    def action_space_size(self) -> int:
        return self.env.action_count

    def act(self, action_id: int) -> ActionResult:
        if self._done:
            raise RuntimeError("simulation ended; reset before acting")
        if not isinstance(action_id, int) or isinstance(action_id, bool) or not 0 <= action_id < self.env.action_count:
            raise ValueError("action outside the discrete action space")
        # A failed step or invalid observation leaves simulator state uncertain.
        self._done = True
        result = self.env.step(action_id)
        self._observation = self._validate(result.observation)
        self._done = result.terminated or result.truncated
        return ActionResult(success=result.viable, post_state={"viable": result.viable},
                            metadata={"terminated": result.terminated, "truncated": result.truncated})

    def assess_viability(self, state: dict[str, Any]) -> bool:
        return state["viable"]

    def apply_dissipation(self) -> None:
        pass

    def consensus_config(self) -> ConsensusConfig:
        # The legacy auto strategy executes 100 random actions in __init__.
        return ConsensusConfig(min_observers=1, strategy="individual")

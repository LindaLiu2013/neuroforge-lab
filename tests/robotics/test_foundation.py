import numpy as np
import pytest

from tufe import ObserverSpec, TUFEAgent
from tufe.robotics import (
    Episode,
    SimulatedHandDomain,
    StepResult,
    Stream,
    recorded_transitions,
)


def stream(name, times=(0, 10, 30), values=(0, 1, 2), valid=(True, True, True), clock="sensor"):
    return Stream(name, np.array(times), np.array(values), np.array(valid), "unit", clock)


def episode(state, action):
    return Episode("1.0", "ep1", "synthetic", {state.name: state, action.name: action},
                   {"source_version": "test", "license": "test", "adapter_version": "1"})


def test_stream_validation_and_copy():
    source = np.array([0., 3.])
    s = Stream("joint", np.array([1, 5]), source, np.array([True, False]), "rad", "clock")
    source[0] = 9
    assert s.values[0] == 0 and not s.values.flags.writeable
    with pytest.raises(ValueError, match="strictly increasing"):
        stream("joint", times=(0, 10, 10))
    with pytest.raises(ValueError, match="boolean"):
        stream("joint", valid=(1, 1, 1))
    with pytest.raises(ValueError, match="finite"):
        stream("joint", values=(0, np.nan, 2))


def test_recorded_transitions_preserve_zero_and_skip_missing():
    e = episode(stream("state", valid=(True, True, False)), stream("action", values=(0, 2, 1)))
    transitions = list(recorded_transitions(e, "state", "action"))
    assert len(transitions) == 1
    assert transitions[0].state == 0 and transitions[0].action == 0 and transitions[0].next_state == 1
    with pytest.raises(ValueError, match="share a clock"):
        list(recorded_transitions(episode(stream("state"), stream("action", clock="other")), "state", "action"))


class TestObserver(ObserverSpec):
    __test__ = False
    def discretize(self, raw):
        return f"b{raw:02d}"


class Env:
    action_count = 2
    def __init__(self):
        self.actions = []
    def reset(self, seed):
        self.value = 0
        return {"position": self.value}
    def step(self, action):
        self.actions.append(action)
        self.value += action
        return StepResult({"position": self.value}, viable=True, terminated=self.value >= 2)


def test_agent_initialization_is_passive_and_actions_change_state():
    env = Env()
    d = SimulatedHandDomain(env, [TestObserver("position", "position")], seed=42)
    agent = TUFEAgent(d, seed=42)
    assert env.actions == []
    assert d.observe()["position"] == 0
    assert d.act(1).post_state["viable"]
    assert d.observe()["position"] == 1
    d.act(1)
    with pytest.raises(RuntimeError, match="reset"):
        d.act(0)
    d.reset(42)
    assert d.observe()["position"] == 0
    assert agent.domain is d
    agent.run_cycle()
    assert len(env.actions) == 3


def test_bridge_rejects_missing_observation_and_bad_action():
    env = Env()
    domain = SimulatedHandDomain(env, [TestObserver("position", "position")], seed=1)
    with pytest.raises(ValueError, match="action outside"):
        domain.act(2)
    with pytest.raises(ValueError, match="missing"):
        SimulatedHandDomain(env, [TestObserver("tactile", "touch")], seed=1)

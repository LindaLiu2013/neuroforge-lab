# Robotics research foundation

This package provides validated episode/stream contracts, read-only logged transitions, and a bridge for resettable interactive **simulations**. It does not connect to KAIHand, train models, infer slip, certify safety, or turn offline episodes into interactive environments. See `docs/tufe-kaihand-technical-solution.md` for the proposed roadmap and experiment gates.

A `Stream` retains native integer-nanosecond timestamps, a clock identifier, units, values, and a boolean validity mask. Zero is a valid reading; invalid samples remain distinguishable. Streams are immutable copies. `Episode` records source, version, license, and adapter version; these fields must reflect the actual source. Clock alignment, annotations, external tensor storage, provenance hashes, adapters and grouped dataset splits remain to be implemented before real-data experiments.

`recorded_transitions` accepts aligned streams only, yields the recorded action and adjacent valid states, and skips invalid samples. It performs no interpolation or counterfactual inference. Different sampling rates require an explicitly designed, causal alignment step.

`SimulatedHandDomain` calls the simulator's explicit reset and configures fixed individual consensus so `TUFEAgent` initialization does not perform its normal random-action calibration. It requires every observer value; the legacy engine otherwise treats missing values as `b00`. The caller must stop after termination/truncation and reset before another action. The legacy engine's `run()` does not stop on these flags, so use a bounded `run_cycle()` loop only with an environment that does not terminate mid-loop, or handle termination outside the agent. This bridge is a research scaffold, not a real-time or physical safety controller.

Run the synthetic tests from the repository root:

```sh
../tuf/bin/python -m pytest -q tests/robotics
```

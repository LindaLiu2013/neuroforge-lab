# TUF-E × KAIHand: technical solution and code redesign

Status: proposal for review, 15 December 2026. No dataset has been downloaded, no robot interface has been tested, and no performance target below has been demonstrated by this work.

## 1. Decision and scope

Build two connected but independently evaluated systems:

1. **Hand semantics:** offline and streaming mode estimation (M1), boundary detection (M2), and event detection / prediction (M3).
2. **TUF-E research:** an interactive simulation in which the agent's selected actions actually affect future state. Test whether pivot-based learning and skill lifecycle improve outcomes against strong baselines under matched budgets.

The shared foundation is a versioned episode format, not a shared assumption that every dataset has every sensor or that an offline recording responds to arbitrary actions. First deliver a small reproducible data-validation and baseline slice. Add new interfaces alongside the existing engine; do not silently change published experiments or the current uncommitted engine modifications.

## 2. Evidence from the supplied material

- The KAIHand white paper proposes M1/M2/M3 and target budgets of <10 ms latency and <1 W, but these are targets, not measured capabilities. Its 200–500 ms slip warning and 0.85 boundary F1 are hypotheses / proposed acceptance targets that require representative labels and hardware measurements.
- The two dataset PDFs recommend OakInk2 and DexYCB for human-hand semantic work, Sparsh / TacTip for tactile events, and RoboMimic / simulation for robot trajectories and interaction. Availability, exact labels, timestamp fidelity and licenses must be checked against the actual version before use. Human-hand motion does not provide KAIHand motor-current or tactile readings. Static episodes cannot establish the outcome of unrecorded actions.
- The external architecture diagram describes local goal-to-motion control. Its statements about autonomy and local cooperation are concept illustrations, not proof of control or safety.
- The repository itself says the released agent has not beaten simple baselines. Its v1.1 preregistered result did not pass its advantage criterion. The L0/L1/L2 language is a target architecture, not a deployed real-time robot stack. Preserve these caveats in reports and demonstrations.

## 3. Current code assessment

| Evidence | Consequence | Redesign |
|---|---|---|
| `tufe/domain.py` exposes synchronous `observe`, `act`, `assess_viability`, `apply_dissipation`; `act` is defined as a causal intervention. | An offline dataset cannot honestly implement arbitrary `act` by advancing a recorded trajectory. | Separate read-only episode iteration and counterfactual-free replay from an interactive environment protocol. Provide a `DomainSpec` adapter only for an environment that executes actions. |
| `tufe/engine.py::run_cycle` replaces missing observer data with `b00`. | Missing channels can look like a real observation; multimodal models and pivot evidence become biased. | Introduce explicit availability and quality flags; skip absent observers and require a quorum of available, valid observers. Preserve old behavior in the legacy path. |
| `tufe/observers.py::PivotTriplet` keys only `(input bucket, action, output bucket)`, while observers define their own discretizations. | Equal bucket names across modalities do not necessarily mean equal semantics; matching identical names does not establish independent causal agreement. | Give each observer a namespaced representation and define a separate, evidence-backed agreement / outcome predicate. Track proposer, transition ID and data quality; test disagreement and missingness. |
| `run_cycle` forms post-action observations after dissipation by default, but `assess_viability` reads `result.post_state`; the local working tree includes optional `fix_effect` / `fix_reinforce` and scorer flags. | The measured transition and viability can refer to different moments. The flags are uncommitted research changes and must not be treated as an accepted release. | Record pre-action, immediate post-action, and post-dissipation states with timestamps; define the assessment moment explicitly. Compare old and candidate behavior with frozen configs and regression tests. |
| The engine samples consensus during initialization by executing 100 random domain actions and catches any exception, falling back to 0.5; the domain API does not require reset/snapshot. | Setup can mutate the environment or hide a broken adapter; a real hand must never be probed implicitly. | Remove implicit probing from any new real-time adapter. Calibrate offline or against a separate resettable simulation; validate errors visibly and record the chosen strategy. |
| Existing topology / feasible-space counters and strength are internal proxies. | A growing count or high strength does not establish causal learning, calibrated confidence or physical safety. | Keep them as diagnostics; evaluate held-out task outcomes, calibration, interventions and resource costs independently. |
| `pyproject.toml` currently packages only `tufe*` and depends on NumPy / NetworkX. | A top-level `robotics/` package would not automatically ship, and the current loop is not a real-time SDK. | Place experimental code in `tufe/robotics/`, add optional extras only when needed, and keep the Python learner outside the hard real-time controller. |

The code has experimental flags and legacy behavior that should remain reproducible. A passing software test is not evidence of robot safety or a claim that TUF-E beats a baseline.

## 4. Proposed architecture

```text
Offline: source files -> source adapter -> validated episode + manifest
                                    -> split registry -> M1/M2/M3 baselines and evaluation
Online: sensors -> time sync + quality checks -> causal feature windows -> semantic estimates
                                                                          -> logs / planner
Simulation: reset/step environment -> transition log -> TUF-E / baselines -> evaluator
Robot future: independent controller + hardware interlocks <- bounded, validated requests only
```

The semantic layer is advisory during initial integration. A separate hardware controller owns safety limits, watchdog, emergency stop and safe-state behavior; uncertainty, stale data or process failure must never cause an unsafe command. Simulator results cannot certify real hardware. No 500 Hz control-loop or end-to-end timing claim follows from Python code alone.

### 4.1 Episode contract

Implement `tufe/robotics/schema.py` with immutable metadata and separately timestamped streams, rather than forcing asynchronous modalities into a single sample rate:

```python
@dataclass(frozen=True)
class Stream:
    name: str
    timestamps_ns: np.ndarray  # monotonic, source clock identified in metadata
    values: np.ndarray         # first axis matches timestamps
    valid: np.ndarray          # boolean per sample; missing != 0
    units: str
    frame: str | None

@dataclass(frozen=True)
class Episode:
    schema_version: str
    episode_id: str
    source_id: str
    subject_id: str | None
    object_id: str | None
    session_id: str | None
    streams: dict[str, Stream]
    annotations: dict           # typed intervals/events + provenance
    metadata: dict              # source version, license, clock, calibration, hashes
```

This is a design sketch, not an implemented API. Specify and validate dtypes, units, coordinate conventions, clock source, masks, monotonicity, bounds, label ontology/version, frame intervals, missing-label status, adapter version, source hashes and consent/license metadata. Absent labels mean unknown, not negative. Store large tensors in referenced files and keep metadata/manifests small; do not load all datasets into memory. Record per-stream frequency from timestamps or verified metadata, never infer one global 500 Hz rate. Resampling must record its method and use only past data for online tasks; reject invalid clock alignment and expose gaps and uncertainty. Validate on small synthetic fixtures before connecting real data.

### 4.2 Interfaces and separation of responsibilities

- `EpisodeSource.iter_episodes(split)` is read-only. Adapters parse source-native formats and return provenance; they never fabricate missing fields.
- A deterministic `RecordedTransitionIterator` yields only `(recorded_state, recorded_action, recorded_next_state)` with masks. It is for supervised / logged-data evaluation, never `DomainSpec.act` for a different action.
- `InteractiveHandEnv.reset(seed)` and `step(action)` return observation, termination / truncation, and a transition with immediate effects, environmental disturbances and diagnostics. A `DomainSpec` bridge maps discrete, bounded action primitives to that environment. Reset, simulator version and random seeds must be explicit. Validate action bounds and provide a no-op / abort where supported.
- Independently version the data ontology, features, model checkpoint, split manifest and environment. Log experiment configuration, source hashes, git revision including dirty status, dependencies, seeds and artifact hashes.
- Keep raw recordings read-only and out of Git; store manifests with terms / access conditions and derived-artifact restrictions. Keep commercially restricted experiments isolated until rights are confirmed.

### 4.3 M1, M2 and M3

**M1 action modes.** Start with an explicitly defined label vocabulary and a causal persistence / most-frequent-class baseline, plus a simple window classifier. Train a small GRU only after class and split coverage are known. Predict only classes that the source supports; retain an unknown / low-confidence output. Measure macro-F1, per-class precision/recall, confusion matrix, calibration and grouped subject/object/session generalization. Compare the GRU against the baseline with the same inputs and splits. Attention or an RNN hidden state is not a causal explanation; use feature ablation and inspectable input traces for diagnostic evidence.

**M2 boundaries.** Convert only documented annotation transitions to boundary events. Start with a persistence / debounce threshold and minimum duration; compare against an online change-point method where justified. Match predictions to ground truth one-to-one within a preregistered tolerance (e.g. ±200 ms), count unmatched predictions and labels, and report precision, recall, F1, timing error, latency and false boundaries per minute. Report each source and tolerance separately. Split on complete sessions/subjects before any windowing.

**M3 slip.** First distinguish onset detection from prediction. For prediction define the onset, observation horizon, minimum lead time, alarm duration and exclusion windows *before* splitting or training. Compute event recall, false alarms per hour of eligible non-event time, lead-time distribution, missed events, and uncertainty, with causal windows only. A dataset with only clip labels or without pre-onset signal supports detection/classification, not a claim of 200–500 ms advance warning. Critical slowing indicators are experimental features, not established universal precursors; compare against a simple tactile threshold and time-series baseline. Hold out sessions/objects/sensors as data permits and report grouped uncertainty.

### 4.4 TUF-E L0 / L1 / L2 as testable components

- **L0:** deterministic safety guard for simulation; later integrate with an independently engineered hardware safety layer. Define allowable action space, stale-data behavior, watchdog and stop authority. It is not learned and cannot be disabled by the agent.
- **L1 candidate skill:** versioned bounded policy / action primitive with input preconditions, output limits, provenance, cost, failure conditions and verification record. A candidate becomes active only after a frozen validation gate with disjoint episodes and perturbations. A promoted skill still passes L0. Add rollback / quarantine when monitored evidence violates a predeclared threshold; avoid deciding from a single noisy failure.
- **L2:** slower research policy / planner proposes bounded actions or candidate skills; it has no direct bypass around L0. Skill selection, eligibility, fallback and telemetry are explicit.
- **Pivot / consensus / dissipation:** retain them as optional research mechanisms. Compare each to a well-defined ablation; do not equate high pivot strength with calibrated probability. Run using causal transition evidence and observer masks. An offline replay cannot promote a policy on the basis of actions that were never taken.

A migration should first add contracts and instrumentation in parallel, then introduce an opt-in bridge and compatibility tests against current demo domains. Freeze the legacy engine and existing experiment configs until a separately reviewed migration demonstrates equivalence or explicitly documents differences.

## 5. Experiment plan and decision gates

Before downloading or training, write versioned manifests, data-access approval, split groups, metrics, seeds, baselines and pass/fail criteria. The following are proposed experiments, not registered results:

| Experiment | Minimum input and comparison | Primary outcome and gate |
|---|---|---|
| EXP-01 modes | One suitable labeled source; majority/persistence and window classifier vs GRU; subject/object/session-held-out groups where feasible | Grouped macro-F1 and uncertainty, with per-class support. Proceed only if labels and splits are defensible and the candidate meets a preregistered margin over baselines. |
| EXP-02 boundaries | Continuous episodes with verified transitions; debounce vs change-point | Event-level one-to-one F1 and latency at fixed tolerance; 0.85 at ±200 ms is a proposed KAIHand target, not a public-data guarantee. |
| EXP-03 slip | Tactile data with source-verified events and timing; threshold vs time-series model | Detection metrics first; test early prediction only with sufficient pre-event records. Report false alarms per hour and lead time on held-out groups. |
| EXP-04 learning | Resettable simulator, observed action effects, matched interactions and compute | Task success, safety violations, recovery after held-out shifts, decision latency and learning curves vs no-op, random, fixed action, state-blind bandit and appropriate BC/RL baselines. Isolate pivot, consensus, decay, and skill lifecycle with paired-seed ablations. |

Use paired seeds and common held-out scenario sets when meaningful; disclose independent unit of analysis, episode counts and grouped confidence intervals. Fix a primary endpoint, acceptable safety threshold, minimum practical effect and test budget before running. Include negative controls, full failed runs and model selection separated from final testing. Simple policies must be checked for task saturation before drawing learning conclusions. Hardware L3 later measures p50/p95/p99 sensor-to-output latency, missed deadlines, memory and incremental power on named hardware under sustained load; define measurement boundaries, sampling, thermal conditions and baseline power. <10 ms and <1 W remain unverified goals.

## 6. Delivery order

1. **P0 — evidence and contracts:** inventory actual files/terms and modalities, schema specification, synthetic fixtures, validation and split manifest. Exit: invalid clocks, missing data and leakage are rejected or reported; no source capability is assumed.
2. **P1 — one narrow offline vertical slice:** select one accessible source after field/license inspection, implement its adapter, one deterministic baseline, a report and repeatable config. Exit: reproduce identical results from a frozen manifest and show class/event support; no invented labels.
3. **P2 — semantics:** extend to M1/M2 or M3 only where data supports labels; compare candidates to simple baselines. Exit: published metrics, failure analysis and held-out groups.
4. **P3 — interactive sandbox:** choose and pin a simulator after environment feasibility checks; implement reset/step and bridge, then establish baseline behavior. Exit: demonstrable action-dependent transitions and deterministic replay for fixed seeds where supported.
5. **P4 — learning and integration:** preregister EXP-04, execute ablations, design skill gate and test recovery. Only after these gates consider real sensor integration, hardware safety review and measured edge deployment.

Timelines in the white paper and dataset report are planning estimates. Actual estimates depend on data access, annotation quality, hardware and engineering capacity. Do not deploy or send control commands to a physical hand as part of this proposal.

## 7. Immediate backlog

1. Write schema validation and synthetic irregular/missing-modality examples; test clock reset, gaps, missing/zero distinction and unit metadata.
2. Add a source manifest and validation report, then inspect an authorized small sample of one dataset without committing it.
3. Implement a read-only adapter and a baseline with a fixed grouped split; document limitations and license.
4. Define `InteractiveHandEnv` and a tiny deterministic action-dependent test environment; implement a separate bridge without changing the legacy engine.
5. Add transition timing instrumentation and observer-missingness tests, then propose an opt-in engine revision with a behavior comparison against the legacy path.
6. Freeze and register the actual EXP-01–04 configs before any tuning; retain all outcomes.

## Sources reviewed

- `../tuf/doc/KAIHand_动作语义层_白皮书_v0.3_20261110.md`
- `../tuf/doc/KAIHand对外架构示意图.html`
- `../tuf/doc/TUF-E_Public_Datasets.pdf`
- `../tuf/doc/TUF-E × KAIHand：公开数据集研究与训练方案.pdf`
- Repository `README.md`, `TUF-E_onepager_v2.1.md`, `tufe/domain.py`, `tufe/engine.py`, `tufe/observers.py`, and `pyproject.toml`; code assessment includes existing uncommitted changes in `tufe/engine.py` as observed on 15 December 2026.

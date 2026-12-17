# robotic-hand 技术规格

> 汇编日期：2026-12-16。以下各部分保留来源文档的研究背景、方案、实验约束及当时的进展快照；相似内容会重复出现。路径和运行命令除明确说明外均以仓库根目录为基准。

> 当前状态：M1/M2 模型、人工验证集与 EXP-01 至 EXP-04 的正式验证尚未完成。已实现的适配器、离线基线和 Shadow Hand 冒烟测试不构成真机性能或自学习效果证明。

## 文档组成

- 总体技术方案：[docs/tufe-kaihand-technical-solution.md](../../docs/tufe-kaihand-technical-solution.md)
- M1/M2 实施评审：[docs/robotics/m1-m2-implementation-review.md](../../docs/robotics/m1-m2-implementation-review.md)
- M1 数据与 GRU 方案：[docs/robotics/m1-data-gru-solution.md](../../docs/robotics/m1-data-gru-solution.md)
- 四项实验计划：[docs/robotics/experiment-plan.md](../../docs/robotics/experiment-plan.md)
- 现有实现与进展：[docs/robotics/progress.md](../../docs/robotics/progress.md)
- Robotics 基础接口说明：[tufe/robotics/README.md](../../tufe/robotics/README.md)

---

## 总体技术方案

来源：`docs/tufe-kaihand-technical-solution.md`。本节保留原文内容，状态与数据按来源文档记录的时间理解。

### TUF-E × KAIHand: technical solution and code redesign

Status: proposal for review, 15 December 2026. No dataset has been downloaded, no robot interface has been tested, and no performance target below has been demonstrated by this work.

#### 1. Decision and scope

Build two connected but independently evaluated systems:

1. **Hand semantics:** offline and streaming mode estimation (M1), boundary detection (M2), and event detection / prediction (M3).
2. **TUF-E research:** an interactive simulation in which the agent's selected actions actually affect future state. Test whether pivot-based learning and skill lifecycle improve outcomes against strong baselines under matched budgets.

The shared foundation is a versioned episode format, not a shared assumption that every dataset has every sensor or that an offline recording responds to arbitrary actions. First deliver a small reproducible data-validation and baseline slice. Add new interfaces alongside the existing engine; do not silently change published experiments or the current uncommitted engine modifications.

#### 2. Evidence from the supplied material

- The KAIHand white paper proposes M1/M2/M3 and target budgets of <10 ms latency and <1 W, but these are targets, not measured capabilities. Its 200–500 ms slip warning and 0.85 boundary F1 are hypotheses / proposed acceptance targets that require representative labels and hardware measurements.
- The two dataset PDFs recommend OakInk2 and DexYCB for human-hand semantic work, Sparsh / TacTip for tactile events, and RoboMimic / simulation for robot trajectories and interaction. Availability, exact labels, timestamp fidelity and licenses must be checked against the actual version before use. Human-hand motion does not provide KAIHand motor-current or tactile readings. Static episodes cannot establish the outcome of unrecorded actions.
- The external architecture diagram describes local goal-to-motion control. Its statements about autonomy and local cooperation are concept illustrations, not proof of control or safety.
- The repository itself says the released agent has not beaten simple baselines. Its v1.1 preregistered result did not pass its advantage criterion. The L0/L1/L2 language is a target architecture, not a deployed real-time robot stack. Preserve these caveats in reports and demonstrations.

#### 3. Current code assessment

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

#### 4. Proposed architecture

```text
Offline: source files -> source adapter -> validated episode + manifest
                                    -> split registry -> M1/M2/M3 baselines and evaluation
Online: sensors -> time sync + quality checks -> causal feature windows -> semantic estimates
                                                                          -> logs / planner
Simulation: reset/step environment -> transition log -> TUF-E / baselines -> evaluator
Robot future: independent controller + hardware interlocks <- bounded, validated requests only
```

The semantic layer is advisory during initial integration. A separate hardware controller owns safety limits, watchdog, emergency stop and safe-state behavior; uncertainty, stale data or process failure must never cause an unsafe command. Simulator results cannot certify real hardware. No 500 Hz control-loop or end-to-end timing claim follows from Python code alone.

##### 4.1 Episode contract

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

##### 4.2 Interfaces and separation of responsibilities

- `EpisodeSource.iter_episodes(split)` is read-only. Adapters parse source-native formats and return provenance; they never fabricate missing fields.
- A deterministic `RecordedTransitionIterator` yields only `(recorded_state, recorded_action, recorded_next_state)` with masks. It is for supervised / logged-data evaluation, never `DomainSpec.act` for a different action.
- `InteractiveHandEnv.reset(seed)` and `step(action)` return observation, termination / truncation, and a transition with immediate effects, environmental disturbances and diagnostics. A `DomainSpec` bridge maps discrete, bounded action primitives to that environment. Reset, simulator version and random seeds must be explicit. Validate action bounds and provide a no-op / abort where supported.
- Independently version the data ontology, features, model checkpoint, split manifest and environment. Log experiment configuration, source hashes, git revision including dirty status, dependencies, seeds and artifact hashes.
- Keep raw recordings read-only and out of Git; store manifests with terms / access conditions and derived-artifact restrictions. Keep commercially restricted experiments isolated until rights are confirmed.

##### 4.3 M1, M2 and M3

**M1 action modes.** Start with an explicitly defined label vocabulary and a causal persistence / most-frequent-class baseline, plus a simple window classifier. Train a small GRU only after class and split coverage are known. Predict only classes that the source supports; retain an unknown / low-confidence output. Measure macro-F1, per-class precision/recall, confusion matrix, calibration and grouped subject/object/session generalization. Compare the GRU against the baseline with the same inputs and splits. Attention or an RNN hidden state is not a causal explanation; use feature ablation and inspectable input traces for diagnostic evidence.

**M2 boundaries.** Convert only documented annotation transitions to boundary events. Start with a persistence / debounce threshold and minimum duration; compare against an online change-point method where justified. Match predictions to ground truth one-to-one within a preregistered tolerance (e.g. ±200 ms), count unmatched predictions and labels, and report precision, recall, F1, timing error, latency and false boundaries per minute. Report each source and tolerance separately. Split on complete sessions/subjects before any windowing.

**M3 slip.** First distinguish onset detection from prediction. For prediction define the onset, observation horizon, minimum lead time, alarm duration and exclusion windows *before* splitting or training. Compute event recall, false alarms per hour of eligible non-event time, lead-time distribution, missed events, and uncertainty, with causal windows only. A dataset with only clip labels or without pre-onset signal supports detection/classification, not a claim of 200–500 ms advance warning. Critical slowing indicators are experimental features, not established universal precursors; compare against a simple tactile threshold and time-series baseline. Hold out sessions/objects/sensors as data permits and report grouped uncertainty.

##### 4.4 TUF-E L0 / L1 / L2 as testable components

- **L0:** deterministic safety guard for simulation; later integrate with an independently engineered hardware safety layer. Define allowable action space, stale-data behavior, watchdog and stop authority. It is not learned and cannot be disabled by the agent.
- **L1 candidate skill:** versioned bounded policy / action primitive with input preconditions, output limits, provenance, cost, failure conditions and verification record. A candidate becomes active only after a frozen validation gate with disjoint episodes and perturbations. A promoted skill still passes L0. Add rollback / quarantine when monitored evidence violates a predeclared threshold; avoid deciding from a single noisy failure.
- **L2:** slower research policy / planner proposes bounded actions or candidate skills; it has no direct bypass around L0. Skill selection, eligibility, fallback and telemetry are explicit.
- **Pivot / consensus / dissipation:** retain them as optional research mechanisms. Compare each to a well-defined ablation; do not equate high pivot strength with calibrated probability. Run using causal transition evidence and observer masks. An offline replay cannot promote a policy on the basis of actions that were never taken.

A migration should first add contracts and instrumentation in parallel, then introduce an opt-in bridge and compatibility tests against current demo domains. Freeze the legacy engine and existing experiment configs until a separately reviewed migration demonstrates equivalence or explicitly documents differences.

#### 5. Experiment plan and decision gates

Before downloading or training, write versioned manifests, data-access approval, split groups, metrics, seeds, baselines and pass/fail criteria. The following are proposed experiments, not registered results:

| Experiment | Minimum input and comparison | Primary outcome and gate |
|---|---|---|
| EXP-01 modes | One suitable labeled source; majority/persistence and window classifier vs GRU; subject/object/session-held-out groups where feasible | Grouped macro-F1 and uncertainty, with per-class support. Proceed only if labels and splits are defensible and the candidate meets a preregistered margin over baselines. |
| EXP-02 boundaries | Continuous episodes with verified transitions; debounce vs change-point | Event-level one-to-one F1 and latency at fixed tolerance; 0.85 at ±200 ms is a proposed KAIHand target, not a public-data guarantee. |
| EXP-03 slip | Tactile data with source-verified events and timing; threshold vs time-series model | Detection metrics first; test early prediction only with sufficient pre-event records. Report false alarms per hour and lead time on held-out groups. |
| EXP-04 learning | Resettable simulator, observed action effects, matched interactions and compute | Task success, safety violations, recovery after held-out shifts, decision latency and learning curves vs no-op, random, fixed action, state-blind bandit and appropriate BC/RL baselines. Isolate pivot, consensus, decay, and skill lifecycle with paired-seed ablations. |

Use paired seeds and common held-out scenario sets when meaningful; disclose independent unit of analysis, episode counts and grouped confidence intervals. Fix a primary endpoint, acceptable safety threshold, minimum practical effect and test budget before running. Include negative controls, full failed runs and model selection separated from final testing. Simple policies must be checked for task saturation before drawing learning conclusions. Hardware L3 later measures p50/p95/p99 sensor-to-output latency, missed deadlines, memory and incremental power on named hardware under sustained load; define measurement boundaries, sampling, thermal conditions and baseline power. <10 ms and <1 W remain unverified goals.

#### 6. Delivery order

1. **P0 — evidence and contracts:** inventory actual files/terms and modalities, schema specification, synthetic fixtures, validation and split manifest. Exit: invalid clocks, missing data and leakage are rejected or reported; no source capability is assumed.
2. **P1 — one narrow offline vertical slice:** select one accessible source after field/license inspection, implement its adapter, one deterministic baseline, a report and repeatable config. Exit: reproduce identical results from a frozen manifest and show class/event support; no invented labels.
3. **P2 — semantics:** extend to M1/M2 or M3 only where data supports labels; compare candidates to simple baselines. Exit: published metrics, failure analysis and held-out groups.
4. **P3 — interactive sandbox:** choose and pin a simulator after environment feasibility checks; implement reset/step and bridge, then establish baseline behavior. Exit: demonstrable action-dependent transitions and deterministic replay for fixed seeds where supported.
5. **P4 — learning and integration:** preregister EXP-04, execute ablations, design skill gate and test recovery. Only after these gates consider real sensor integration, hardware safety review and measured edge deployment.

Timelines in the white paper and dataset report are planning estimates. Actual estimates depend on data access, annotation quality, hardware and engineering capacity. Do not deploy or send control commands to a physical hand as part of this proposal.

#### 7. Immediate backlog

1. Write schema validation and synthetic irregular/missing-modality examples; test clock reset, gaps, missing/zero distinction and unit metadata.
2. Add a source manifest and validation report, then inspect an authorized small sample of one dataset without committing it.
3. Implement a read-only adapter and a baseline with a fixed grouped split; document limitations and license.
4. Define `InteractiveHandEnv` and a tiny deterministic action-dependent test environment; implement a separate bridge without changing the legacy engine.
5. Add transition timing instrumentation and observer-missingness tests, then propose an opt-in engine revision with a behavior comparison against the legacy path.
6. Freeze and register the actual EXP-01–04 configs before any tuning; retain all outcomes.

#### Sources reviewed

- `../tuf/doc/KAIHand_动作语义层_白皮书_v0.3_20261110.md`
- `../tuf/doc/KAIHand对外架构示意图.html`
- `../tuf/doc/TUF-E_Public_Datasets.pdf`
- `../tuf/doc/TUF-E × KAIHand：公开数据集研究与训练方案.pdf`
- Repository `README.md`, `TUF-E_onepager_v2.1.md`, `tufe/domain.py`, `tufe/engine.py`, `tufe/observers.py`, and `pyproject.toml`; code assessment includes existing uncommitted changes in `tufe/engine.py` as observed on 15 December 2026.

---

## M1/M2 实施评审

来源：`docs/robotics/m1-m2-implementation-review.md`。本节保留原文内容，状态与数据按来源文档记录的时间理解。

### KAIHand M1/M2 proof of concept: implementation review

Status: design and data-readiness review, 16 December 2026. No GRU has been trained and no manual labels or M1/M2 evaluation results have been produced.

#### 1. Decision

Build an offline, reproducible prototype first. Use independently labeled, continuous hand trajectories to estimate an action mode at each timestamp (M1) and detect changes between modes (M2). The first M2 baseline should be a causal, debounced threshold over the M1 probabilities. Only add BOCPD as a separately evaluated alternative after this baseline works. Produce an HTML or SVG timeline with ground-truth intervals, predicted probabilities, estimated boundaries and matched / unmatched events, plus a machine-readable report.

These are research modules adjacent to the TUF-E engine. They do not control hardware or demonstrate interactive self-learning. After offline verification, expose their outputs as optional observations with explicit missingness; never turn recorded data into an interactive `DomainSpec.act()`.

#### 2. Current readiness and gaps

| Item | Current state | Consequence |
| --- | --- | --- |
| OakInk2 | One downloaded annotation pickle plus task-program metadata; the inspected sequence has one `wipe` interval. Source program labels are not independent human validation for a model trained on those same labels. | Acquire more sequences with supported labels, multiple actions, subjects and objects; verify annotation timing and units. One interval cannot test action transitions or generalization. |
| RoboMimic Lift PH | 200 simulated Panda episodes; 180 train and 20 validation. Low-dimensional inputs and actions, no verified hand-mode/boundary labels. | Useful for pipeline debugging only, not M1/M2 performance claims. Existing train/valid are not an independent final test. |
| Bristol / Sparsh | Pin positions or a single slip-label file, no aligned hand action-mode labels in current local subsets. | Do not invent M1/M2 labels from tactile data. |
| Current adapter | `tufe/robotics/adapters/oakink2.py` assumes the second element of a two-hand interval tuple is present and emits one global primitive. | Left-only intervals can fail, and simultaneous left/right actions require distinct per-hand intervals. Fix and test source parsing before building labels. Verify endpoint inclusivity from the actual source specification. |
| Dependencies | NumPy, SciPy and h5py are present; PyTorch and plotting tools are not. | Add a separately pinned/optional ML dependency after confirming the local platform wheel; the core package and offline adapters should remain usable without it. |

Source annotations / pickles must be inspected only via a verified isolated process: loading pickle can execute code. Confirm dataset access, precise source version, associated dependencies and permissions before processing. Preserve all source and derived-data license restrictions.

#### 3. Data and manual-validation contract

1. Define a versioned label ontology before labeling: e.g. `idle`, `approach`, `grasp`, `hold`, `adjust`, `release`, `unknown`. These are proposals, not presumed OakInk2 labels. Create an explicit mapping between source primitives and these modes; leave unmappable segments `unknown` rather than forcing a label. Because `wipe` is a task primitive rather than inherently a hand state, resolve it with source evidence or exclude it from this ontology.
2. Choose the unit of prediction: left hand and right hand each have their own per-timestep mode, with a separate optional two-hand interaction field. Store `start_ns` inclusive / `end_ns` exclusive on a verified source clock, along with annotator ID, review status, ontology version, episode ID, video/stream hashes and rationale / uncertainty. Record source frame ID alongside time when available. Never convert frame numbers to seconds until the source frequency and mapping have been verified.
3. An independent annotator labels the validation episodes using raw video/trajectory views without seeing model predictions. Have a second annotator independently label a representative subset; record disagreements and an adjudication process. Store both original annotations and adjudicated labels. Mark obscured or ambiguous intervals as `unknown` and exclude them under a frozen rule, while reporting their coverage.
4. Group-split by subject/session/object *before* any windowing; ensure episodes, identities, sessions and objects do not leak across splits. If a single disjoint split cannot cover required classes, report that limitation rather than mixing the groups. Preserve a separate untouched test partition, kept out of training and tuning. Split manifests should list episode IDs, source hashes and group keys.
5. A validation record should include `episode_id`, `hand`, `start_ns`, `end_ns`, `mode`, `annotator_id`, `ontology_version`, and `review_status`. A separate boundary record can refer to the transition timestamp and preceding/following modes. Never put synthetic example labels into the actual validation set. Human labor and access to source videos are required; they cannot be replaced by generated labels.

#### 4. Proposed implementation

##### M1: causal GRU

- Adapter produces features in a consistent ordered schema: joint/pose values, optional velocity and modality masks. Use real source timestamps and a train-fitted normalization; causal alignment must not inspect future samples. No absent sensor is encoded as a valid zero.
- Define a compact unidirectional PyTorch `nn.GRU(input_size=F, hidden_size=64, num_layers=2, batch_first=True)` followed by a `Linear(64, K)` classification head. `F`, `K`, temporal sampling, receptive history, masks and checkpoint metadata are explicit config parameters. This is a starting hypothesis, not an edge performance claim. Reference: https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html.
- Train with cross-entropy on labeled, non-padding and non-unknown frames; fit normalization and any class weights on training data only. Reset recurrent state at episode boundaries and after explicitly handled gaps. Compare against majority/persistence and a non-recurrent window classifier with identical inputs and splits. Fix training seeds and record config, package versions, source hashes and checkpoint hash.
- Report macro-F1, per-class precision/recall and support, confusion matrix, coverage for unknown/abstained frames, and calibration on the held-out set. Compute uncertainty with episodes or groups as the independent unit, not individual correlated frames. Tune confidence thresholds on validation only, then freeze them before test.

##### M2: streaming baseline

- Maintain a current mode and a candidate new mode. Switch only if the candidate posterior passes a tuned confidence threshold and remains the leading mode for a fixed minimum duration; emit one boundary with both the inferred transition time and decision/emission time. Use only information at or before emission. Handle long gaps and unknown/low-confidence intervals explicitly rather than silently creating transitions.
- BOCPD is optional: document its observation likelihood, hazard, run-length cap and missing-data policy, then compare it against the same threshold baseline on the same splits. Do not assume posterior entropy alone localizes a boundary or that BOCPD automatically improves results.
- Define which ground-truth transitions count; exclude episode starts/ends and uncertain intervals by a fixed rule unless separately annotated as events. Use one-to-one chronological event matching within the frozen tolerance. Report event precision, recall and F1, unmatched predictions, missed boundaries, detection latency and false alarms per eligible minute. The white paper's ±200 ms and F1 ≥0.85 are provisional hardware acceptance targets, not validated results.

##### Artifacts

- `tufe/robotics/annotations/`: typed annotation records, schema validation and provenance checks; an initially **empty** manual-label manifest.
- `tufe/robotics/models/action_gru.py`: trainable model with causal inference and explicit reset; optional PyTorch dependency.
- `tufe/robotics/models/boundary.py`: stateful threshold detector and optional BOCPD.
- `tufe/robotics/experiments/m1_m2.py`: source-aware split loading, training, evaluation and reproducible configuration.
- `data/annotations/`: local annotator outputs, held out and Git-ignored if they contain source-derived or restricted data. Commit only schemas and manifests whose license permits it.
- `data/reports/`: JSON and human-readable report plus one timeline per reviewed episode showing ground truth, predicted mode/probability and boundary markers, with a legend and exact clock basis. A plot of one sample is a debugging visualization, not a validation report.

#### 5. Work sequence and acceptance

1. **Data audit:** fix bimanual parsing; obtain a small set of complete, diverse sequences and video/pose access. Verify licenses, clocks, actual labels and feature availability. Exit: documented counts, coverage, label mappings, source hashes and no train/test group overlap.
2. **Manual labels:** create instructions and independently annotate a held-out sample with second-review/adjudication. Exit: versioned label files, uncertainty/disagreement summary and enough transitions/classes to make metrics interpretable; publish counts before training.
3. **M1:** train baselines and GRU on training groups; use validation for tuning, freeze model, run untouched test. Exit: mode-recognition report with per-class and group metrics, predictions and reproducible commands.
4. **M2:** implement threshold baseline, optionally BOCPD, tune only on validation and evaluate on untouched test; render aligned timelines. Exit: one-to-one event metrics, timing error and visualization with provenance.
5. **TUF-E integration:** add an opt-in observation adapter that carries probabilities, timestamps, quality and masks without mutating legacy behavior. Unit-test missing streams, recurrent resets and no future leakage. Keep hardware control outside this research prototype.

A proposed ±200 ms F1 threshold cannot be meaningfully checked before timestamps and independent labels exist. The lack of a validation set is an outstanding research task, not an implementation detail to bypass.

---

## M1 数据与 GRU 方案

来源：`docs/robotics/m1-data-gru-solution.md`。本节保留原文内容，状态与数据按来源文档记录的时间理解。

### M1 action-mode recognition: data and GRU solution

Status: research and implementation proposal, 16 December 2026. No new human annotations, trained GRU, or model performance claims were created as part of this review.

#### Decision

Use OakInk2 complex-task sequences as the first source for a **human-hand, offline action-mode proof of concept**, with independently annotated evaluation data. Treat the project's RoboMimic simulation as an engineering smoke test, not hand-mode ground truth. Once KAIHand data is available, build a distinct, separately evaluated robot adaptation; human pose does not contain KAIHand's tactile, current, temperature, or joint telemetry.

#### Evidence and data acquisition

- The OakInk2 paper describes 627 sequences, including 264 complex-task sequences, 9 participants, 75 objects and synchronized 30 fps RGB cameras. It also describes 3D pose and per-hand task primitives. See https://openaccess.thecvf.com/content/CVPR2024/papers/Zhan_OAKINK2_A_Dataset_of_Bimanual_Hands-Object_Manipulation_in_Complex_Task_CVPR_2024_paper.pdf.
- The project's locally downloaded `data/raw/oakink2/program.tar` contains 627 `program_info` JSON files. A local, non-pickle audit counted 325 sequence program records with at least three entries. This is a **screening count of program entries**, not verified sequential, non-overlapping transitions, subject coverage, sample quality or frame rates. The local dataset currently contains just one preview pose-annotation pickle and no corresponding downloaded video; that sequence's inspected program contains only `wipe`.
- Two initial multi-entry screening candidates, not claimed to have different subjects, are `scene_01__A003++seq__7c8015df8645965d920d__2023-04-21-21-05-08` (32 entries) and `scene_02__A007++seq__82851505eab82005b6e2__2023-05-15-18-55-06` (25 entries). Inspect video and subject/object metadata before selecting; file tokens such as A003 are not assumed to identify people. Full coverage must be measured from metadata.
- Official format documents `frame_id_list`, `mocap_frame_id_list`, `raw_mano` pose coefficients and separate `primitive_lh`, `primitive_rh`, `obj_list_lh` and `obj_list_rh`. An interval being `None` means unavailable, not idle. https://github.com/oakink/OakInk2/blob/dev/README.md
- The dataset repository reports CC BY-SA 4.0, but review the exact version, model dependencies, recordings, derived-data terms and intended use before shipping any product. https://huggingface.co/datasets/kelvin34501/OakInk-v2
- Local free disk was approximately 12 GiB at review; the full OakInk2 repository is far larger. Inspect actual LFS sizes and select individual annotation and video tarballs under a bounded storage budget. Download source video and matching annotation, program, hashes and metadata for each selected sequence; do not assume all files or access permissions are present. Do not process untrusted pickle files in the main environment; use an isolated, least-privilege conversion process with no credentials or network and preserve provenance.

#### Training target and labels

Keep two separate label levels:

1. **Source primitive task** (`wipe`, `scoop`, etc.) from OakInk2, separately per hand. This can support a first source-label benchmark using the source's semantics.
2. **Hand-state modes** (`idle`, `approach`, `grasp`, `hold`, `adjust`, `release`, `unknown`) are proposed definitions requiring human annotation and evidence. A task such as `wipe` is not automatically any one of these states. Decide which target and label version each experiment predicts. Do not merge the two ontologies or use missing source intervals as `idle`.

For each hand, annotate continuous, non-overlapping half-open intervals with `sequence_id`, `hand`, `start_frame`, `end_frame`, `mode`, `annotator_id`, `ontology_version`, review state, provenance, and an `unknown` code. Retain the source frame indices. Add `start_ns/end_ns` only after confirming the mapping between video and motion-capture frame IDs, frame-rate / missing-frame behavior, clock origin and interval endpoint convention; the paper's 30 fps video figure does not prove the rate or alignment of every motion or program interval.

Draw selected evaluation sequences from held-out groups before reviewing predictions; have an independent human annotate each, with another blinded reviewer for a representative subset. Preserve independent annotations, uncertainty and adjudicated results, plus inter-annotator agreement and coverage. A project team member or external annotator must actually perform this work; source labels or simulated labels are not independent manual validation. Do not include any predicted labels in the annotation UI before first-pass completion.

Construct source-linked, disjoint train, validation and untouched test manifests before generating windows. Aim for subject-disjoint testing where actual participant metadata permits; separately report object-held-out tests, since requiring every subject and object to be disjoint simultaneously can leave insufficient class coverage. Record group membership, classes, interval counts, and transitions; stop if no defensible independent groups exist. Fix every sequence, derived split and object mapping before training.

#### GRU and controls

- Shared per-hand unidirectional two-layer GRU, 64 hidden units as a starting hyperparameter, with a K-class head per timestep and explicit hand identity. `nn.GRU(..., batch_first=True, bidirectional=False)` accepts `[batch,time,features]`; see https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html.
- Define features available at inference first: per-hand joint rotations and positions in documented frames, derived velocities from **past** frames only, hand presence and quality masks. Fit feature statistics only on training groups. Never use the label, future frames, object identity/pose, or future motion unless those are explicitly available in the deployment contract. Reset recurrent state at sequence boundaries and gaps; mask unknown and padded timesteps in loss and metrics.
- Cross-entropy on training labels, with class weighting only estimated from training data. Tune architecture, stopping and thresholds on validation only; freeze before untouched test. Evaluate each hand, per-class precision/recall/F1 and support, macro-F1, confusion matrix, coverage and grouped confidence intervals. Report inference latency on target hardware separately from recognition quality.
- **Majority baseline:** predict the most common training label for every valid timestep.
- **Persistence baseline:** for a realistic causal task, use the previous **predicted** output after initialization (or a separately specified simple observation-based state updater). A previous **ground-truth** label at every timestep is an oracle diagnostic, not a deployable baseline; the pure persistence model cannot detect new actions without an input-based updater.
- Add a per-frame linear classifier or small MLP and/or causal feature threshold so a motion-sensitive non-recurrent baseline is compared under the same observations, masks and budget. Compare against GRU on the same frozen split and selected label ontology.

#### Environment and integration

The current `../tuf` uses Python 3.11 x86_64 and NumPy 2.4.6. PyTorch announced deprecation of macOS x86 builds after 2.2, so check actual compatible wheel availability and NumPy compatibility rather than installing the newest release into the existing environment. https://dev-discuss.pytorch.org/t/pytorch-macos-x86-builds-deprecation-starting-january-2024/1690

Recommend a **separate reproducible M1 training environment** (pinned supported Python/torch/NumPy and package hashes) so the installed MuJoCo/data environment remains intact. A dedicated Linux or Apple-silicon environment with a currently supported PyTorch build is preferable for repeatable training if available; verify the actual platform before selecting versions. Run a GRU forward/backward and serialization smoke test first. No hardware or latency claims follow from this check.

Proposed work items:

1. Correct `tufe/robotics/adapters/oakink2.py` to parse left/right intervals independently, preserve per-hand source primitives and object IDs, `None` and overlapping intervals; add targeted tests. Confirm source endpoint semantics before mapping to half-open labels. The current function takes the second interval only and can fail on left-only entries.
2. Add an auditable sequence inventory and group-aware split manifest generator; convert verified source annotations to an interoperable safe format with source/version/hash and timestamp provenance. Represent absent data using explicit masks. Annotator tooling should support synchronized video and hand trajectory, then export a separate, versioned annotation record.
3. Implement optional `tufe/robotics/models/action_gru.py`, loaders and baselines; add streaming inference and state reset. Feed results into a standalone M1 evaluation, not into the causal `DomainSpec.act` interface.
4. Freeze a protocol, train against verified source or human labels, and evaluate on independent manual ground truth. Deliver a model card and report with counts, splits, labels, per-class scores, coverage, uncertainty, failure cases and reproducible commands. Output probabilities and confidence as timestamped observations for later opt-in integration.

#### Open decisions / blockers

- A real manual validation set requires source video, reliable participant identity/group metadata and qualified humans to annotate/review; none have yet been obtained or completed here.
- Which of source task primitives and hand-state modes is the first deliverable must be explicit. They answer different questions.
- Verify frame conversion and object split coverage from actual downloaded files. Do not assume `Axxx` names are subjects or that the paper's video fps describes motion-capture samples.
- EXP-01 is perception evaluation; it cannot by itself establish TUF-E self-learning or performance on a KAIHand device.

---

## 四项实验计划

来源：`docs/robotics/experiment-plan.md`。本节保留原文内容，状态与数据按来源文档记录的时间理解。

### TUF-E hand experiments: research plan (draft)

These are implementation plans, not completed or registered experiments. Freeze a full versioned protocol including data hashes, group-level splits, hyperparameters, stopping rules, seed count, confidence intervals and quantitative acceptance thresholds before running final comparisons. Record all runs, including negative results. Never substitute a validation set for a held-out test.

- EXP-01 M1: acquire sufficiently many OakInk2 subjects, objects and labeled sequences with verified licensing; split by subject and object before creating windows. Compare majority / persistence, simple window classifier and compact GRU on macro-F1, per-class precision and recall. Existing single sequence is inadequate.
- EXP-02 M2: obtain verified continuous action intervals and a held-out annotated set; compare persistence/debounce with change-point detection. Use one-to-one matching of boundaries within ±200 ms only when the source frame rate and clocks are verified. Report precision, recall, F1, signed timing errors and false alarms per minute.
- EXP-03 M3: acquire paired Sparsh tactile observations and labels, verify sample timing and onset definitions, isolate sensor/session/object groups; compare a simple threshold and a sequence model. Report detection separately from prediction, event recall, false alarms per eligible hour and lead times. Bristol sample records pin positions but no validated labels/times were found.
- EXP-04: implement and version a resettable MuJoCo environment with actual action effects, independent safety guard and matched-seed comparisons to random, no-op, fixed-action, state-blind bandit and suitable BC/RL. Pre-register task success, safety, adaptation and latency measures, plus pivot/consensus/decay/skill ablations. No real hand commands. Offline recordings do not measure interactive learning.

The existing RoboMimic linear action-imitation baseline is exploratory and was run before this plan; it cannot be presented as a preregistered or held-out test result. Follow-up validation must use new independent test data and locked choices.

---

## 现有实现与进展

来源：`docs/robotics/progress.md`。本节保留原文内容，状态与数据按来源文档记录的时间理解。

### TUF-E × KAIHand implementation status

#### Completed

- Downloaded RoboMimic Lift PH v1.5 low-dimensional trajectories (simulated Panda), the Bristol TacTip archive and its 40 train/test recordings, one OakInk2 annotation and task-program archive, and one Sparsh DIGIT slip-label file. Raw data lives under `data/raw`, is Git-ignored and carries source-specific restrictions. See `data/manifests/sources.json` and `data/reports/data_quality.json` for provenance and SHA-256 hashes.
- Added a RoboMimic read-only episode adapter, Bristol frame-index reader, and OakInk2 task-program reader. The RoboMimic clock is nominal, derived from the source simulation `control_freq`; no physical timestamps are claimed. Bristol has no verified timestamps or onset labels in the downloaded files. The Sparsh and OakInk2 pickle files have not been loaded: pickle can execute code and must be handled in an isolated, source-verified workflow.
- Ran a train/validation offline linear behavior-cloning baseline on RoboMimic. See `data/reports/robomimic_baseline.json`. This is exploratory imitation error, not an interactive or TUF-E success metric. It uses the source validation mask, not an independent final test.
- Installed MuJoCo 3.2.7 and downloaded the Apache-2.0 MuJoCo Menagerie Shadow Hand at commit `c78175e250ba36b0c131b8886bdce64eb77bb22a`. A headless actuator probe connects it to `TUFEAgent` without automatic action probing; `data/reports/shadow_probe.json` records a 50-cycle API/physics smoke test. The object fell in this exploratory run, so it demonstrates neither grasping nor a useful policy. The 3.17.0 source install failed on this Intel Python; the 3.2.7 prebuilt wheel worked.
- Established synthetic adapter and bridge tests. Research plan and required gates are in `experiment-plan.md`.

#### Still required from the four-week plan

1. Verify source-specific rights and obtain sufficiently diverse data with reliable timestamps, action-mode labels, boundary labels and slip onsets. OakInk2's single sequence has one primitive; Sparsh's one label pickle has no accompanying image data. Do not claim M1/M2/M3 validation from these subsets.
2. Build train/validation/test partitions grouped by subject/object/session and produce label-quality and leakage reports. Train and evaluate the M1 GRU and M2 change-point baselines only when appropriate labels exist.
3. Acquire paired tactile frames and validated event timing; build M3 detection first and test advance warning only where supported.
4. Set up and verify a resettable MuJoCo hand environment and comparisons/ablations under locked budgets. The Shadow Hand probe is an initial MuJoCo implementation, not a grasping benchmark or a safety-certified controller. No skill crystallization/dissolution result exists.
5. Independently validate edge runtime, hardware safety and license implications before any KAIHand SDK or deployment.

#### Reproduce the available results

From the repository root, install `.[robotics-data,robotics-sim]` in the project Python environment, then:

```sh
python -m tufe.robotics.experiments.data_quality data/raw > data/reports/data_quality.json
python -m tufe.robotics.experiments.robomimic_baseline data/raw/robomimic/low_dim_v15.hdf5 --license-status 'dataset terms not yet independently verified' > data/reports/robomimic_baseline.json
python -m tufe.robotics.experiments.shadow_probe data/raw/models/shadow_hand/scene_right.xml > data/reports/shadow_probe.json
python -m pytest -q tests/robotics
```

Data files are not committed. Obtain them from the URLs in the manifest, honor their terms and verify SHA-256 against the audit report. The 12 GiB available at start was insufficient for the PDF's proposed 12 GB DexYCB subject and full collections, so only bounded subsets were downloaded.

---

## Robotics 基础接口说明

来源：`tufe/robotics/README.md`。本节保留原文内容，状态与数据按来源文档记录的时间理解。

### Robotics research foundation

This package provides validated episode/stream contracts, read-only logged transitions, and a bridge for resettable interactive **simulations**. It does not connect to KAIHand, train models, infer slip, certify safety, or turn offline episodes into interactive environments. See `docs/tufe-kaihand-technical-solution.md` for the proposed roadmap and experiment gates.

A `Stream` retains native integer-nanosecond timestamps, a clock identifier, units, values, and a boolean validity mask. Zero is a valid reading; invalid samples remain distinguishable. Streams are immutable copies. `Episode` records source, version, license, and adapter version; these fields must reflect the actual source. Clock alignment, annotations, external tensor storage, provenance hashes, adapters and grouped dataset splits remain to be implemented before real-data experiments.

`recorded_transitions` accepts aligned streams only, yields the recorded action and adjacent valid states, and skips invalid samples. It performs no interpolation or counterfactual inference. Different sampling rates require an explicitly designed, causal alignment step.

`SimulatedHandDomain` calls the simulator's explicit reset and configures fixed individual consensus so `TUFEAgent` initialization does not perform its normal random-action calibration. It requires every observer value; the legacy engine otherwise treats missing values as `b00`. The caller must stop after termination/truncation and reset before another action. The legacy engine's `run()` does not stop on these flags, so use a bounded `run_cycle()` loop only with an environment that does not terminate mid-loop, or handle termination outside the agent. This bridge is a research scaffold, not a real-time or physical safety controller.

Run the synthetic tests from the repository root:

```sh
../tuf/bin/python -m pytest -q tests/robotics
```

---

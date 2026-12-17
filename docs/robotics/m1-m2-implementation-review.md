# KAIHand M1/M2 proof of concept: implementation review

Status: design and data-readiness review, 16 December 2026. No GRU has been trained and no manual labels or M1/M2 evaluation results have been produced.

## 1. Decision

Build an offline, reproducible prototype first. Use independently labeled, continuous hand trajectories to estimate an action mode at each timestamp (M1) and detect changes between modes (M2). The first M2 baseline should be a causal, debounced threshold over the M1 probabilities. Only add BOCPD as a separately evaluated alternative after this baseline works. Produce an HTML or SVG timeline with ground-truth intervals, predicted probabilities, estimated boundaries and matched / unmatched events, plus a machine-readable report.

These are research modules adjacent to the TUF-E engine. They do not control hardware or demonstrate interactive self-learning. After offline verification, expose their outputs as optional observations with explicit missingness; never turn recorded data into an interactive `DomainSpec.act()`.

## 2. Current readiness and gaps

| Item | Current state | Consequence |
| --- | --- | --- |
| OakInk2 | One downloaded annotation pickle plus task-program metadata; the inspected sequence has one `wipe` interval. Source program labels are not independent human validation for a model trained on those same labels. | Acquire more sequences with supported labels, multiple actions, subjects and objects; verify annotation timing and units. One interval cannot test action transitions or generalization. |
| RoboMimic Lift PH | 200 simulated Panda episodes; 180 train and 20 validation. Low-dimensional inputs and actions, no verified hand-mode/boundary labels. | Useful for pipeline debugging only, not M1/M2 performance claims. Existing train/valid are not an independent final test. |
| Bristol / Sparsh | Pin positions or a single slip-label file, no aligned hand action-mode labels in current local subsets. | Do not invent M1/M2 labels from tactile data. |
| Current adapter | `tufe/robotics/adapters/oakink2.py` assumes the second element of a two-hand interval tuple is present and emits one global primitive. | Left-only intervals can fail, and simultaneous left/right actions require distinct per-hand intervals. Fix and test source parsing before building labels. Verify endpoint inclusivity from the actual source specification. |
| Dependencies | NumPy, SciPy and h5py are present; PyTorch and plotting tools are not. | Add a separately pinned/optional ML dependency after confirming the local platform wheel; the core package and offline adapters should remain usable without it. |

Source annotations / pickles must be inspected only via a verified isolated process: loading pickle can execute code. Confirm dataset access, precise source version, associated dependencies and permissions before processing. Preserve all source and derived-data license restrictions.

## 3. Data and manual-validation contract

1. Define a versioned label ontology before labeling: e.g. `idle`, `approach`, `grasp`, `hold`, `adjust`, `release`, `unknown`. These are proposals, not presumed OakInk2 labels. Create an explicit mapping between source primitives and these modes; leave unmappable segments `unknown` rather than forcing a label. Because `wipe` is a task primitive rather than inherently a hand state, resolve it with source evidence or exclude it from this ontology.
2. Choose the unit of prediction: left hand and right hand each have their own per-timestep mode, with a separate optional two-hand interaction field. Store `start_ns` inclusive / `end_ns` exclusive on a verified source clock, along with annotator ID, review status, ontology version, episode ID, video/stream hashes and rationale / uncertainty. Record source frame ID alongside time when available. Never convert frame numbers to seconds until the source frequency and mapping have been verified.
3. An independent annotator labels the validation episodes using raw video/trajectory views without seeing model predictions. Have a second annotator independently label a representative subset; record disagreements and an adjudication process. Store both original annotations and adjudicated labels. Mark obscured or ambiguous intervals as `unknown` and exclude them under a frozen rule, while reporting their coverage.
4. Group-split by subject/session/object *before* any windowing; ensure episodes, identities, sessions and objects do not leak across splits. If a single disjoint split cannot cover required classes, report that limitation rather than mixing the groups. Preserve a separate untouched test partition, kept out of training and tuning. Split manifests should list episode IDs, source hashes and group keys.
5. A validation record should include `episode_id`, `hand`, `start_ns`, `end_ns`, `mode`, `annotator_id`, `ontology_version`, and `review_status`. A separate boundary record can refer to the transition timestamp and preceding/following modes. Never put synthetic example labels into the actual validation set. Human labor and access to source videos are required; they cannot be replaced by generated labels.

## 4. Proposed implementation

### M1: causal GRU

- Adapter produces features in a consistent ordered schema: joint/pose values, optional velocity and modality masks. Use real source timestamps and a train-fitted normalization; causal alignment must not inspect future samples. No absent sensor is encoded as a valid zero.
- Define a compact unidirectional PyTorch `nn.GRU(input_size=F, hidden_size=64, num_layers=2, batch_first=True)` followed by a `Linear(64, K)` classification head. `F`, `K`, temporal sampling, receptive history, masks and checkpoint metadata are explicit config parameters. This is a starting hypothesis, not an edge performance claim. Reference: https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html.
- Train with cross-entropy on labeled, non-padding and non-unknown frames; fit normalization and any class weights on training data only. Reset recurrent state at episode boundaries and after explicitly handled gaps. Compare against majority/persistence and a non-recurrent window classifier with identical inputs and splits. Fix training seeds and record config, package versions, source hashes and checkpoint hash.
- Report macro-F1, per-class precision/recall and support, confusion matrix, coverage for unknown/abstained frames, and calibration on the held-out set. Compute uncertainty with episodes or groups as the independent unit, not individual correlated frames. Tune confidence thresholds on validation only, then freeze them before test.

### M2: streaming baseline

- Maintain a current mode and a candidate new mode. Switch only if the candidate posterior passes a tuned confidence threshold and remains the leading mode for a fixed minimum duration; emit one boundary with both the inferred transition time and decision/emission time. Use only information at or before emission. Handle long gaps and unknown/low-confidence intervals explicitly rather than silently creating transitions.
- BOCPD is optional: document its observation likelihood, hazard, run-length cap and missing-data policy, then compare it against the same threshold baseline on the same splits. Do not assume posterior entropy alone localizes a boundary or that BOCPD automatically improves results.
- Define which ground-truth transitions count; exclude episode starts/ends and uncertain intervals by a fixed rule unless separately annotated as events. Use one-to-one chronological event matching within the frozen tolerance. Report event precision, recall and F1, unmatched predictions, missed boundaries, detection latency and false alarms per eligible minute. The white paper's ±200 ms and F1 ≥0.85 are provisional hardware acceptance targets, not validated results.

### Artifacts

- `tufe/robotics/annotations/`: typed annotation records, schema validation and provenance checks; an initially **empty** manual-label manifest.
- `tufe/robotics/models/action_gru.py`: trainable model with causal inference and explicit reset; optional PyTorch dependency.
- `tufe/robotics/models/boundary.py`: stateful threshold detector and optional BOCPD.
- `tufe/robotics/experiments/m1_m2.py`: source-aware split loading, training, evaluation and reproducible configuration.
- `data/annotations/`: local annotator outputs, held out and Git-ignored if they contain source-derived or restricted data. Commit only schemas and manifests whose license permits it.
- `data/reports/`: JSON and human-readable report plus one timeline per reviewed episode showing ground truth, predicted mode/probability and boundary markers, with a legend and exact clock basis. A plot of one sample is a debugging visualization, not a validation report.

## 5. Work sequence and acceptance

1. **Data audit:** fix bimanual parsing; obtain a small set of complete, diverse sequences and video/pose access. Verify licenses, clocks, actual labels and feature availability. Exit: documented counts, coverage, label mappings, source hashes and no train/test group overlap.
2. **Manual labels:** create instructions and independently annotate a held-out sample with second-review/adjudication. Exit: versioned label files, uncertainty/disagreement summary and enough transitions/classes to make metrics interpretable; publish counts before training.
3. **M1:** train baselines and GRU on training groups; use validation for tuning, freeze model, run untouched test. Exit: mode-recognition report with per-class and group metrics, predictions and reproducible commands.
4. **M2:** implement threshold baseline, optionally BOCPD, tune only on validation and evaluate on untouched test; render aligned timelines. Exit: one-to-one event metrics, timing error and visualization with provenance.
5. **TUF-E integration:** add an opt-in observation adapter that carries probabilities, timestamps, quality and masks without mutating legacy behavior. Unit-test missing streams, recurrent resets and no future leakage. Keep hardware control outside this research prototype.

A proposed ±200 ms F1 threshold cannot be meaningfully checked before timestamps and independent labels exist. The lack of a validation set is an outstanding research task, not an implementation detail to bypass.

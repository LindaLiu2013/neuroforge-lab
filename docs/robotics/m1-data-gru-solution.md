# M1 action-mode recognition: data and GRU solution

Status: research and implementation proposal, 16 December 2026. No new human annotations, trained GRU, or model performance claims were created as part of this review.

## Decision

Use OakInk2 complex-task sequences as the first source for a **human-hand, offline action-mode proof of concept**, with independently annotated evaluation data. Treat the project's RoboMimic simulation as an engineering smoke test, not hand-mode ground truth. Once KAIHand data is available, build a distinct, separately evaluated robot adaptation; human pose does not contain KAIHand's tactile, current, temperature, or joint telemetry.

## Evidence and data acquisition

- The OakInk2 paper describes 627 sequences, including 264 complex-task sequences, 9 participants, 75 objects and synchronized 30 fps RGB cameras. It also describes 3D pose and per-hand task primitives. See https://openaccess.thecvf.com/content/CVPR2024/papers/Zhan_OAKINK2_A_Dataset_of_Bimanual_Hands-Object_Manipulation_in_Complex_Task_CVPR_2024_paper.pdf.
- The project's locally downloaded `data/raw/oakink2/program.tar` contains 627 `program_info` JSON files. A local, non-pickle audit counted 325 sequence program records with at least three entries. This is a **screening count of program entries**, not verified sequential, non-overlapping transitions, subject coverage, sample quality or frame rates. The local dataset currently contains just one preview pose-annotation pickle and no corresponding downloaded video; that sequence's inspected program contains only `wipe`.
- Two initial multi-entry screening candidates, not claimed to have different subjects, are `scene_01__A003++seq__7c8015df8645965d920d__2023-04-21-21-05-08` (32 entries) and `scene_02__A007++seq__82851505eab82005b6e2__2023-05-15-18-55-06` (25 entries). Inspect video and subject/object metadata before selecting; file tokens such as A003 are not assumed to identify people. Full coverage must be measured from metadata.
- Official format documents `frame_id_list`, `mocap_frame_id_list`, `raw_mano` pose coefficients and separate `primitive_lh`, `primitive_rh`, `obj_list_lh` and `obj_list_rh`. An interval being `None` means unavailable, not idle. https://github.com/oakink/OakInk2/blob/dev/README.md
- The dataset repository reports CC BY-SA 4.0, but review the exact version, model dependencies, recordings, derived-data terms and intended use before shipping any product. https://huggingface.co/datasets/kelvin34501/OakInk-v2
- Local free disk was approximately 12 GiB at review; the full OakInk2 repository is far larger. Inspect actual LFS sizes and select individual annotation and video tarballs under a bounded storage budget. Download source video and matching annotation, program, hashes and metadata for each selected sequence; do not assume all files or access permissions are present. Do not process untrusted pickle files in the main environment; use an isolated, least-privilege conversion process with no credentials or network and preserve provenance.

## Training target and labels

Keep two separate label levels:

1. **Source primitive task** (`wipe`, `scoop`, etc.) from OakInk2, separately per hand. This can support a first source-label benchmark using the source's semantics.
2. **Hand-state modes** (`idle`, `approach`, `grasp`, `hold`, `adjust`, `release`, `unknown`) are proposed definitions requiring human annotation and evidence. A task such as `wipe` is not automatically any one of these states. Decide which target and label version each experiment predicts. Do not merge the two ontologies or use missing source intervals as `idle`.

For each hand, annotate continuous, non-overlapping half-open intervals with `sequence_id`, `hand`, `start_frame`, `end_frame`, `mode`, `annotator_id`, `ontology_version`, review state, provenance, and an `unknown` code. Retain the source frame indices. Add `start_ns/end_ns` only after confirming the mapping between video and motion-capture frame IDs, frame-rate / missing-frame behavior, clock origin and interval endpoint convention; the paper's 30 fps video figure does not prove the rate or alignment of every motion or program interval.

Draw selected evaluation sequences from held-out groups before reviewing predictions; have an independent human annotate each, with another blinded reviewer for a representative subset. Preserve independent annotations, uncertainty and adjudicated results, plus inter-annotator agreement and coverage. A project team member or external annotator must actually perform this work; source labels or simulated labels are not independent manual validation. Do not include any predicted labels in the annotation UI before first-pass completion.

Construct source-linked, disjoint train, validation and untouched test manifests before generating windows. Aim for subject-disjoint testing where actual participant metadata permits; separately report object-held-out tests, since requiring every subject and object to be disjoint simultaneously can leave insufficient class coverage. Record group membership, classes, interval counts, and transitions; stop if no defensible independent groups exist. Fix every sequence, derived split and object mapping before training.

## GRU and controls

- Shared per-hand unidirectional two-layer GRU, 64 hidden units as a starting hyperparameter, with a K-class head per timestep and explicit hand identity. `nn.GRU(..., batch_first=True, bidirectional=False)` accepts `[batch,time,features]`; see https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html.
- Define features available at inference first: per-hand joint rotations and positions in documented frames, derived velocities from **past** frames only, hand presence and quality masks. Fit feature statistics only on training groups. Never use the label, future frames, object identity/pose, or future motion unless those are explicitly available in the deployment contract. Reset recurrent state at sequence boundaries and gaps; mask unknown and padded timesteps in loss and metrics.
- Cross-entropy on training labels, with class weighting only estimated from training data. Tune architecture, stopping and thresholds on validation only; freeze before untouched test. Evaluate each hand, per-class precision/recall/F1 and support, macro-F1, confusion matrix, coverage and grouped confidence intervals. Report inference latency on target hardware separately from recognition quality.
- **Majority baseline:** predict the most common training label for every valid timestep.
- **Persistence baseline:** for a realistic causal task, use the previous **predicted** output after initialization (or a separately specified simple observation-based state updater). A previous **ground-truth** label at every timestep is an oracle diagnostic, not a deployable baseline; the pure persistence model cannot detect new actions without an input-based updater.
- Add a per-frame linear classifier or small MLP and/or causal feature threshold so a motion-sensitive non-recurrent baseline is compared under the same observations, masks and budget. Compare against GRU on the same frozen split and selected label ontology.

## Environment and integration

The current `../tuf` uses Python 3.11 x86_64 and NumPy 2.4.6. PyTorch announced deprecation of macOS x86 builds after 2.2, so check actual compatible wheel availability and NumPy compatibility rather than installing the newest release into the existing environment. https://dev-discuss.pytorch.org/t/pytorch-macos-x86-builds-deprecation-starting-january-2024/1690

Recommend a **separate reproducible M1 training environment** (pinned supported Python/torch/NumPy and package hashes) so the installed MuJoCo/data environment remains intact. A dedicated Linux or Apple-silicon environment with a currently supported PyTorch build is preferable for repeatable training if available; verify the actual platform before selecting versions. Run a GRU forward/backward and serialization smoke test first. No hardware or latency claims follow from this check.

Proposed work items:

1. Correct `tufe/robotics/adapters/oakink2.py` to parse left/right intervals independently, preserve per-hand source primitives and object IDs, `None` and overlapping intervals; add targeted tests. Confirm source endpoint semantics before mapping to half-open labels. The current function takes the second interval only and can fail on left-only entries.
2. Add an auditable sequence inventory and group-aware split manifest generator; convert verified source annotations to an interoperable safe format with source/version/hash and timestamp provenance. Represent absent data using explicit masks. Annotator tooling should support synchronized video and hand trajectory, then export a separate, versioned annotation record.
3. Implement optional `tufe/robotics/models/action_gru.py`, loaders and baselines; add streaming inference and state reset. Feed results into a standalone M1 evaluation, not into the causal `DomainSpec.act` interface.
4. Freeze a protocol, train against verified source or human labels, and evaluate on independent manual ground truth. Deliver a model card and report with counts, splits, labels, per-class scores, coverage, uncertainty, failure cases and reproducible commands. Output probabilities and confidence as timestamped observations for later opt-in integration.

## Open decisions / blockers

- A real manual validation set requires source video, reliable participant identity/group metadata and qualified humans to annotate/review; none have yet been obtained or completed here.
- Which of source task primitives and hand-state modes is the first deliverable must be explicit. They answer different questions.
- Verify frame conversion and object split coverage from actual downloaded files. Do not assume `Axxx` names are subjects or that the paper's video fps describes motion-capture samples.
- EXP-01 is perception evaluation; it cannot by itself establish TUF-E self-learning or performance on a KAIHand device.

# OakInk2 M1 preparation and model card

Branch `robotic-hand`, base `a225023eb416919f2dcc423b5be4aecc6963d09d`. EXP-01 remains blocked. There are zero independent annotations, zero fitted OakInk2 checkpoints and no recognition, latency or hardware results. The target is human per-hand state, version `hand-state-v1`. No source primitive maps automatically to a state, including the string `hold`.

## Access and evidence

The [OakInk2 release by Zhan et al.](https://huggingface.co/datasets/kelvin34501/OakInk-v2/tree/21705616140d726607027e70d58b7837f442ffd8) was publicly readable without credentials. Its card lists [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Review recording, derivative and MANO/SMPL-X terms separately before reuse or distribution. [Protocol and LFS hashes](../../data/manifests/m1_protocol.json) pin the five downloaded source files. The program tar hash also matches the earlier repository audit. Raw files, local reports and future annotator outputs stay outside Git.

All 627 program IDs have both image and preview listings. Image tars alone total 2,094,710,599,680 bytes. The two examples in the spec require 20,589,434,880 and 9,458,432,000 bytes each for images. With 7.5 GiB free initially, I chose the two smallest image tars among programs with at least three entries. The 2.5 GB source budget covered 2,269,881,765 bytes including matching previews and program. Local raw directory including indexes and ID exports occupied 2.27 GB, inventory under 1 MB, isolated environment about 969 MB and uv cache about 946 MB. About 3.4 GiB remained.

| Sequence | Image IDs per camera | Mocap IDs | Image ID strides (stride × count) |
|---|---:|---:|---|
| scene_02__A005++seq__1ad80ac24ce6491d2bba__2023-04-20-10-00-01 | 540 (1–2158) | 0–2158 | 2×1, 3×2, 4×532, 5×3, 6×1 |
| scene_03__A007++seq__cde365a9ea4646fefe6f__2023-04-19-10-46-32 | 584 (2–2339) | 0–2342 | 2×1, 3×13, 4×552, 5×15, 6×1, 7×1 |

Each image ID appears in the contiguous mocap ID list. All four camera PNG filename lists per recording match exactly. Program bounds fit the mocap ranges. The [official preview](https://github.com/oakink/OakInk2/blob/502a02809b50b7f5d0037f92a1ccd2a479051ad1/src/oakink2_preview/viz/gui.py#L694-L697) and [dataset loader](https://github.com/oakink/OakInk2/blob/502a02809b50b7f5d0037f92a1ccd2a479051ad1/src/oakink2_toolkit/dataset.py#L209-L229) use half-open intervals. These checks establish ID consistency only. Capture-time origin, actual elapsed times, dropped-frame behavior, synchronization error and pose quality remain unresolved. Obtain authoritative clock records or a verified mapping before populating nanoseconds or deriving velocities. Do not multiply by the paper's video period or assume a fixed stride.

The fetcher uses an empty-environment subprocess with resource limits and a Linux seccomp allowlist denying network and file opens before static opcode inspection. It reads only integer ID lists without executing pickle instructions. The [subsequent isolated extraction](m1-extraction.md) exported source pose coefficients and camera calibration. Tracking quality still requires independent review.

## Candidate registry

The local `data/derived/oakink2.json` includes every sequence, paired file hashes and sizes, per-hand class counts, object IDs, candidate lists, split membership and two detailed audits. Repeated generation produced SHA-256 `147535551e5f556356167c48da66bc6a38b2709a6a2689f9a8e572050b33e652`.

325 programs have at least three entries. Of these, 210 have a change between different named primitives at adjoining endpoints on at least one hand. This screen cannot certify continuous observation or identify the paper's complex-task subset. Missing hands remain unavailable. Gaps count separated intervals on the same hand. No same-hand overlaps were found in this screen.

| Provisional split | Sequences | With adjacent change | Object IDs | Primitives | Hand intervals | Missing hands | Gaps | Adjacent changes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 126 | 106 | 20 | 24 | 1277 | 725 | 573 | 412 |
| Validation | 102 | 58 | 52 | 25 | 1189 | 397 | 812 | 113 |
| Test | 97 | 46 | 30 | 31 | 1138 | 230 | 776 | 121 |

Connected components link whole sequences through any shared program object ID, including per-hand lists. Component sizes are 122, 102, 97, 2 and 2. The largest three seed separate partitions, then remaining components go to the least filled relative to 3:1:1. No object ID crosses partitions. IDs may denote parts. Verify physical object aliases before freezing. Only `hold` and `rearrange` appear in every split as source primitives. Screened examples include the provisional test group. See [EXP-01A](m1-participants.md) for the separate participant design using author-confirmed Axxx and Oxxx identifiers. Session mappings remain open. Run `partition` with verified group lists and stop if fewer than three components remain. Report subject-only and object-only analyses separately if joint separation fails. The human training entry point requires all three dimensions disjoint.

## Human review and input contract

1. Resolve clocks, pose conversion, session IDs, physical object mappings and rights. Freeze whole groups before annotation or windowing. Keep the [empty manual registry](../../data/manifests/m1_manual.json) separate from inventory and synthetic tests.
2. Independent humans view synchronized raw cameras and trajectories without predictions or program suggestions. Label each hand consecutively in source IDs, inclusive start and exclusive end. Use idle for visible rest, approach for directed pre-contact motion, grasp for establishing control, hold for stable control, adjust for repositioning under control, release for relinquishing control and unknown for uncertain or obscured spans. Record uncertainty and rationale. Resolve definitions on pilot groups before held-out labeling.
3. Have a second blinded human label a representative subset. Preserve both originals, quantify agreement, class/transition support and unknown coverage by hand and group, then adjudicate disagreements separately. Provenance fields cannot establish independence by themselves.
4. Store local JSON per sequence with `lh` and `rh` arrays matching [Interval](../../tufe/robotics/annotations/__init__.py). Training accepts only adjudicated human records tied to both source hashes. Use numeric NPZ with int64 `frame_ids` and `timestamps_ns`, float [T,D] `lh_pose` and `rh_pose`, boolean [T] `lh_present`, `lh_quality`, `rh_present`, `rh_quality`. Use verified joint positions or rotation coordinates with meaningful differences and documented units. Exclude object and label features.
5. Supply a reviewed JSON manifest with status `reviewed-human-v1`, features containing `frame`, `units`, `clock_evidence`, ordered `pose_columns` and positive `max_gap_ns`. Under `splits`, each of `train`, `validation`, `test` maps sequence IDs to rows containing `subject`, `session`, `objects` (list), relative paths `file` and `labels`, and `video_sha256`, `pose_sha256`, `features_sha256`, `labels_sha256`. Review source evidence before setting status. Confirm all six classes and adequate independent group counts before proceeding.

## Reproduction and limits

Linux x86-64, CPython 3.12.14, curl and libseccomp.so.2 were used. Run from repository root.

```sh
python3.12 -m venv .venv
uv pip install --require-hashes -r docs/robotics/m1-linux.lock --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
.venv/bin/python -m tufe.robotics.experiments.oakink_fetch
.venv/bin/python -m tufe.robotics.experiments.oakink_inventory
.venv/bin/python -m pytest -q -rs
# Only after human review and data gates
.venv/bin/python -m tufe.robotics.experiments.m1_m2 data/annotations/reviewed.json data/derived/m1-run-01
```

The optional CPU pipeline fits training statistics only. Each segment uses pose, backward velocity, velocity availability, presence, quality and hand identity. Invalid observations and long gaps reset history. Variable-length segments avoid padding. Unknown targets are masked. Use one StreamPredictor per hand with the checkpoint normalization and identical feature ordering. Pure persistence repeats its majority initialization and therefore ties majority. A linear frame classifier and a shared two-layer 64-unit unidirectional GRU use cross-entropy, Adam 0.001, five epochs and seed 42. Earliest maximum validation macro-F1 selects each checkpoint.

Validation outputs include timestamped probabilities, confidence, per-hand and pooled confusion, fixed six-class macro-F1, class support, precision, recall, F1, Brier score, coverage over all frames and subject bootstrap intervals (1,000 draws when feasible). The runner leaves test files closed. Freeze thresholds, independent test eligibility, margin and run budget before any final evaluation. No robot control or self-learning inference follows.

Initial verification yielded 15 passing tests and one unrelated Shadow Hand skip because MuJoCo was absent. Synthetic tests exercise forward/backward, checkpoint reload, masks, past-only differences, stream resets, provenance rejection, clock checks and group leakage. No synthetic output belongs in a manual registry.

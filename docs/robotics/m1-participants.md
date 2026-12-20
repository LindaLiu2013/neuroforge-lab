# EXP-01A · Generalization to unseen OakInk2 participants

This exploratory design supersedes the 325-sequence participant audit. It does not change the separate object screen. No hand-state labels, training results or test predictions were created.

[Zhan confirmed](https://github.com/oakink/OakInk2/issues/24#issuecomment-7689738690) that each full Axxx or Oxxx code persists across scenes and dates. A001 and O001 are distinct. The [TaMF lists](https://github.com/oakink/OakInk2-TaMF/tree/4cb9c461b92c032715374bd252c7179c70a14bde/asset/split) cover 431 training, 39 validation and 157 test recordings. All nine people occur in both training and test. Those lists cannot measure performance on unseen people.

## Cohort and fold assignment

Use the pinned [design](../../data/manifests/m1_participants.json) before generating any windows. Of 627 sequences, 325 have at least three program entries. O003 has none that qualify. Remove both pilot recordings from all partitions. Keep other recordings by A005 and A007 together by person. Exposure to pilots from these two people limits claims of completely unseen participants during development. Report a sensitivity summary excluding those two test folds. No one has independently certified continuity or hand-state coverage in these 323 sequences.

Each subject serves once as test and once as validation, with the next code in sorted order used for validation, wrapping around. The six other people supply training data. Keep both hands, all cameras and all derived samples together.

| Test person | Validation person | Train | Validation | Test | Test sequences with adjacent source changes | Object IDs shared with train | Test primitives absent in train |
|---|---|---:|---:|---:|---:|---:|---:|
| A001 | A002 | 280 | 8 | 35 | 13 | 52 | 1 |
| A002 | A003 | 254 | 61 | 8 | 3 | 12 | 0 |
| A003 | A004 | 180 | 82 | 61 | 34 | 38 | 1 |
| A004 | A005 | 206 | 35 | 82 | 60 | 55 | 1 |
| A005 | A007 | 209 | 79 | 35 | 23 | 59 | 0 |
| A007 | A008 | 226 | 18 | 79 | 62 | 59 | 1 |
| A008 | O001 | 300 | 5 | 18 | 10 | 28 | 0 |
| O001 | A001 | 283 | 35 | 5 | 3 | 21 | 0 |

Objects may recur. Session identifiers remain unknown. A source primitive such as hold provides no automatic hand-state target. Keep the 208 candidates with adjacent changes as a descriptive subgroup only.

## Evaluation plan

1. Before any training, lock eligible IDs, hashes, pose quality rules, clock evidence, independent annotations and adjudication. Only the excluded pilot recordings are currently available locally. Publish per-hand support and unknown rates before training. Stop if any train or validation partition lacks a target mode. Report absent held-out modes and retain all folds, including failures.
2. Start each fold from scratch. Fit normalization on training features alone. Use identical causal inputs and valid samples for majority, prediction persistence, linear and shared 2×64 GRU comparisons. For both learned models use seed 42, Adam 0.001 and five epochs. Select the earliest maximum validation macro-F1. Freeze all fold choices before revealing any test scores. No tuning across outer test results.
3. Pool both hands within each held-out person and score all six fixed modes with zero for undefined F1. Exclude unknown and invalid samples and report coverage, confusion, per-hand scores and class support. Average the eight participant macro-F1 values equally. Report paired GRU minus linear as the primary difference and both constant controls separately. Resample eight paired participant scores with replacement 10,000 times at seed 42 for a descriptive 95% percentile interval. Show every fold because training sets overlap and only eight people contribute. No acceptance or deployment claim.
4. This registry is intentionally separate from the reviewed training manifest. The existing training guard requires simultaneous object, session and participant separation. A future reviewed participant-only runner must enforce the frozen assignments and source hashes while reporting object overlap. Never relabel this metadata as human review.

## Reproduction

With the previously fetched sources available, run from the repository root.

```sh
.venv/bin/python -m tufe.robotics.experiments.oakink_inventory
.venv/bin/python -m tufe.robotics.experiments.oakink_participants
.venv/bin/python -m pytest -q -rs
```

The second command needs only the inventory and protocol. It writes explicit sequence lists, source support, overlap diagnostics and input hashes to Git-ignored `data/derived/m1_participants.json`. Expected SHA-256 is `08e9d78ce0994d71cc8a7ea05cf92f5786d1c8fa267383484dc51e1d53c1d6b0`.

## Evidence to consult before contacting the authors

- **Timing.** The [stream reader](https://github.com/oakink/OakInk2/blob/502a02809b50b7f5d0037f92a1ccd2a479051ad1/src/oakink2_preview/dataset/stream_preview.py#L67-L98) indexes images and annotations by frame ID. Compare local *.ids.json files with [capture rates](https://github.com/oakink/OakInk2/issues/22#issuecomment-6758590642). Ask whether every ID increment represents one elapsed 120 Hz tick, what anchors zero, and how dropped, interpolated or repeated samples are indicated. Image strides of 2–7 alone cannot distinguish causes.
- **Sessions.** The [task loader](https://github.com/oakink/OakInk2/blob/502a02809b50b7f5d0037f92a1ccd2a479051ad1/src/oakink2_toolkit/dataset.py#L332-L406) exposes sequence keys. Ask for a sequence-to-session table and how recalibrations, retakes and recording breaks define a session. Dates alone are insufficient.
- **Object identity.** In [object_affordance.tar](https://huggingface.co/datasets/kelvin34501/OakInk-v2/blob/21705616140d726607027e70d58b7837f442ffd8/object_affordance.tar), consult [instance_id.json, object_affordance.json and object_part_tree.json](https://github.com/oakink/OakInk2/blob/502a02809b50b7f5d0037f92a1ccd2a479051ad1/README.md#L324-L355). Trace each part to its [root](https://github.com/oakink/OakInk2/blob/502a02809b50b7f5d0037f92a1ccd2a479051ad1/src/oakink2_toolkit/dataset.py#L95-L106). [Issue 12](https://github.com/oakink/OakInk2/issues/12#issuecomment-3076820252) confirms separate articulated parts. Ask whether distinct roots can represent one physical prop or identical copies share a root.
- **Pose quality.** The [schema](https://github.com/oakink/OakInk2/blob/502a02809b50b7f5d0037f92a1ccd2a479051ad1/README.md#L233-L275) lists translations and coefficients. The [world frame](https://github.com/oakink/OakInk2/issues/22#issuecomment-3972765342) does not specify length units. Ask for units of both hand translations and camera extrinsics, plus per-hand flags for invalid tracking, occlusion, fitting and interpolation. The [loader's in-range masks](https://github.com/oakink/OakInk2/blob/502a02809b50b7f5d0037f92a1ccd2a479051ad1/src/oakink2_toolkit/dataset.py#L207-L230) describe primitive coverage and padding. They cannot certify tracking quality.

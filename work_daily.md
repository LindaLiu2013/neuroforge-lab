# OakInk2 M1 daily log

Keep only the three most recent UTC dates, newest first. Merge updates for the same day and remove the oldest entry when adding a fourth date.

## 2026-12-21

- Pushed the wrist overlays and added [portable drafts and offline packaging](docs/robotics/m1-pilot.md) for the two pilots. Drafts preserve both timelines, the selected frame and pending edits. Complete first-pass exports stay separate.
- Tested the extracted pages in Chromium over localhost with both camera archives. Synthetic draft recovery and invalid-input checks passed. Direct file navigation was blocked by managed browser policy.
- Next, have independent reviewers try the pilot using separate IDs and draft folders. No human annotations were generated.

## 2026-12-20

- Built [EXP-01A](docs/robotics/m1-participants.md) and its [reproducible protocol](data/manifests/m1_participants.json). Excluding both pilot recordings left 323 sequences across eight participants. Of these, 208 contain adjacent source primitive changes.
- Verified that each sequence appears once in testing and once in validation across eight folds. Each fold separates six training participants, one validation participant and one test participant. All folds share object IDs across training and testing.
- Ran the suite. 23 tests passed and the optional MuJoCo test was skipped. No independent human labels or OakInk2 model scores exist yet.
- [Mapped object parts and exported pilot poses](docs/robotics/m1-extraction.md). The 102 screened IDs resolve to 71 root instances. The pilot-excluded object split has 125 train, 102 validation and 96 test sequences. Both numeric NPZ exports and calibration data reproduced exactly across runs.
- Added optional [wrist trails](docs/robotics/m1-pilot.md#wrist-trails) in all four camera views. Checked both pilot recordings in Chromium and tested annotation export with a synthetic fixture.
- Next, confirm frame timing and gaps, session boundaries, physical object aliases, pose units and validity flags before formal evaluation.

## 2026-12-19

- Verified [persistent participant codes](https://github.com/oakink/OakInk2/issues/24#issuecomment-7689738690), [30 fps RGB and 120 Hz pose capture](https://github.com/oakink/OakInk2/issues/22#issuecomment-6758590642) and the [motion-capture world frame](https://github.com/oakink/OakInk2/issues/22#issuecomment-3972765342).
- Audited the [published TaMF splits](https://github.com/oakink/OakInk2-TaMF/tree/4cb9c461b92c032715374bd252c7179c70a14bde/asset/split). All nine participants appear in both training and test. The initial 325-sequence audit motivated a separate participant-held-out design.

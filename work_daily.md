# OakInk2 M1 daily log

Keep only the three most recent UTC dates, newest first. Merge updates for the same day and remove the oldest entry when adding a fourth date.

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

## 2026-12-18

- [Screened 627 sequences](docs/robotics/m1-oakink2-preparation.md), identified 325 with at least three program entries and prepared provisional object-disjoint splits. Verified four camera ID lists for each of two pilot recordings. Kept 2.27 GB of source data outside Git.
- Implemented the causal GRU, majority, persistence and linear baselines. Tested training on synthetic fixtures.
- Built the [blind pilot viewer](docs/robotics/m1-pilot.md) with separate hand timelines, interval checks and first-pass JSON export. Pilot labels remain excluded from training.

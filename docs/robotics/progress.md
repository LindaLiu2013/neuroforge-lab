# TUF-E × KAIHand implementation status

## Completed

- Downloaded RoboMimic Lift PH v1.5 low-dimensional trajectories (simulated Panda), the Bristol TacTip archive and its 40 train/test recordings, one OakInk2 annotation and task-program archive, and one Sparsh DIGIT slip-label file. Raw data lives under `data/raw`, is Git-ignored and carries source-specific restrictions. See `data/manifests/sources.json` and `data/reports/data_quality.json` for provenance and SHA-256 hashes.
- Added a RoboMimic read-only episode adapter, Bristol frame-index reader, and OakInk2 task-program reader. The RoboMimic clock is nominal, derived from the source simulation `control_freq`; no physical timestamps are claimed. Bristol has no verified timestamps or onset labels in the downloaded files. The Sparsh and OakInk2 pickle files have not been loaded: pickle can execute code and must be handled in an isolated, source-verified workflow.
- Ran a train/validation offline linear behavior-cloning baseline on RoboMimic. See `data/reports/robomimic_baseline.json`. This is exploratory imitation error, not an interactive or TUF-E success metric. It uses the source validation mask, not an independent final test.
- Installed MuJoCo 3.2.7 and downloaded the Apache-2.0 MuJoCo Menagerie Shadow Hand at commit `c78175e250ba36b0c131b8886bdce64eb77bb22a`. A headless actuator probe connects it to `TUFEAgent` without automatic action probing; `data/reports/shadow_probe.json` records a 50-cycle API/physics smoke test. The object fell in this exploratory run, so it demonstrates neither grasping nor a useful policy. The 3.17.0 source install failed on this Intel Python; the 3.2.7 prebuilt wheel worked.
- Established synthetic adapter and bridge tests. Research plan and required gates are in `experiment-plan.md`.

## Still required from the four-week plan

1. Verify source-specific rights and obtain sufficiently diverse data with reliable timestamps, action-mode labels, boundary labels and slip onsets. OakInk2's single sequence has one primitive; Sparsh's one label pickle has no accompanying image data. Do not claim M1/M2/M3 validation from these subsets.
2. Build train/validation/test partitions grouped by subject/object/session and produce label-quality and leakage reports. Train and evaluate the M1 GRU and M2 change-point baselines only when appropriate labels exist.
3. Acquire paired tactile frames and validated event timing; build M3 detection first and test advance warning only where supported.
4. Set up and verify a resettable MuJoCo hand environment and comparisons/ablations under locked budgets. The Shadow Hand probe is an initial MuJoCo implementation, not a grasping benchmark or a safety-certified controller. No skill crystallization/dissolution result exists.
5. Independently validate edge runtime, hardware safety and license implications before any KAIHand SDK or deployment.

## Reproduce the available results

From the repository root, install `.[robotics-data,robotics-sim]` in the project Python environment, then:

```sh
python -m tufe.robotics.experiments.data_quality data/raw > data/reports/data_quality.json
python -m tufe.robotics.experiments.robomimic_baseline data/raw/robomimic/low_dim_v15.hdf5 --license-status 'dataset terms not yet independently verified' > data/reports/robomimic_baseline.json
python -m tufe.robotics.experiments.shadow_probe data/raw/models/shadow_hand/scene_right.xml > data/reports/shadow_probe.json
python -m pytest -q tests/robotics
```

Data files are not committed. Obtain them from the URLs in the manifest, honor their terms and verify SHA-256 against the audit report. The 12 GiB available at start was insufficient for the PDF's proposed 12 GB DexYCB subject and full collections, so only bounded subsets were downloaded.

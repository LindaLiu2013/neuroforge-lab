# OakInk2 instance audit and pilot pose extraction

Run from the repository root with the [Linux environment](m1-oakink2-preparation.md) and libseccomp. The optional fetch includes the [object archive](https://huggingface.co/datasets/kelvin34501/OakInk-v2/blob/21705616140d726607027e70d58b7837f442ffd8/object_affordance.tar). It reuses verified existing pilot files. The [extraction manifest](../../data/manifests/m1_extraction.json) pins its digest and the inventory version.

```sh
.venv/bin/python -m tufe.robotics.experiments.oakink_fetch --objects
.venv/bin/python -m tufe.robotics.experiments.oakink_inventory
.venv/bin/python -m tufe.robotics.experiments.oakink_extract
.venv/bin/python -m pytest -q -rs
```

The extra download was 169,963,520 bytes. Local raw data including indexes totals 2.44 GB within the 2.5 GB budget. New outputs occupy 2.47 MB under Git-ignored `data/derived/oakink_numeric/`. Retain source restrictions. Two extractions yielded identical SHA-256 digests for all four outputs. The digest of `report.json` was `6b7677879cc9d9516dab99887e859a5c787d183e10baa0c115f8f8795da7b842`.

## EXP-01B provisional object split

The generator reads four bounded JSON members without unpacking meshes. Every ID in the part tree has a unique root. The 75 roots of 216 nodes agree with both instance_id.json and the is_instance flags. All program object IDs map successfully. The 627 records reference 74 roots and two records have empty object lists. Neither empty record passed the three-entry screen.

The 325 screened sequences reference 102 program IDs mapping to 71 roots. Regrouping whole sequences by connected root IDs preserved the original 325-sequence assignments exactly. After excluding the two viewer pilots, the five components contain 121, 102, 96, 2 and 2 sequences. The following split is recorded in `instances.json` alongside the part map, names and sequence memberships.

| Partition | Sequences | Unique root IDs |
|---|---:|---:|
| Train | 125 | 14 |
| Validation | 102 | 36 |
| Test | 96 | 21 |

The three root sets are disjoint. Distinct roots may still refer to the same physical prop. This split does not enforce participant separation. Keep it separate from [EXP-01A](m1-participants.md). Keep instance names, source primitives and split information out of the blind viewer.

## Source coefficients and calibration

The isolated worker handles only the two hash-pinned previews. It runs in an empty environment under CPU and address-space limits and a Linux syscall allowlist that denies file opens and networking. It parses an allowlisted subset of opcodes as inert data. It never resolves pickle globals, calls reducers, runs object constructors from the stream or loads nested Torch pickles. It checks tensor layout and CPU float storage, then returns primitive JSON and numeric bytes. Unsupported layouts fail closed. Do not generalize this decoder to other releases without review.

| Pilot | Motion frames per hand | Images per camera | Numeric checks passed per hand |
|---|---:|---:|---:|
| A005 | 2,159 | 540 | 2,159 |
| A007 | 2,343 | 584 | 2,343 |

Open each sequence NPZ with `np.load(path, allow_pickle=False)`. Each hand has source `__pose_coeffs` [T,16,4], `__tsl` [T,3] and `__betas` [T,10] with the lh or rh prefix. These are MANO parameters, not decoded joint positions. Each `_numeric_ok` mask checks finite values and coefficient norms within 0.0001 of one. It cannot identify occlusion or tracking errors. Never substitute it for presence or tracking-quality labels.

The exact join is `frame_ids[image_rows] == image_ids`. Use camera_serials and the camera names in report.json to index cam_intr [4,N,3,3] and cam_extr [4,N,4,4]. The egocentric extrinsics change with frame ID in both pilots. The other three remain constant. Matrix checks cover finiteness, homogeneous rows and proper rotations. No interpolation, time conversion or length scaling was applied. Translation units, physical clock mapping and tracking flags remain unresolved. No training labels or performance estimates were generated.

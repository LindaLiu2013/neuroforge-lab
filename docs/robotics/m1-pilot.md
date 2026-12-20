# M1 blind pilot viewer

Use the two recordings only for pilot review. Keep them out of future untouched evaluation. Each reviewer needs an independent copy of the blank page and the corresponding source image archive. Withhold program labels, model predictions and other reviewers’ work.

After the fetch and inventory commands in [M1 preparation](m1-oakink2-preparation.md), run from the repository root on the machine holding the archives.

```sh
.venv/bin/python -m tufe.robotics.annotations.pilot
.venv/bin/python -m http.server 8732 --bind 127.0.0.1 --directory data/derived/pilot
```

Open [the local index](http://127.0.0.1:8732/) in a modern browser on that machine. Select a page, then choose the matching uncompressed tar in `data/raw/oakink2/`. The generator verifies the archive and indexes four cameras. The browser checks each displayed PNG against its digest. Files stay local. Stop the local server with Ctrl+C.

1. Enter a pseudonymous reviewer ID. Select a hand and scrub with the slider or arrows. Click a view to enlarge it. Playback uses an arbitrary review speed. Image IDs match across cameras. Physical times and trajectories are unavailable.
2. Apply the [label guide](m1-oakink2-preparation.md#human-review-and-input-contract). Enter source frame IDs directly or use the current ID buttons. The end ID belongs to the next interval. Use unknown for unobservable spans including before the first image or after the last when applicable. Record uncertainty.
3. Click an interval to edit or delete it. Cover the complete indicated range on each hand. Export requires contiguous coverage without overlaps. The page keeps edits in memory only. Finish and export before closing it.
4. Keep each original JSON under a separate reviewer folder in Git-ignored `data/annotations/pilot/`. The pose hash identifies the paired preview archive only. The viewer never reads pose tensors. The status `pilot_first_pass` is excluded from training. Keep adjudication and original independent reviews separate.

Step 1 handoff needs evidence for the capture clock, identity and session mappings, physical object aliases and usage rights. To add projected trajectories, include reviewed pose data with units, coordinate frame, frame IDs, validity masks and camera calibration or verified image coordinates.

# M1 blind pilot viewer

Use the two recordings only for pilot review. Keep them out of future untouched evaluation. Each reviewer needs an independent copy of the blank page and the corresponding source image archive. Withhold program labels, model predictions and other reviewers’ work.

After the fetch, inventory and numeric export commands in [M1 extraction](m1-extraction.md), run from the repository root on the machine holding the archives.

```sh
.venv/bin/python -m tufe.robotics.annotations.pilot
.venv/bin/python -m http.server 8732 --bind 127.0.0.1 --directory data/derived/pilot
```

Open [the local index](http://127.0.0.1:8732/) in a modern browser on that machine. Select a page, then choose the matching uncompressed tar in `data/raw/oakink2/`. The generator verifies the archive and indexes four cameras. The browser checks each displayed PNG against its digest. Files stay local. Stop the local server with Ctrl+C.

1. Enter a pseudonymous reviewer ID. Select a hand and scrub with the slider or arrows. Click a view to enlarge it. Playback uses an arbitrary review speed. Image IDs match across cameras. Physical timing remains unverified. Optional wrist trails are described below.
2. Apply the [label guide](m1-oakink2-preparation.md#human-review-and-input-contract). Enter source frame IDs directly or use the current ID buttons. The end ID belongs to the next interval. Use unknown for unobservable spans including before the first image or after the last when applicable. Record uncertainty.
3. Click an interval to edit or delete it. Cover the complete indicated range on each hand. Export requires contiguous coverage without overlaps. The page keeps edits in memory only. Finish and export before closing it.
4. Keep each original JSON under a separate reviewer folder in Git-ignored `data/annotations/pilot/`. The pose hash identifies the paired preview archive only. The page contains only projected wrist paths from the numeric export. No source primitive, model prediction or trajectory is written to the annotation JSON. The status `pilot_first_pass` is excluded from training. Keep adjudication and original independent reviews separate.

## Wrist trails

Both hands start hidden. Enable **Left** (teal L) or **Right** (orange R) independently under the camera grid. Choose the current marker alone or a fading path through up to 8, 16 or 24 earlier RGB images. Toggle the trails off to inspect the original image. Hand visibility controls are independent of the hand selected for labeling.

The generator verifies the NPZ digest, paired preview and ID hashes, exact image-to-motion rows and camera serials. It reads numeric arrays with pickle disabled. When both the report and numeric file are absent the page remains video-only. An inconsistent export stops generation. Regenerate the pages after changing inputs. Keep these source-derived HTML files local.

The [OakInk2 example](https://github.com/oakink/OakInk2/blob/502a02809b50b7f5d0037f92a1ccd2a479051ad1/src/oakink2_preview/launch/viz/seg_3d.py#L127-L210) centers MANO at joint zero and adds the hand translation. We use that translation as the estimated wrist location. Every earlier point in the trail is transformed to the **displayed image's camera** using that image's world-to-camera extrinsic and intrinsic matrices. This keeps the trail in the current perspective when the egocentric camera moves. No future images, interpolation or assumed frame rate enter the calculation.

An invalid numeric pose interrupts the trail, even between image samples. Points behind the camera or outside the image are hidden. A projected marker can still be occluded or misplaced. Translation and camera offsets are assumed to use a common scale. Absolute units and tracking quality remain unverified. Use the video to judge contact and mark uncertainty explicitly. Wrist estimates provide no finger articulation, contact labels or independent human evidence.

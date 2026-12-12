# BigThree100 full squat acquisition and pose preprocessing

Source: [official dataset site](https://digital-media-lab.uni-bremen.de/BigThree100/),
[catalog](https://digital-media-lab.uni-bremen.de/BigThree100/catalog.json), and
[squat annotations](https://digital-media-lab.uni-bremen.de/BigThree100/filter%20csvs/Participant%20Table%20-%20Labeling%20Squats.csv).
All video and derived data below are Git-ignored. No model was trained or changed.

## Acquisition

- The official catalog lists **403 squat MP4s** across **101 participants**. All 403
  individual URLs were downloaded or reused, with matching official `Content-Length`.
  The total is **8,803,173,638 bytes**; **8,461,430,342 bytes** were newly acquired
  after reusing 22 existing videos. Each file has a saved ETag, byte count, and local
  SHA-256 receipt. A second complete local pass checked all 403 SHA-256 values
  against their receipts. No partial transfers remain.
- The source labels contain **404 squat set rows**. `P7SQ1` is absent from the
  catalog, and its expected individual URL returns HTTP 404. Three other P7 sets
  are present, so all 101 participants are represented.
- `P99SQ2` was downloaded at the official size (**13,893,680 bytes**), but the
  source MP4 has no `moov` atom and OpenCV cannot open it. The first and last
  1 MiB match the official HTTP 206 responses. Its file and receipt are retained;
  no landmarks or rep timings were fabricated for it. Its source rep count is `N/A`.
- Only squat MP4 endpoints were used. The three IMU CSVs from the earlier pilot
  remain; no additional IMU, bench-press, or deadlift files were downloaded.

Raw files: `data/raw/bigthree100/data/`; inventory and receipts:
`data/raw/bigthree100/endpoint_inventory.json` and
`data/raw/bigthree100/receipts/`. Download code: `scripts/bigthree100_acquire.py`.

## Named-error distribution in the 403 available sets

The positive sets overlap. There are **103 sets with all six flags `n`** and
**159 sets with at least two positive flags**. The available sets contain
**10,069 declared repetitions**; `P99SQ2` has no numeric rep count.

| Source field | Positive sets | Participants | Valid explicit numbered rep references | Positive sets marked `all` |
| --- | ---: | ---: | ---: | ---: |
| Missing Proper Depth | 154 | 49 | 402 | 117 |
| Excessive Forward Lean | 93 | 38 | 860 | 36 |
| Rounding Back | 32 | 11 | 223 | 10 |
| Heels Off Ground | 90 | 28 | 323 | 68 |
| Knee Caving In | 47 | 20 | 66 | 31 |
| Overarching Back | 94 | 28 | 110 | 84 |

An explicit reference is a source ordinal, not a source frame interval. `all`
remains a set-scoped token and is **not** expanded into per-rep labels. Three
numbered references exceed the source rep count: `P5SQ4` knee `40` versus 10,
`P22SQ4` knee `39` versus 25, and `P59SQ3` back `12-20` versus 15. They are
retained with `out_of_bounds` status. Original rows and parsed scopes are in
`data/processed/bigthree100/label_audit.json` and
`source_positive_annotations.jsonl`.

## MediaPipe cache and alignment

- The existing research pipeline uses MediaPipe Tasks Pose Landmarker Full in
  VIDEO mode. **402 decodable videos** from **101 participants** have both
  front-left and side-right caches at **15 fps** (every second source frame).
  Every decodable source is 1920×1088 at 30 fps. The 5 fps pilot caches remain
  separately in `landmarks/`; the new data is in `landmarks_15fps/`.
- There are **804 validated view caches**, totaling **837,734,705 bytes** and
  **434,696 sampled frames per view**. Poses were detected in **434,548 front**
  and **433,473 side** sampled frames. A separate cache check validated the
  set/view IDs, source annotations, video/model hashes, array shapes, frame
  indices, and increasing timestamps in all 804 caches.
- With the exploratory threshold of a complete relevant joint chain in at
  least 80% of sampled frames, **402 front views** are usable for knee tracking
  and **401 side views** for depth, heel, and torso tracking. All **101
  participants** retain at least one usable side view. `P6SQ1` has very poor
  side pose coverage (432/1,563 detected frames; no valid lower-body chain)
  and is excluded from the side-view usable count. The side-view usable sets
  cover **10,029 declared reps**; all 402 front-view usable sets cover 10,069.
  A visible joint chain does not verify spinal curvature or label correctness.
- A fixed side-hip peak detector produced **10,051 candidate squat bottoms**.
  Its count matches the source in **398 sets covering 9,968 declared reps**.
  It disagrees for `P3SQ1` (41 candidates/40 declared), `P6SQ1` (19/40,
  unusable side pose), `P72SQ1` (15/14), and `P76SQ4` (8/7). Candidate
  timestamps are not source-provided rep boundaries. They remain in a
  separate CSV without error labels. `P99SQ2` has neither a decodable video
  nor a source rep count.

Processed audits: `data/processed/bigthree100/pose_audit_15fps.json`,
`rep_bottom_audit_15fps.json`, `rep_bottom_candidates_15fps.csv`,
`cache_validation_15fps.json`, and `source_video_exceptions.json`.
Preparation code: `scripts/bigthree100_prepare.py`.

These are weighted barbell squats. Any later bodyweight-squat experiment should
preserve the exercise variant and participant grouping, and should keep
set-scoped positives separate from source-explicit rep ordinals.

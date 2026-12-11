# Curl pilot: independent review instructions

The 30 side-view clips in the private `review_media/` folder are aliases of original [Multi-View Fitness v3](https://data.mendeley.com/datasets/kgbb3yn47p/3) videos. The private `pilot/manifest.csv` preserves original filenames, source good/bad labels, subject IDs, hashes and provenance. **Do not open that manifest while reviewing.** The source's good/bad clip label is not a named-error label. The queue is a working sheet, not validated ground truth.

## How to review

1. Make a separate copy of `reports/curl/review_queue.csv` for each reviewer. Enter a reviewer ID in every row. Open the aliased `video_path`; use its original time axis, including the first decoded frame at 0 seconds.
2. For each anatomical arm, mark each complete visible curl repetition as `[start_s,end_s)` in seconds. The first frame belongs to the interval; the end does not. Correct or remove every `unverified_rule_proposal`. Add rows for missed reps; remove false proposals. A blank `needs_manual_intervals` row is a prompt to inspect that arm, not a claim that no rep occurred. Mark any uncertain boundary in `review_notes`.
3. For each reviewed rep, independently set each `*_status` to `observed`, `absent`, or `unknown`. Set its `*_assessable` to `yes`, `no`, or `unknown`. `absent` requires a sufficiently visible view and a complete relevant movement. If a criterion cannot be judged, use `unknown`; do not leave an unreviewed item as `absent`.
4. Record occlusion, body rotation, camera movement, background people, ambiguous anatomical side, incomplete clip boundaries and disagreements in `review_notes`. Keep both reviewers' original files. A qualified trainer should approve the rubric and adjudicate disagreements before training.

The definitions below are **provisional review prompts**, not validated exercise standards or numeric angle rules. Each applies to the working arm during one repetition in a level, fixed side view.

| Field | Observable pattern | Counterexample and `unknown` condition |
| --- | --- | --- |
| `upper_arm_swing` | Upper arm and elbow move forward/back with the lift relative to shoulder and torso, beyond the person's intended curl technique. | A small natural shoulder adjustment or change in camera perspective is not sufficient. Unknown if shoulder/elbow are hidden, body rotates, or technique variant makes the movement intentional. |
| `torso_sway` | Torso rocks forward/back in time with the curl, apparently assisting the lift or lower. | Ordinary posture adjustments between reps and camera shake are not automatically this error. Unknown if hip/shoulder axis is cut off, camera moves, or other people obscure the torso. |
| `incomplete_lifting` | The lifting phase ends before the reviewed intended top range for this person and variant. | A different prescribed range or mobility limit is not automatically an error. Unknown when top position is occluded, clip begins mid-rep, or intended range is unclear. |
| `incomplete_extension` | The lowering phase ends before the reviewed intended bottom/extension position, then another lift begins. | A controlled pause with subsequent full lower is not this error. Unknown when lower position is hidden, clip ends mid-rep, or intended range is unclear. |

Anatomical left/right is the person's side, independent of image mirroring. For the far arm, which is frequently occluded in these side views, `unknown` is expected. Do not infer an arm's label from the visible near arm. If one clip contains several reps with different quality, label each separately; never copy the clip's source good/bad label into a rep row.

The queue deliberately uses aliased filenames so the source quality is less visible. Preserve the mapping in private `pilot/manifest.csv`. To transfer completed reviews into `spotter-annotations-v1`, keep one `reps.csv` row per `(physical_rep_id, video_id, reviewer)` and four `errors.csv` rows per reviewed rep, with separate assessability and reviewer fields. Use `start_inclusive_end_exclusive`. Resolve the contract's consent/provenance fields accurately for this third-party public dataset before claiming the four-file contract validates; a CC BY license is not itself an individual participant consent record. Keep raw media, reviewer sheets and identity details ignored by Git.

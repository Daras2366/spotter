# Spotter annotation contract v1 (Phase 8A)

These four CSVs define **proposed annotation records**, not an approved exercise standard. Files in `examples/` are synthetic illustrations with fake IDs and placeholder checksums; they are **not training data**. Real recordings and participant annotations belong only under Git-ignored `data/`, after consent and rights review. The validator checks structure, references and permitted values; it cannot verify consent, video contents or reviewer expertise.

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m annotations.validate annotations\examples
.\.venv\Scripts\python.exe -m annotations.validate data\annotations\pilot_v1
```

The second command is for a future private pilot. It requires exactly `manifest.csv`, `reps.csv`, `errors.csv`, `activity.csv` in that folder, UTF-8 with the exact headers shown in `examples/`. Do not put real data under `annotations/examples/`.

## Keys, time, and unknowns

`manifest.csv` has one row per actual **video view**, with a unique `video_id`, pseudonymous `subject_id`, `session_id`, declared exercise/variant/view, positive FPS, consent scopes separated by `|`, use scope and video SHA-256. Current exercise/variant IDs are `squat/bodyweight`, `curl/standing_dumbbell`, `shoulder_press/standing_dumbbell`; view IDs are `front`, `side`, `diagonal`. Recording consent is required; `sharing` or `public_demo` use needs the matching consent scope. These strings document permission claims but do not replace signed consent. The checksum must be computed from the actual video before real use. Do not track names, contact details or the ID-to-person key in Git.

`reps.csv` has one row per `(physical_rep_id, video_id, reviewer)`. The same physical rep ID links synchronized views, but timestamps may differ by camera. A rep ID must not cross subject, session, dataset, exercise or variant. `arm` is `left`, `right` or `bilateral`; squats are bilateral. Intervals use seconds and **[start inclusive, end exclusive)**, with `boundary_convention=start_inclusive_end_exclusive`. A reviewer may mark `partial_status=observed|absent|unknown`; the operational definition of a partial rep still needs approval. Separate reviewers can provide independent intervals; adjudication must be preserved as a separate provenance step, not silently overwrite either row.

`errors.csv` has one row per `(physical_rep_id, video_id, error_id, reviewer)` with `status=observed|absent|unknown`, `view_assessable=yes|no|unknown`, notes and schema version. `unknown` is **never** a negative label. A missing row also means **unreviewed**, not absent. Only an assessable, supported view can receive `observed` or `absent`. A reviewer can mark a supported view `unknown` because of occlusion or ambiguity. A second reviewer adds another row; disagreements remain visible until adjudicated.

`activity.csv` records independently reviewed `[start_s,end_s)` intervals of `exercise`, `idle`, `transition` or `unknown`, with optional linked physical rep, tri-state partial status and optional completion-event timestamp inside a linked exercise interval. Blank event means **unlabelled**, not a verified negative. Per reviewer, activity intervals in one video cannot overlap. The validator does not infer idle or event labels from pose or the curl tracker.

All reviewer-supplied rows must use `schema_version=spotter-annotations-v1`. Validator IDs and timestamps are structural checks, not evidence that physical repetitions actually match across cameras; reviewers must confirm synchronization. A future adapter must keep the original annotations, map any source-specific boundary convention explicitly and check duration/frame alignment before converting to v1.

## Candidate error taxonomy: definitions still require trainers

| Exercise | Candidate ID | View | What reviewers must operationalize |
| --- | --- | --- | --- |
| Bodyweight squat | `insufficient_depth` | side | Task-specific depth criterion, camera placement, and borderline counterexamples. |
| Bodyweight squat | `incomplete_standing` | side | Evidence for a real observable completion pattern; **not supported yet by EC3D's label list**. |
| Bodyweight squat | `excessive_forward_lean` | side | Task-relative torso criterion, anthropometry and camera-pitch counterexamples. |
| Bodyweight squat | `knees_inward` | front | Which phase and limb alignment establish the label; account for occlusion. |
| Bodyweight squat | `feet_too_wide` | front | Stance criterion relative to the individual and exercise goal. |
| Bodyweight squat | `heel_lift` | side | Candidate added for REHAB26; heel visibility and trainer definition required. |
| Bodyweight squat | `lateral_torso_lean` | front | Candidate added for REHAB26; distinguish lateral lean from forward lean. |
| Bodyweight squat | `excessive_stance_width`, `rounded_back` | front / side | Reserved candidates from the Phase 8A.2 audit; neither has approved per-rep target data here. |
| Standing dumbbell curl | `upper_arm_swing`, `torso_sway`, `incomplete_extension` | side | Planned IDs only; define arm-specific evidence and view quality later. |
| Standing dumbbell curl | `incomplete_lifting` | side | Reserved additional candidate; trainer-reviewed intended top range and ambiguity rules required. |
| Standing dumbbell press | `uneven_press`, `torso_lean`, `incomplete_extension` | front/side as in validator | Planned IDs only; define dumbbell visibility and bilateral agreement later. |

No ID is a universal safety rule. A side-only video cannot confirm `knees_inward` or `feet_too_wide`; a front-only video cannot confirm the three side squat candidates. EC3D's instruction classes should remain mutually exclusive **source classes** until simultaneous, independently reviewed mistakes are verified. The pilot contract allows multilabel reviews, but no model targets are approved yet.

`feet_too_wide` and `excessive_stance_width` are separate reserved names until a trainer approves one shared definition; do not merge existing rows automatically. REHAB26's `ERR_KNEES_INSIDE` remains unmapped because its source definition includes ankle **or** knee movement, while `ERR_KNEES_FORWARD` is preserved as a source code but is not a generic Spotter warning. See the [measured acquisition report](../dataset_audit/phase8a2.md) and [provisional mapping](../dataset_audit/rehab26_label_mapping.json).

## First real collection and review checklist

1. Recruit **3–5 consenting adults** for a feasibility pilot, aiming for roughly **10–20 natural repetitions per exercise per person**. This is an annotation-workflow pilot, not a credible generalization sample. Record front and side views where the proposed label needs them, and check synchronization and framing. Keep natural pacing and safe light/no-weight movement; do not ask for painful or forced dangerous mistakes.
2. Obtain separate affirmative decisions for **recording**, **research/model training**, **sharing**, and **public demonstration**. Record withdrawal and deletion terms before filming. Use pseudonymous IDs; hold the identity key separately, access-controlled. Keep originals private, record SHA-256 and rights in the manifest, and define a deletion deadline with the participant. Delete recordings and derived features on withdrawal where the agreement permits; document any already-published exceptions before consent.
3. Before viewing model outputs, two qualified trainers define each label's observation window, task-relative criteria, counterexamples and `unknown` triggers. They approve a written rubric and examples. Do **not** create ground truth from joint-angle thresholds that the later model uses as inputs.
4. Reviewer A marks rep start/end, partial status, exercise/idle/transition/unknown intervals, and each applicable error separately. For each view, ask: full body visible? camera level? relevant joints visible? one person? label assessable? If no, use `unknown` and note why. Never infer `absent` from a missing row or unsupported view.
5. Reviewer B independently annotates a prespecified subset across people, views, and apparent error categories, blinded to Reviewer A and models. Keep both rows. Report per-error support, unknown and view-unassessable rates, raw agreement and a chance-adjusted statistic where class counts permit. Resolve disagreements with a documented third decision; preserve original rows.
6. Confirm that synchronized camera rows share one physical rep ID. Inspect representative clips against labels and boundaries. Validate CSVs and check that no IDs, recordings, derived data or consent forms enter Git.
7. Group all sessions and views by participant before any future split. Reserve **new independent participants** for external evaluation after definitions and model settings are frozen. The initial 3–5-person pilot cannot validate a deployable classifier.

**Reviewer checklist for each rep:** verify exercise/variant and camera; mark start/end and whether completion is observable; select arm if applicable; note partial/uncertain status; assess each view-supported candidate separately; record `observed`, `absent` or `unknown` and the reason; flag disagreement and request adjudication. A simple binary good/bad label is not a substitute for these rows.

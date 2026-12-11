# Webcam squat benchmark collection

This workflow records **bodyweight squat** videos only. The recorder opens a mirrored live preview so you can position yourself, then records the camera's negotiated, **unmirrored** resolution and FPS without saving UI, skeleton, or inference overlays. It does not resize or flip saved frames. AVI/MJPEG encoding is lossy, so “raw” here means original camera framing and image content before display or inference processing, not sensor-bitstream losslessness. A timestamp CSV records the measured time of every captured frame; use it for replay because a video container stores a nominal constant FPS even if capture stalls. Use `--headless` for automated immediate recording without a preview.

Use anonymous IDs such as `P001`, `S001`, and `P001_R01`. Keep any ID-to-person key separate from this repository. `data/` and `reports/` are Git-ignored. One manifest row belongs to one recording; all recordings by the same participant must receive the same future split.

## 1. Capture one clip

Run these commands from the repository root in **Windows PowerShell**. Close other applications using the camera. MSMF is the default Windows backend and uses the camera's default negotiated mode; inspect the resulting metadata to confirm the resolution and both reported and measured FPS. If camera 0 is unavailable, try `--camera 1`.

```powershell
$benchmarkRoot = 'data\webcam_benchmark'
$participantId = 'P001'
$sessionId = 'S001'
$recordingId = 'P001_R01'
$scenario = 'normal'
$view = 'side_left'
New-Item -ItemType Directory -Force -Path "$benchmarkRoot\raw", "$benchmarkRoot\annotations" | Out-Null
if (-not (Test-Path "$benchmarkRoot\manifest.csv")) { Copy-Item 'docs\webcam_benchmark_manifest_template.csv' "$benchmarkRoot\manifest.csv" }
.\.venv\Scripts\python.exe -m backend.webcam_record --seconds 30 --participant-id $participantId --session-id $sessionId --recording-id $recordingId --scenario $scenario --view $view --output "$benchmarkRoot\raw\${recordingId}.avi" --manifest "$benchmarkRoot\manifest.csv"
Get-Content "$benchmarkRoot\raw\${recordingId}.capture.json"
Import-Csv "$benchmarkRoot\manifest.csv" | Format-Table participant_id,session_id,recording_id,scenario,view,width,height,reported_fps,measured_fps,split
```

In the preview, adjust your position, press **Space** for a five-second countdown, then squat. The mirrored window shows a red recording indicator and elapsed/remaining time. A sound marks the start and end. Press **Q** to finish early; Q before recording cancels without saving a file or manifest row. The command also stops after 30 seconds. It writes `${recordingId}.avi`, `${recordingId}.timestamps.csv`, `${recordingId}.capture.json`, and one manifest row. Each recording ID must be new. The `video_sha256` in metadata and manifest identifies the exact saved file. Keep `session_id` with one participant only. The recorder starts in the camera's default mode without requesting a width or FPS; a mode that reports no usable FPS is rejected rather than guessed. Add `--headless` to the command for automated capture that starts immediately; Ctrl+C then stops early.

For a session covering all requested conditions, set the participant and session IDs above, then run this optional loop. It pauses before each clip so you can position the camera and explain the next condition. Use fresh IDs when repeating it for another participant or session.

```powershell
$benchmarkRoot = 'data\webcam_benchmark'
$participantId = 'P001'
$sessionId = 'S001'
$plan = @(
  @{ scenario = 'normal';       view = 'side_left' },
  @{ scenario = 'shallow';      view = 'side_left' },
  @{ scenario = 'mixed_depth';  view = 'side_right' },
  @{ scenario = 'heel_lift';    view = 'side_left' },
  @{ scenario = 'slow';         view = 'side_left' },
  @{ scenario = 'fast';         view = 'side_right' },
  @{ scenario = 'paused';       view = 'side_left' },
  @{ scenario = 'cropped';      view = 'side_left' },
  @{ scenario = 'front_facing'; view = 'front' },
  @{ scenario = 'non_squat';    view = 'side_left' }
)
for ($index = 0; $index -lt $plan.Count; $index++) {
  $recordingId = '{0}_S01_R{1:D2}' -f $participantId, ($index + 1)
  $scenario = $plan[$index].scenario
  $view = $plan[$index].view
  Read-Host "Set up $scenario in $view view, then press Enter"
  & .\.venv\Scripts\python.exe -m backend.webcam_record --seconds 30 --participant-id $participantId --session-id $sessionId --recording-id $recordingId --scenario $scenario --view $view --output "$benchmarkRoot\raw\${recordingId}.avi" --manifest "$benchmarkRoot\manifest.csv"
  if ($LASTEXITCODE -ne 0) { throw "Capture failed for $recordingId" }
}
```

| Scenario | Recording checklist | Annotation focus |
| --- | --- | --- |
| Normal | Whole body and both feet visible; several comfortable squats | Clear rep boundaries and assessable negatives where evidence supports them |
| Shallow | Complete descent and return at visibly limited depth | A shallow rep is still a **complete attempt** if the person returns to standing |
| Mixed depth | Alternate clearly different depths in one clip | Depth labels are independent for each rep |
| Heel lift | Include visible foot contact and any observable lift | Mark heel `unassessable` when floor contact cannot be seen |
| Slow | Longer descent and ascent | Check that pauses do not split one rep |
| Fast | Faster consecutive repetitions | Check missed or duplicate counts |
| Paused | Pause near the bottom and/or standing | Record one boundary pair per physical rep |
| Cropped | Deliberately place feet or lower legs partly outside frame | Mark the affected label `unassessable`; back may remain assessable |
| Front facing | Record squats facing camera | Side-view depth/back/heel labels are generally `unassessable` for this runtime |
| Non squat | Include standing, walking, sitting, and ordinary bends | Leave annotation CSV header-only if no squat attempts occurred; any predicted rep is extra |

Include both side orientations across participants, camera distances, lighting conditions, and a few tracking interruptions. Keep the camera fixed within each clip and write setup details in a private collection log. The scenario is a capture plan, **not** a ground-truth label.

## 2. Annotate before opening predictions

Review only the raw video and its measured frame timestamps. The review window shows the raw frame; its terminal prints `frame_index` and `timestamp_ms`. Use **d** for next frame, **a** for previous, and **q** to close. Write start/end times from this output. Use a second reviewer for uncertain form labels; keep each reviewer's CSV separately until adjudication. Do not use replay scores to choose labels or boundaries.

```powershell
$benchmarkRoot = 'data\webcam_benchmark'
$recordingId = 'P001_R01'
$video = "$benchmarkRoot\raw\${recordingId}.avi"
$times = "$benchmarkRoot\raw\${recordingId}.timestamps.csv"
$labels = "$benchmarkRoot\annotations\${recordingId}.csv"
New-Item -ItemType Directory -Force -Path "$benchmarkRoot\annotations" | Out-Null
if (-not (Test-Path $labels)) { Copy-Item 'docs\webcam_annotation_template.csv' $labels }
.\.venv\Scripts\python.exe -m backend.webcam_review --video $video --timestamps-csv $times
notepad $labels
.\.venv\Scripts\python.exe -m backend.webcam_evaluate --annotations $labels --validate-only
```

The annotation CSV has exactly `rep_id,start_ms,end_ms,attempt,depth,back,heel`. One row represents one physical attempt. Use `attempt=complete|partial|ambiguous`. For each form field use `detected|not_detected|ambiguous|unassessable` independently. For depth, review the lowest position against the agreed hip/knee criterion; for back, distinguish visible improper posture from normal forward torso inclination; for heel, require a visible heel and floor. Use `ambiguous` for borderline visible evidence and `unassessable` for missing view or landmarks. `not_detected` requires enough visible evidence. Do not turn a source model output into a label. Leave the file header-only after reviewing a clip with no squat attempts.

## 3. Replay and evaluate

Use the measured timestamp sidecar. Replay resizes a copy to the web capture limit, JPEG-encodes it at quality 78, and calls the same FastAPI decoder and squat runtime. It does **not** change the saved raw video. The browser's JPEG encoder may differ slightly, so this is pipeline parity, not byte-for-byte browser parity.

```powershell
$benchmarkRoot = 'data\webcam_benchmark'
$recordingId = 'P001_R01'
$video = "$benchmarkRoot\raw\${recordingId}.avi"
$times = "$benchmarkRoot\raw\${recordingId}.timestamps.csv"
$labels = "$benchmarkRoot\annotations\${recordingId}.csv"
$replayDir = "reports\webcam_benchmark\$recordingId"
.\.venv\Scripts\python.exe -m backend.webcam_replay --video $video --timestamps-csv $times --sample-fps 15 --output $replayDir
Get-Content "$replayDir\summary.json"
Get-Content "$replayDir\frames.jsonl" | Select-Object -First 1
Get-Content "$replayDir\reps.jsonl" | Select-Object -First 1
.\.venv\Scripts\python.exe -m backend.webcam_evaluate --replay-dir $replayDir --annotations $labels --output "$replayDir\evaluation.json"
Get-Content "$replayDir\evaluation.json"
```

`frames.jsonl` contains frame timestamps, phase, tracking/view status, detector states, uncalibrated scores, abstention reasons, tracker features, and eligible static features. `reps.jsonl` contains each completed rep's interval, depth score and features, back/heel window decisions and raw scores, tracking quality, bottom geometry, and abstention reasons. `summary.json` includes count and latency. The evaluator reports matched/missed/extra reps, count MAE, per-detector precision/recall/F1, confusion, and assessment coverage. Ambiguous and unassessable human labels are excluded from form accuracy. It does not estimate generalization from one recording.

## 4. Reserve participant groups

The manifest starts with `split=unassigned`. Before model selection in any later project phase, assign whole participants to `train`, `validation`, or untouched `test`. Never split recordings or views from one participant across groups. For example, after collecting multiple anonymous participants, reserve the IDs in `$testIds` and `$validationIds` and assign all of their rows together:

```powershell
$benchmarkRoot = 'data\webcam_benchmark'
$testIds = @('P009', 'P010')
$validationIds = @('P007', 'P008')
$manifestRows = Import-Csv "$benchmarkRoot\manifest.csv"
foreach ($row in $manifestRows) {
  if ($row.participant_id -in $testIds) { $row.split = 'test' }
  elseif ($row.participant_id -in $validationIds) { $row.split = 'validation' }
  else { $row.split = 'train' }
}
$manifestRows | Export-Csv "$benchmarkRoot\manifest.csv" -NoTypeInformation
$manifestRows | Group-Object participant_id | ForEach-Object {
  if (@($_.Group.split | Select-Object -Unique).Count -ne 1) { throw "Participant split leakage: $($_.Name)" }
}
```

No training or threshold changes are part of this workflow. Keep raw files, annotations, manifest, timestamp sidecars, and replay outputs together for later blinded evaluation.

"""Read-only replay of cached REHAB24-6 Camera17 knee angles."""
import csv
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from spotter_ml.exercises.squat.tracker import Observation, SquatTracker
from training.events import score_events


def main():
    results = []
    for folder in sorted(Path('data/processed/rehab24_6').glob('*_Camera17')):
        source = json.loads((folder / 'repetitions.json').read_text())
        truth = [round(int(r['last_frame']) * 1000 / 30) for r in source]
        tracker = SquatTracker()
        predictions, durations = [], []
        with (folder / 'frames.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                angle = lambda name: float(row[name]) if row[name] else None
                start = perf_counter()
                rep = tracker.update(Observation(int(row['timestamp_ms']), angle('left_knee_angle'), angle('right_knee_angle')))
                durations.append((perf_counter() - start) * 1000)
                if rep:
                    predictions.append(rep.end_ms)
        score = score_events([round(t * 30 / 1000) for t in predictions], tuple(source), 15)
        timing = [round(t * 1000 / 30) for t in score.matched_latency_frames]
        matched = score.tp
        results.append(dict(recording=folder.name, truth=len(truth), predicted=len(predictions),
                            scored_predicted=score.scored_pred_count,
                            matched=matched, missed=score.fn,
                            extra_scored=score.fp, unscored=score.unscored_pred_count,
                            timing_ms=timing,
                            tracker_p95_ms=sorted(durations)[int(.95 * (len(durations) - 1))]))
    tp = sum(r['matched'] for r in results)
    pred = sum(r['scored_predicted'] for r in results)
    all_pred = sum(r['predicted'] for r in results)
    true = sum(r['truth'] for r in results)
    precision, recall = tp / pred, tp / true
    print(json.dumps(dict(recordings=results, summary=dict(participants=len(results),
          truth=true, predicted=all_pred, scored_predicted=pred, matched=tp,
          missed=true-tp, extra_scored=pred-tp,
          unscored=all_pred-pred,
          precision=precision, recall=recall, f1=2*precision*recall/(precision+recall),
          count_mae=mean(abs(r['scored_predicted']-r['truth']) for r in results),
          mean_signed_boundary_ms=mean(t for r in results for t in r['timing_ms']) if tp else None,
          mean_absolute_boundary_ms=mean(abs(t) for r in results for t in r['timing_ms']) if tp else None)), indent=2))


if __name__ == '__main__':
    main()

"""Replay timestamped squat observations as JSON, or run a synthetic smoke test."""

import argparse
import json
from pathlib import Path

from spotter_ml.exercises.squat.tracker import Observation, SquatTracker


def replay(observations):
    tracker = SquatTracker()
    completed = []
    for observation in observations:
        rep = tracker.update(observation)
        if rep is not None:
            completed.append(rep)
    return tracker, completed


def synthetic_cycle(step_ms=33, tempo=1.0):
    for timestamp in range(0, round(3300 * tempo), step_ms):
        t = timestamp / tempo
        angle = 170 - 75 * max(0, min(1, (t - 300) / 800, (2700 - t) / 900))
        yield Observation(timestamp, angle, angle)


def evaluate(reps, expected_end_ms, tolerance_ms):
    """Compare endpoints for a fully annotated clip using one-to-one matching."""
    from training.events import score_events

    if (tolerance_ms < 0 or any(type(end) is not int or end < 0 for end in expected_end_ms)
            or sorted(set(expected_end_ms)) != expected_end_ms):
        raise ValueError("Expected strictly increasing nonnegative integer endpoints and tolerance")
    annotations = tuple({"first_frame": end - tolerance_ms, "last_frame": end}
                        for end in expected_end_ms)
    score = score_events([rep.end_ms for rep in reps], annotations, tolerance_ms)
    extra = score.fp + score.unscored_pred_count
    precision = score.tp / len(reps) if reps else 0.0
    recall = score.recall
    return {
        "expected": len(expected_end_ms),
        "detected": len(reps),
        "matched": score.tp,
        "missed": score.fn,
        "extra": extra,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "count_mae": abs(len(reps) - len(expected_end_ms)),
        "tolerance_ms": tolerance_ms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--observations", type=Path)
    parser.add_argument("--expected-ends", type=Path, help="JSON array of true end times in ms for a fully annotated clip")
    parser.add_argument("--tolerance-ms", type=int, default=500)
    args = parser.parse_args()
    if args.synthetic and args.expected_ends:
        parser.error("supply annotated endpoints with recorded observations")
    if args.synthetic:
        observations = synthetic_cycle()
        label = "synthetic fixture"
    else:
        if not args.observations.is_file():
            parser.error(f"replay observations missing: {args.observations}")
        observations = (Observation(**row) for row in json.loads(
            args.observations.read_text(encoding="utf-8-sig")))
        label = str(args.observations)
    tracker, reps = replay(observations)
    result = {
        "source": label,
        "completed": tracker.count,
        "partials": tracker.partials,
        "repetitions": [{"id": rep.id, "start_ms": rep.start_ms, "end_ms": rep.end_ms,
                         "valid_ratio": rep.valid_ratio} for rep in reps],
    }
    if args.expected_ends:
        try:
            expected = json.loads(args.expected_ends.read_text(encoding="utf-8-sig"))
            if not isinstance(expected, list):
                raise ValueError("Expected a JSON array of end times")
            result["evaluation"] = evaluate(reps, expected, args.tolerance_ms)
        except (OSError, ValueError) as error:
            parser.error(f"cannot evaluate replay: {error}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

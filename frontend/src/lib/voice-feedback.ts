import type { SquatInferenceResult } from "@/types/spotter";

const WORDS = {
  depth: "Try a deeper squat",
  back: "Check your back posture",
  heel: "Keep your heels down",
};

export class VoiceFeedback {
  private spoken = new Set<string>();
  private streaks = new Map<string, number>();
  private lastSpoken = -Infinity;
  private busy = false;
  private generation = 0;
  private pendingCounts: { key: string; words: string }[] = [];
  constructor(
    private synth: Pick<SpeechSynthesis, "speak" | "cancel">,
    private utterance: (text: string) => SpeechSynthesisUtterance,
    private cooldownMs = 5000,
  ) {}

  cancel() {
    this.generation++;
    this.synth.cancel();
    this.busy = false;
    this.streaks.clear();
    this.pendingCounts = [];
  }
  reset() {
    this.cancel();
    this.spoken.clear();
    this.lastSpoken = -Infinity;
  }

  accept(result: SquatInferenceResult, now: number, announceReps: boolean) {
    for (const name of ["back", "heel"] as const) {
      const detector = result.detectors[name];
      const key = `${name}:window:${detector.window_id}`;
      const eligible =
        detector.window_id != null &&
        detector.state === "prediction" &&
        detector.reason !== "last moving pose" &&
        detector.label === "source_error_detected";
      for (const previous of this.streaks.keys()) {
        if (previous.startsWith(`${name}:window:`) && (previous !== key || !eligible))
          this.streaks.delete(previous);
      }
      if (eligible) this.streaks.set(key, (this.streaks.get(key) ?? 0) + 1);
      if (eligible && this.streaks.get(key)! >= 3) this.say(key, WORDS[name], now);
    }
    const rep = result.completed_rep;
    if (!rep) return;
    if (rep.depth.state === "prediction" && rep.depth.label === "source_depth_criterion_failed")
      this.say(`depth:rep:${rep.rep_id}`, WORDS.depth, now);
    if (announceReps) this.say(`count:rep:${rep.rep_id}`, `Rep ${rep.rep_id}`, now, true);
  }

  private say(key: string, words: string, now: number, count = false) {
    if (this.spoken.has(key)) return;
    if (this.busy) {
      if (count && !this.pendingCounts.some((item) => item.key === key))
        this.pendingCounts.push({ key, words });
      return;
    }
    if (!count && now - this.lastSpoken < this.cooldownMs) return;
    const message = this.utterance(words);
    const generation = this.generation;
    this.busy = true;
    message.onend = message.onerror = () => {
      if (generation !== this.generation) return;
      this.busy = false;
      const next = this.pendingCounts.shift();
      if (next) this.say(next.key, next.words, Date.now(), true);
    };
    this.spoken.add(key);
    this.lastSpoken = now;
    this.synth.speak(message);
  }
}

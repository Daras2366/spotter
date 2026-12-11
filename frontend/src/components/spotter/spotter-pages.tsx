import { useEffect, useState, type FormEvent } from "react";
import { Link } from "@tanstack/react-router";
import {
  Activity,
  ArrowDownRight,
  ArrowRight,
  ArrowUpRight,
  BadgeCheck,
  BarChart3,
  CameraOff,
  Check,
  ChevronRight,
  CircleAlert,
  CircleHelp,
  Clock3,
  Dumbbell,
  Expand,
  Footprints,
  Info,
  Pause,
  Play,
  ShieldCheck,
  Sparkles,
  Timer,
  X,
} from "lucide-react";

import { demoWorkoutSnapshot, mockSessions, weeklyActivity } from "@/data/mock-data";
import { SUPPORTED_EXERCISES, type SessionQuality, type WorkoutSession } from "@/types/spotter";
import { loadSessions } from "@/lib/session-record";
import { SessionSummary } from "@/components/spotter/live-session-real";

const experimentalNote =
  "Note: This is experimental model feedback based on research datasets. It is not a certified coach and may be inaccurate. Use it for learning and self-tracking, not as authoritative training advice.";

function DemoBadge({ children = "Demo data" }: { children?: string }) {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-border/80 bg-card px-2.5 py-1 text-[10px] font-bold uppercase tracking-[0.08em] text-muted-foreground">
      <span className="size-1.5 rounded-full bg-coral" />
      {children}
    </span>
  );
}

function PageIntro({
  eyebrow,
  title,
  description,
  action,
}: {
  eyebrow: string;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="mb-6 flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
      <div className="min-w-0">
        <p className="mb-2 text-[10px] font-bold uppercase tracking-[0.18em] text-primary">
          {eyebrow}
        </p>
        <h2 className="text-[26px] font-bold tracking-tight text-foreground sm:text-[30px]">
          {title}
        </h2>
        <p className="mt-1.5 max-w-2xl text-sm leading-relaxed text-muted-foreground">
          {description}
        </p>
      </div>
      {action}
    </div>
  );
}

function Surface({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return (
    <section
      className={`rounded-[26px] border border-border/75 bg-card p-5 spotter-card-shadow sm:p-6 ${className}`}
    >
      {children}
    </section>
  );
}

function SectionHeading({
  title,
  subtitle,
  aside,
}: {
  title: string;
  subtitle?: string;
  aside?: React.ReactNode;
}) {
  return (
    <div className="mb-4 flex items-start justify-between gap-3">
      <div className="min-w-0">
        <h3 className="text-sm font-bold text-foreground sm:text-[15px]">{title}</h3>
        {subtitle && (
          <p className="mt-1 text-xs leading-relaxed text-muted-foreground">{subtitle}</p>
        )}
      </div>
      {aside}
    </div>
  );
}

function DisclaimerBanner() {
  return (
    <div className="mt-4 flex gap-3 rounded-[22px] border border-primary/15 bg-mint/80 px-4 py-4 sm:items-center sm:px-5">
      <div className="mt-0.5 flex size-9 shrink-0 items-center justify-center rounded-xl bg-card text-primary sm:mt-0">
        <Info aria-hidden="true" className="size-[18px]" />
      </div>
      <p className="text-xs leading-relaxed text-deep-teal sm:text-[13px]">{experimentalNote}</p>
    </div>
  );
}

function CameraPreview() {
  const [expanded, setExpanded] = useState(false);

  return (
    <div className={expanded ? "fixed inset-0 z-[60] bg-foreground/50 p-3 sm:p-8" : ""}>
      <div
        className={`relative overflow-hidden rounded-[24px] bg-linear-to-br from-peach via-butter/70 to-mint ${
          expanded ? "mx-auto h-full max-w-6xl" : "min-h-[280px] sm:min-h-[320px]"
        }`}
      >
        <div className="absolute inset-0 bg-foreground/5" />
        <svg
          role="img"
          aria-label="Illustrative side-view bodyweight squat pose"
          viewBox="0 0 100 100"
          preserveAspectRatio="none"
          className="absolute inset-0 size-full opacity-75"
        >
          <g
            className="stroke-primary"
            fill="none"
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth="0.7"
          >
            <path d="M40 23 L44 36 L54 42 L61 42 L71 43" />
            <path d="M44 36 L43 48 L51 57 L58 66 L49 84 L46 91" />
            <path d="M51 57 L60 63 L55 74 L66 84 L69 90" />
          </g>
          <g className="fill-primary stroke-card" strokeWidth="0.55">
            <circle cx="40" cy="23" r="1.65" />
            <circle cx="44" cy="36" r="1.65" />
            <circle cx="54" cy="42" r="1.5" />
            <circle cx="61" cy="42" r="1.5" />
            <circle cx="71" cy="43" r="1.5" />
            <circle cx="51" cy="57" r="1.65" />
            <circle cx="58" cy="66" r="1.65" />
            <circle cx="49" cy="84" r="1.5" />
            <circle cx="46" cy="91" r="1.5" />
            <circle cx="60" cy="63" r="1.65" />
            <circle cx="55" cy="74" r="1.5" />
            <circle cx="66" cy="84" r="1.5" />
            <circle cx="69" cy="90" r="1.5" />
          </g>
        </svg>

        <div className="absolute left-3 top-3 flex flex-wrap items-center gap-2 sm:left-4 sm:top-4">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-card/95 px-2.5 py-1.5 text-[10px] font-bold text-foreground shadow-sm">
            <span className="size-1.5 rounded-full bg-coral" />
            Demo preview
          </span>
          <span className="hidden rounded-full bg-card/90 px-2.5 py-1.5 text-[10px] font-semibold text-muted-foreground sm:inline-flex">
            Illustrative pose overlay
          </span>
        </div>

        <button
          aria-label={expanded ? "Close expanded preview" : "Expand preview"}
          className="absolute right-3 top-3 flex size-9 items-center justify-center rounded-xl bg-card/95 text-foreground shadow-sm transition-transform hover:scale-105 sm:right-4 sm:top-4"
          onClick={() => setExpanded((value) => !value)}
        >
          {expanded ? (
            <X aria-hidden="true" className="size-4" />
          ) : (
            <Expand aria-hidden="true" className="size-4" />
          )}
        </button>

        <div className="absolute inset-x-0 bottom-0 flex items-end justify-between gap-3 bg-linear-to-t from-deep-teal/80 via-deep-teal/25 to-transparent px-4 pb-4 pt-12 text-primary-foreground">
          <div>
            <p className="text-[11px] font-bold">Camera not connected</p>
            <p className="mt-0.5 text-[10px] text-primary-foreground/80">
              Static demonstration illustration only
            </p>
          </div>
          <span className="shrink-0 rounded-full bg-card/15 px-2.5 py-1 text-[10px] font-semibold backdrop-blur-sm">
            — FPS
          </span>
        </div>
      </div>
    </div>
  );
}

function MetricTile({
  icon: Icon,
  label,
  value,
  detail,
  tone,
}: {
  icon: typeof Activity;
  label: string;
  value: string;
  detail: string;
  tone: "peach" | "mint" | "butter";
}) {
  const toneClass = {
    peach: "bg-peach/80",
    mint: "bg-mint/80",
    butter: "bg-butter/80",
  }[tone];

  return (
    <div className={`rounded-[20px] p-4 ${toneClass}`}>
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-semibold text-muted-foreground">{label}</span>
        <Icon aria-hidden="true" className="size-4 text-deep-teal/75" />
      </div>
      <div className="mt-2 text-[26px] font-bold leading-none tracking-tight text-foreground">
        {value}
      </div>
      <p className="mt-2 text-[10px] leading-relaxed text-muted-foreground">{detail}</p>
    </div>
  );
}

function LiveMetrics() {
  const snapshot = demoWorkoutSnapshot;
  return (
    <div className="space-y-3">
      <MetricTile
        icon={Activity}
        label="Rep count"
        value={String(snapshot.repCount).padStart(2, "0")}
        detail="Completed repetitions"
        tone="peach"
      />
      <MetricTile
        icon={ArrowUpRight}
        label="Movement phase"
        value={snapshot.movementPhase}
        detail="Example phase only"
        tone="mint"
      />
      <MetricTile
        icon={BadgeCheck}
        label="Pose quality"
        value={snapshot.poseQuality.label}
        detail="Illustrative status"
        tone="butter"
      />
    </div>
  );
}

function FeedbackCards() {
  const feedback = demoWorkoutSnapshot.lastRepFeedback;
  return (
    <div className="space-y-3">
      <div className="rounded-[22px] border border-coral/15 bg-peach/55 p-4 sm:p-5">
        <div className="flex items-start justify-between gap-2">
          <div>
            <p className="text-xs font-bold text-foreground">Last Rep Analysis</p>
            <p className="mt-1 text-[10px] text-muted-foreground">
              Example feedback · not a real prediction
            </p>
          </div>
          <Sparkles aria-hidden="true" className="size-4 shrink-0 text-coral" />
        </div>
        <div className="mt-3 inline-flex rounded-full border border-coral/20 bg-card/75 px-2.5 py-1 text-[9px] font-bold text-deep-teal">
          Experimental Research Feedback
        </div>
        <div className="mt-4 flex items-end justify-between gap-3">
          <div>
            <p className="text-[10px] font-semibold text-muted-foreground">{feedback.issue}</p>
            <p className="mt-0.5 text-[25px] font-bold leading-tight text-foreground">
              {feedback.result}
            </p>
          </div>
          <div className="text-right">
            <p className="text-[10px] text-muted-foreground">Confidence</p>
            <p className="text-sm font-bold text-foreground">{feedback.confidence}%</p>
          </div>
        </div>
        <div
          role="progressbar"
          aria-label="Example feedback confidence"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={feedback.confidence}
          className="mt-2 h-2 overflow-hidden rounded-full bg-card"
        >
          <div
            className="h-full rounded-full bg-coral"
            style={{ width: `${feedback.confidence}%` }}
          />
        </div>
        <p className="mt-3 text-[11px] leading-relaxed text-muted-foreground">
          {feedback.explanation}
        </p>
      </div>

      <div className="rounded-[22px] border border-border/75 bg-muted/75 p-4">
        <div className="flex items-center gap-2">
          <CircleHelp aria-hidden="true" className="size-4 text-muted-foreground" />
          <p className="text-xs font-bold text-foreground">Unable to assess</p>
        </div>
        <p className="mt-2 text-[11px] leading-relaxed text-muted-foreground">
          {demoWorkoutSnapshot.unableToAssessReason}
        </p>
      </div>
    </div>
  );
}

function LiveSessionCard() {
  return (
    <Surface className="p-4 sm:p-5 lg:p-6">
      <div className="mb-5 flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h3 className="text-base font-bold tracking-tight text-foreground sm:text-lg">
              Live Squat Session
            </h3>
            <span className="rounded-full bg-peach px-2.5 py-1 text-[10px] font-bold text-deep-teal">
              Bodyweight Squats (MVP)
            </span>
          </div>
          <p className="mt-1.5 max-w-2xl text-xs leading-relaxed text-muted-foreground">
            Track your squat reps and explore experimental form feedback in a clearly labeled demo.
          </p>
        </div>
        <DemoBadge />
      </div>

      <div className="grid gap-4 xl:grid-cols-[minmax(0,1.22fr)_minmax(0,0.72fr)_minmax(0,0.96fr)]">
        <CameraPreview />
        <LiveMetrics />
        <FeedbackCards />
      </div>
    </Surface>
  );
}

function WeeklyActivity() {
  const maximum = Math.max(...weeklyActivity.map((item) => item.repetitions));
  const summary = weeklyActivity.map((item) => `${item.day} ${item.repetitions}`).join(", ");

  return (
    <Surface className="h-full">
      <SectionHeading
        title="Weekly Activity"
        subtitle="Squat repetitions across the week"
        aside={<DemoBadge />}
      />
      <div
        role="img"
        aria-label={`Illustrative demo squat repetitions by day: ${summary}`}
        className="mt-5 grid grid-cols-7 gap-2 sm:gap-3"
      >
        {weeklyActivity.map((item) => {
          const height = maximum > 0 ? Math.round((item.repetitions / maximum) * 100) : 0;
          const isMostActive = item.repetitions === maximum && maximum > 0;
          return (
            <div key={item.day} className="flex min-w-0 flex-col items-center gap-2">
              <span className="text-[10px] font-semibold tabular-nums text-muted-foreground">
                {item.repetitions > 0 ? item.repetitions : "—"}
              </span>
              <div className="flex h-32 w-full max-w-9 items-end overflow-hidden rounded-full bg-muted p-1">
                <div
                  className={`w-full rounded-full transition-all ${isMostActive ? "bg-primary" : "bg-coral/70"}`}
                  style={{ height: `${height}%` }}
                />
              </div>
              <span
                className={`text-[10px] font-semibold ${isMostActive ? "text-primary" : "text-muted-foreground"}`}
              >
                {item.day}
              </span>
            </div>
          );
        })}
      </div>
      <div className="mt-5 flex items-center gap-2 rounded-2xl bg-mint/65 px-3 py-2.5">
        <BarChart3 aria-hidden="true" className="size-4 text-primary" />
        <p className="text-[11px] font-semibold text-deep-teal">
          Thursday is your most active demo day
        </p>
      </div>
    </Surface>
  );
}

function QualityBadge({ quality }: { quality: SessionQuality }) {
  const tone =
    quality === "Strong"
      ? "bg-mint text-deep-teal"
      : quality === "Steady"
        ? "bg-butter text-deep-teal"
        : "bg-peach text-deep-teal";
  return <span className={`rounded-full px-2.5 py-1 text-[9px] font-bold ${tone}`}>{quality}</span>;
}

function RecentSessions() {
  return (
    <Surface className="h-full">
      <SectionHeading
        title="Recent Sessions"
        subtitle="A few example workouts"
        aside={
          <Link
            to="/history"
            className="inline-flex items-center gap-1 text-[11px] font-bold text-primary hover:underline"
          >
            All sessions <ArrowRight aria-hidden="true" className="size-3.5" />
          </Link>
        }
      />
      <div className="divide-y divide-border/70">
        {mockSessions.slice(0, 3).map((session) => (
          <Link
            to="/history"
            key={session.id}
            className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-3 py-3.5 first:pt-1 last:pb-1"
          >
            <div className="flex min-w-0 items-center gap-3">
              <div className="flex size-10 shrink-0 items-center justify-center rounded-2xl bg-peach/80 text-coral">
                <Dumbbell aria-hidden="true" className="size-[17px]" />
              </div>
              <div className="min-w-0">
                <p className="truncate text-xs font-bold text-foreground">Bodyweight squats</p>
                <p className="mt-1 truncate text-[10px] text-muted-foreground">
                  {session.dateLabel} · {session.startTime} · {session.durationMinutes} min
                </p>
              </div>
            </div>
            <div className="flex shrink-0 items-center gap-2.5">
              <div className="text-right">
                <p className="text-sm font-bold tabular-nums text-foreground">
                  {session.repetitions}
                </p>
                <QualityBadge quality={session.quality} />
              </div>
              <ChevronRight aria-hidden="true" className="size-4 text-muted-foreground" />
            </div>
          </Link>
        ))}
      </div>
      <p className="mt-3 text-[10px] text-muted-foreground">
        All session details shown here are illustrative.
      </p>
    </Surface>
  );
}

export function OverviewPage() {
  return (
    <>
      <PageIntro
        eyebrow="Your movement space"
        title="A little progress adds up."
        description="A calm, clear snapshot of your bodyweight squat practice — with every number labeled as a demonstration."
        action={<DemoBadge>Demo workspace</DemoBadge>}
      />
      <LiveSessionCard />
      <DisclaimerBanner />
      <div className="mb-4 mt-8 flex items-center gap-2">
        <h3 className="text-base font-bold tracking-tight text-foreground">
          Your week, at a glance
        </h3>
        <span className="rounded-full bg-butter px-2.5 py-1 text-[9px] font-bold text-deep-teal">
          Illustrative only
        </span>
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <WeeklyActivity />
        <RecentSessions />
      </div>
    </>
  );
}

export function LiveSessionPage() {
  const [sessionActive, setSessionActive] = useState(false);
  const snapshot = demoWorkoutSnapshot;

  return (
    <>
      <PageIntro
        eyebrow="Live Session · demo"
        title="Make space for your next rep."
        description="This screen previews the session experience. It does not connect to a camera or run a movement model."
        action={<DemoBadge>Static demo</DemoBadge>}
      />
      <Surface className="p-4 sm:p-6">
        <div className="mb-5 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-base font-bold text-foreground">Bodyweight Squat Session</h3>
              <span className="rounded-full bg-peach px-2.5 py-1 text-[10px] font-bold text-deep-teal">
                MVP exercise
              </span>
            </div>
            <p className="mt-1 text-xs text-muted-foreground">
              One exercise. A simple, focused practice view.
            </p>
          </div>
          <span
            aria-live="polite"
            className={`inline-flex w-fit items-center gap-2 rounded-full px-3 py-1.5 text-[10px] font-bold ${
              sessionActive ? "bg-mint text-deep-teal" : "bg-muted text-muted-foreground"
            }`}
          >
            <span
              className={`size-1.5 rounded-full ${sessionActive ? "bg-primary" : "bg-muted-foreground/60"}`}
            />
            {sessionActive ? "Demo session active" : "Demo session ready"}
          </span>
        </div>

        <div className="grid gap-5 xl:grid-cols-[minmax(0,1.45fr)_minmax(280px,0.75fr)]">
          <CameraPreview />
          <div className="flex flex-col gap-4">
            <div className="rounded-[24px] bg-deep-teal p-5 text-primary-foreground sm:p-6">
              <div className="flex items-center justify-between gap-2">
                <p className="text-xs font-semibold text-primary-foreground/75">REP COUNT</p>
                <Activity aria-hidden="true" className="size-4 text-primary-foreground/75" />
              </div>
              <div className="mt-3 flex items-end justify-between gap-3">
                <p className="text-6xl font-bold leading-none tracking-tight">
                  {String(snapshot.repCount).padStart(2, "0")}
                </p>
                <p className="pb-1 text-xs text-primary-foreground/75">example reps</p>
              </div>
              <p className="mt-3 text-[11px] text-primary-foreground/70">
                The count stays fixed in this demo.
              </p>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-[20px] bg-mint/80 p-4">
                <div className="flex items-center gap-1.5 text-[10px] font-semibold text-muted-foreground">
                  <ArrowUpRight aria-hidden="true" className="size-3.5" /> Movement phase
                </div>
                <p className="mt-2 text-lg font-bold text-foreground">{snapshot.movementPhase}</p>
              </div>
              <div className="rounded-[20px] bg-butter/80 p-4">
                <div className="flex items-center gap-1.5 text-[10px] font-semibold text-muted-foreground">
                  <ShieldCheck aria-hidden="true" className="size-3.5" /> Pose quality
                </div>
                <p className="mt-2 text-lg font-bold text-foreground">
                  {snapshot.poseQuality.label}
                </p>
              </div>
            </div>

            <div className="rounded-[20px] border border-coral/15 bg-peach/55 p-4">
              <div className="flex items-center justify-between gap-2">
                <p className="text-xs font-bold text-foreground">Last rep · example feedback</p>
                <span className="rounded-full bg-card px-2 py-1 text-[9px] font-bold text-deep-teal">
                  {snapshot.lastRepFeedback.confidence}%
                </span>
              </div>
              <p className="mt-2 text-sm font-bold text-foreground">
                {snapshot.lastRepFeedback.issue}: {snapshot.lastRepFeedback.result}
              </p>
              <p className="mt-1.5 text-[11px] leading-relaxed text-muted-foreground">
                {snapshot.lastRepFeedback.explanation}
              </p>
            </div>

            <div className="mt-auto flex flex-wrap gap-2">
              {!sessionActive ? (
                <button
                  className="inline-flex min-h-11 flex-1 items-center justify-center gap-2 rounded-2xl bg-primary px-4 text-sm font-bold text-primary-foreground transition-transform hover:-translate-y-0.5 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
                  onClick={() => setSessionActive(true)}
                >
                  <Play aria-hidden="true" className="size-4 fill-current" /> Start demo session
                </button>
              ) : (
                <button
                  className="inline-flex min-h-11 flex-1 items-center justify-center gap-2 rounded-2xl bg-coral px-4 text-sm font-bold text-primary-foreground transition-transform hover:-translate-y-0.5 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
                  onClick={() => setSessionActive(false)}
                >
                  <Pause aria-hidden="true" className="size-4 fill-current" /> Stop demo session
                </button>
              )}
              <span className="flex items-center gap-1.5 rounded-2xl border border-border px-3 text-[10px] font-semibold text-muted-foreground">
                <CameraOff aria-hidden="true" className="size-3.5" /> Camera off
              </span>
            </div>
          </div>
        </div>
      </Surface>
      <DisclaimerBanner />
      <div className="mt-5 rounded-[22px] border border-border/70 bg-card/80 p-4">
        <p className="flex items-center gap-2 text-xs font-bold text-foreground">
          <CircleAlert aria-hidden="true" className="size-4 text-coral" />
          Demo controls only
        </p>
        <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">
          Start and stop change this screen’s demonstration state only. No camera, tracking, or
          model is started.
        </p>
      </div>
    </>
  );
}

function SessionDetail({ session }: { session: WorkoutSession }) {
  return (
    <Surface className="h-fit lg:sticky lg:top-6">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-[10px] font-bold uppercase tracking-[0.14em] text-primary">
            Session detail
          </p>
          <h3 className="mt-1 text-lg font-bold text-foreground">{session.dateLabel}</h3>
          <p className="mt-1 text-xs text-muted-foreground">
            {session.startTime} · {session.durationMinutes} minutes
          </p>
        </div>
        <DemoBadge />
      </div>
      <div className="mt-5 rounded-[22px] bg-peach/70 p-4">
        <div className="flex items-center gap-2">
          <Dumbbell aria-hidden="true" className="size-4 text-coral" />
          <p className="text-xs font-bold text-foreground">{session.exercise}</p>
        </div>
        <div className="mt-4 grid grid-cols-2 gap-3">
          <div className="rounded-2xl bg-card/80 p-3">
            <p className="text-[10px] font-semibold text-muted-foreground">Repetitions</p>
            <p className="mt-1 text-2xl font-bold tabular-nums text-foreground">
              {session.repetitions}
            </p>
          </div>
          <div className="rounded-2xl bg-card/80 p-3">
            <p className="text-[10px] font-semibold text-muted-foreground">Session quality</p>
            <div className="mt-2">
              <QualityBadge quality={session.quality} />
            </div>
          </div>
        </div>
      </div>
      <div className="mt-4 rounded-[20px] border border-border/70 p-4">
        <p className="text-xs font-bold text-foreground">Summary</p>
        <p className="mt-2 text-xs leading-relaxed text-muted-foreground">{session.summary}</p>
        <p className="mt-3 text-[10px] font-semibold text-coral">
          Illustrative summary — not a model assessment.
        </p>
      </div>
      <div className="mt-4 flex items-start gap-2 rounded-2xl bg-mint/60 p-3">
        <Info aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-primary" />
        <p className="text-[10px] leading-relaxed text-deep-teal">
          Session history shown here is sample content for the Spotter MVP.
        </p>
      </div>
    </Surface>
  );
}

export function HistoryPage() {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const selectedSession = mockSessions.find((session) => session.id === selectedId);
  const [liveSessions, setLiveSessions] = useState<ReturnType<typeof loadSessions>>([]);
  useEffect(() => setLiveSessions(loadSessions()), []);
  const [selectedLiveId, setSelectedLiveId] = useState<string | null>(null);
  const selectedLive = liveSessions.find((session) => session.id === selectedLiveId);

  return (
    <>
      <PageIntro
        eyebrow="Your practice log"
        title="Every session, in one place."
        description="Your recorded squat sessions appear below. Sample sessions are shown separately."
      />
      <Surface className="mb-5">
        <SectionHeading
          title="Your recorded sessions"
          subtitle="Stored in this browser on this device."
        />
        {liveSessions.length === 0 ? (
          <p className="text-sm text-muted-foreground">No live sessions saved yet.</p>
        ) : (
          <div className="space-y-2">
            {liveSessions.map((session) => (
              <button
                key={session.id}
                onClick={() => setSelectedLiveId(session.id)}
                className="block w-full rounded-xl border border-border p-3 text-left text-sm"
                aria-pressed={selectedLiveId === session.id}
              >
                {new Date(session.startedAt).toLocaleString()} · {session.repetitions} completed
                reps · {session.partialAttempts} partial attempts
              </button>
            ))}
          </div>
        )}
        {selectedLive && (
          <div className="mt-4">
            <SessionSummary record={selectedLive} />
          </div>
        )}
      </Surface>
      <h3 className="mb-4 text-base font-bold">Sample history · demo data</h3>
      <div className="mb-5 grid gap-3 sm:grid-cols-3">
        <div className="rounded-[22px] bg-peach/75 p-4">
          <div className="flex items-center gap-2 text-[10px] font-semibold text-muted-foreground">
            <Activity aria-hidden="true" className="size-3.5" /> Sessions this week
          </div>
          <p className="mt-2 text-2xl font-bold text-foreground">04</p>
        </div>
        <div className="rounded-[22px] bg-mint/75 p-4">
          <div className="flex items-center gap-2 text-[10px] font-semibold text-muted-foreground">
            <Dumbbell aria-hidden="true" className="size-3.5" /> Total example reps
          </div>
          <p className="mt-2 text-2xl font-bold text-foreground">67</p>
        </div>
        <div className="rounded-[22px] bg-butter/75 p-4">
          <div className="flex items-center gap-2 text-[10px] font-semibold text-muted-foreground">
            <Timer aria-hidden="true" className="size-3.5" /> Example practice time
          </div>
          <p className="mt-2 text-2xl font-bold text-foreground">
            44 <span className="text-sm font-semibold">min</span>
          </p>
        </div>
      </div>

      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1.15fr)_minmax(300px,0.85fr)]">
        <Surface>
          <SectionHeading
            title="Session history"
            subtitle="Select a row to see its sample summary."
            aside={<DemoBadge />}
          />
          <div className="space-y-2">
            {mockSessions.map((session) => {
              const isSelected = selectedId === session.id;
              return (
                <button
                  key={session.id}
                  onClick={() => setSelectedId(session.id)}
                  aria-pressed={isSelected}
                  className={`grid w-full grid-cols-[minmax(0,1fr)_auto] items-center gap-3 rounded-[20px] border p-3 text-left transition-colors sm:p-4 ${
                    isSelected
                      ? "border-primary/40 bg-mint/50"
                      : "border-border/65 bg-background/70 hover:bg-muted/70"
                  }`}
                >
                  <div className="flex min-w-0 items-center gap-3">
                    <span className="flex size-10 shrink-0 items-center justify-center rounded-2xl bg-peach text-coral">
                      <Dumbbell aria-hidden="true" className="size-4" />
                    </span>
                    <span className="min-w-0">
                      <span className="block truncate text-xs font-bold text-foreground">
                        {session.exercise}
                      </span>
                      <span className="mt-1 block truncate text-[10px] text-muted-foreground">
                        {session.dateLabel} · {session.startTime} · {session.durationMinutes} min
                      </span>
                    </span>
                  </div>
                  <span className="flex shrink-0 items-center gap-2 sm:gap-3">
                    <span className="text-right">
                      <span className="block text-sm font-bold tabular-nums text-foreground">
                        {session.repetitions} reps
                      </span>
                      <span className="mt-1 block">
                        <QualityBadge quality={session.quality} />
                      </span>
                    </span>
                    <ChevronRight
                      aria-hidden="true"
                      className={`size-4 ${isSelected ? "text-primary" : "text-muted-foreground"}`}
                    />
                  </span>
                </button>
              );
            })}
          </div>
        </Surface>
        {selectedSession ? (
          <SessionDetail session={selectedSession} />
        ) : (
          <Surface className="flex min-h-56 flex-col items-center justify-center text-center">
            <span className="flex size-12 items-center justify-center rounded-2xl bg-mint text-primary">
              <Clock3 aria-hidden="true" className="size-5" />
            </span>
            <p className="mt-3 text-sm font-bold text-foreground">Choose a session</p>
            <p className="mt-1 max-w-xs text-xs leading-relaxed text-muted-foreground">
              Its example summary will appear here.
            </p>
          </Surface>
        )}
      </div>
      <DisclaimerBanner />
    </>
  );
}

export function SettingsPage() {
  const [displayName, setDisplayName] = useState("Demo athlete");
  const [email, setEmail] = useState("demo@spotter.app");
  const [cameraPreference, setCameraPreference] = useState("when-available");
  const [units, setUnits] = useState("metric");
  const [saved, setSaved] = useState(false);

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSaved(true);
  }

  return (
    <>
      <PageIntro
        eyebrow="Make Spotter yours"
        title="A few thoughtful preferences."
        description="These settings are a front-end preview. They do not change the live session's camera or save to an account."
        action={<DemoBadge>UI preview</DemoBadge>}
      />
      <form
        onSubmit={handleSubmit}
        className="grid gap-4 xl:grid-cols-[minmax(0,1.15fr)_minmax(300px,0.85fr)]"
      >
        <div className="space-y-4">
          <Surface>
            <SectionHeading
              title="Profile information"
              subtitle="Example profile details for the demo workspace."
            />
            <div className="grid gap-4 sm:grid-cols-2">
              <label className="block text-xs font-semibold text-foreground" htmlFor="display-name">
                Display name
                <input
                  id="display-name"
                  value={displayName}
                  onChange={(event) => {
                    setDisplayName(event.target.value);
                    setSaved(false);
                  }}
                  className="mt-2 min-h-11 w-full rounded-2xl border border-input bg-background px-3.5 text-sm font-normal text-foreground outline-hidden transition focus-visible:ring-2 focus-visible:ring-ring"
                />
              </label>
              <label
                className="block text-xs font-semibold text-foreground"
                htmlFor="profile-email"
              >
                Email address
                <input
                  id="profile-email"
                  type="email"
                  value={email}
                  onChange={(event) => {
                    setEmail(event.target.value);
                    setSaved(false);
                  }}
                  className="mt-2 min-h-11 w-full rounded-2xl border border-input bg-background px-3.5 text-sm font-normal text-foreground outline-hidden transition focus-visible:ring-2 focus-visible:ring-ring"
                />
              </label>
            </div>
          </Surface>

          <Surface>
            <SectionHeading
              title="Camera preferences"
              subtitle="These are example choices only; select the real camera in Live Session."
            />
            <label
              className="block max-w-lg text-xs font-semibold text-foreground"
              htmlFor="camera-preference"
            >
              Preferred camera source
              <select
                id="camera-preference"
                value={cameraPreference}
                onChange={(event) => {
                  setCameraPreference(event.target.value);
                  setSaved(false);
                }}
                className="mt-2 min-h-11 w-full rounded-2xl border border-input bg-background px-3.5 text-sm font-normal text-foreground outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
              >
                <option value="when-available">Ask when a camera is available</option>
                <option value="built-in">Prefer a built-in camera</option>
                <option value="external">Prefer an external camera</option>
              </select>
            </label>
            <div className="mt-3 flex items-start gap-2 rounded-2xl bg-peach/60 p-3">
              <CameraOff aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-coral" />
              <p className="text-[11px] leading-relaxed text-muted-foreground">
                No camera permissions are requested by this preview.
              </p>
            </div>
          </Surface>

          <Surface>
            <SectionHeading
              title="Display preferences"
              subtitle="Choose how future measurements should appear."
            />
            <label
              className="block max-w-xs text-xs font-semibold text-foreground"
              htmlFor="unit-preference"
            >
              Measurement units
              <select
                id="unit-preference"
                value={units}
                onChange={(event) => {
                  setUnits(event.target.value);
                  setSaved(false);
                }}
                className="mt-2 min-h-11 w-full rounded-2xl border border-input bg-background px-3.5 text-sm font-normal text-foreground outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
              >
                <option value="metric">Metric</option>
                <option value="imperial">Imperial</option>
              </select>
            </label>
          </Surface>
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="submit"
              className="inline-flex min-h-11 items-center gap-2 rounded-2xl bg-primary px-5 text-sm font-bold text-primary-foreground transition-transform hover:-translate-y-0.5 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
            >
              {saved ? <Check aria-hidden="true" className="size-4" /> : null}
              {saved ? "Saved for this demo" : "Save preferences"}
            </button>
            <span aria-live="polite" className="text-xs text-muted-foreground">
              {saved
                ? "Changes are only held while this page is open."
                : "Nothing is sent to a server."}
            </span>
          </div>
        </div>

        <aside className="space-y-4">
          <Surface className="bg-mint/45">
            <div className="flex size-11 items-center justify-center rounded-2xl bg-card text-primary">
              <Dumbbell aria-hidden="true" className="size-5" />
            </div>
            <p className="mt-4 text-base font-bold text-foreground">About Spotter</p>
            <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
              Spotter is an AI workout assistant concept for bodyweight squat practice. The current
              MVP scope is intentionally limited to one exercise.
            </p>
            <div className="mt-4 inline-flex rounded-full bg-card px-3 py-1.5 text-[10px] font-bold text-deep-teal">
              Supported: {SUPPORTED_EXERCISES[0]}
            </div>
          </Surface>
          <Surface className="border-coral/15 bg-peach/45">
            <div className="flex items-center gap-2">
              <CircleHelp aria-hidden="true" className="size-4 text-coral" />
              <p className="text-sm font-bold text-foreground">Research feedback disclaimer</p>
            </div>
            <p className="mt-3 text-xs leading-relaxed text-muted-foreground">{experimentalNote}</p>
          </Surface>
        </aside>
      </form>
    </>
  );
}

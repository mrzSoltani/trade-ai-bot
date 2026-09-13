export const EXIT_PATH_LABEL_CONTRACT_VERSION =
  'interval_extreme_first_passage_giveback_vs_recovery_5bar_v4';

export type ExitPathPoint = {
  observationKey: string;
  observedAt: Date | string;
  currentR: number;
  intervalHighR?: number;
  intervalLowR?: number;
};

export type ExitPathLabelOptions = {
  horizonBars?: number;
  adverseMoveR?: number;
  recoveryMoveR?: number;
  advantageMarginR?: number;
  maximumGapMs?: number;
};

export type ExitPathLabel = {
  observationKey: string;
  label: 'exit_now' | 'hold' | 'indifferent';
  maturity: 'matured' | 'excluded';
  exitAdvantageR: number;
  continuationR: number;
  downsideBarrierR: number;
  upsideBarrierR: number;
  labelHorizonBars: number;
  firstPassageEvent:
    | 'adverse_giveback'
    | 'favorable_recovery'
    | 'horizon_value'
    | 'terminal_value'
    | 'data_gap';
  labelContractVersion: typeof EXIT_PATH_LABEL_CONTRACT_VERSION;
  exclusionReason?: string;
};

const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const bounded = (value: number): number =>
  Math.max(-1_000_000, Math.min(1_000_000, finite(value)));
const time = (value: Date | string): number => {
  const parsed = value instanceof Date ? value : new Date(value);
  return Number.isFinite(parsed.getTime()) ? parsed.getTime() : Number.NaN;
};

/**
 * Builds causal stop/continue labels from the path that became known only
 * after the position closed.
 *
 * The previous label compared every observation only with the broker's final
 * exit. That teaches the behaviour of the old exit policy and misses an
 * earlier collapse followed by a late recovery. This contract instead asks a
 * short-horizon first-passage question: does adverse giveback occur before a
 * meaningful recovery? If neither barrier is reached, the executable value
 * at the horizon (or terminal close) breaks the tie. Every state still keeps
 * the close time as its availability time and every position remains in one
 * temporal fold.
 */
export function labelExitPath(
  rawPoints: ExitPathPoint[],
  finalR: number,
  options: ExitPathLabelOptions = {}
): ExitPathLabel[] {
  const horizonBars = Math.max(
    1,
    Math.min(30, Math.trunc(finite(options.horizonBars, 5)))
  );
  const adverseMoveR = Math.max(.05, Math.abs(finite(options.adverseMoveR, .25)));
  const recoveryMoveR = Math.max(.05, Math.abs(finite(options.recoveryMoveR, .15)));
  const advantageMarginR = Math.max(
    .01,
    Math.abs(finite(options.advantageMarginR, .10))
  );
  const maximumGapMs = Math.max(
    60_000,
    Math.trunc(finite(options.maximumGapMs, 90_000))
  );
  const points = rawPoints
    .filter((point) => point.observationKey && Number.isFinite(time(point.observedAt)))
    .map((point) => ({
      ...point,
      currentR: bounded(point.currentR),
      intervalHighR: Math.max(
        bounded(point.currentR),
        bounded(finite(point.intervalHighR, point.currentR))
      ),
      intervalLowR: Math.min(
        bounded(point.currentR),
        bounded(finite(point.intervalLowR, point.currentR))
      ),
      observedMs: time(point.observedAt)
    }))
    .sort((left, right) => left.observedMs - right.observedMs);
  const terminalR = bounded(finalR);

  return points.map((point, index) => {
    const downsideBarrierR = bounded(point.currentR - adverseMoveR);
    const upsideBarrierR = bounded(point.currentR + recoveryMoveR);
    const future = points.slice(index + 1, index + 1 + horizonBars);
    let continuationR: number | null = null;
    let firstPassageEvent: ExitPathLabel['firstPassageEvent'] | null = null;
    let gapBeforeEvent = false;
    let previous = point;
    for (const candidate of future) {
      if (candidate.observedMs - previous.observedMs > maximumGapMs) {
        gapBeforeEvent = true;
        break;
      }
      // If both barriers are crossed inside the same observation interval,
      // ordering is unknowable without complete ticks. Use the adverse path
      // rather than granting an optimistic recovery to the learner.
      if (candidate.intervalLowR <= downsideBarrierR) {
        continuationR = Math.min(candidate.currentR, downsideBarrierR);
        firstPassageEvent = 'adverse_giveback';
        break;
      }
      if (candidate.intervalHighR >= upsideBarrierR) {
        continuationR = Math.max(candidate.currentR, upsideBarrierR);
        firstPassageEvent = 'favorable_recovery';
        break;
      }
      previous = candidate;
    }
    if (gapBeforeEvent && continuationR === null) {
      return {
        observationKey: point.observationKey,
        label: 'indifferent',
        maturity: 'excluded',
        exitAdvantageR: 0,
        continuationR: point.currentR,
        downsideBarrierR,
        upsideBarrierR,
        labelHorizonBars: horizonBars,
        firstPassageEvent: 'data_gap',
        labelContractVersion: EXIT_PATH_LABEL_CONTRACT_VERSION,
        exclusionReason: 'EXIT_PATH_MINUTE_GAP'
      };
    }
    if (continuationR === null) {
      const reachesTerminal = index + horizonBars >= points.length - 1;
      continuationR = reachesTerminal
        ? terminalR
        : future.at(-1)?.currentR ?? terminalR;
      firstPassageEvent = reachesTerminal ? 'terminal_value' : 'horizon_value';
    }
    const exitAdvantageR = bounded(point.currentR - continuationR);
    const resolvedEvent = firstPassageEvent ?? 'terminal_value';
    const label = resolvedEvent === 'adverse_giveback'
      ? 'exit_now'
      : resolvedEvent === 'favorable_recovery'
        ? 'hold'
        : exitAdvantageR > advantageMarginR
          ? 'exit_now'
          : exitAdvantageR < -advantageMarginR
            ? 'hold'
            : 'indifferent';
    return {
      observationKey: point.observationKey,
      label,
      maturity: 'matured',
      exitAdvantageR,
      continuationR,
      downsideBarrierR,
      upsideBarrierR,
      labelHorizonBars: horizonBars,
      firstPassageEvent: resolvedEvent,
      labelContractVersion: EXIT_PATH_LABEL_CONTRACT_VERSION
    };
  });
}

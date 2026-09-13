export type NumericEventPhase =
  | 'missing'
  | 'pre_release_5m'
  | 'pre_release_15m'
  | 'pre_release_60m'
  | 'post_release_5m'
  | 'post_release_15m'
  | 'post_release_60m'
  | 'quiet';

export type NumericEventContext = {
  schemaVersion: 'numeric-economic-event-v1';
  quality: string;
  eventTypeId: string | null;
  phase: NumericEventPhase;
  blackout: boolean;
  actualKnown: boolean;
  minutesSinceReleaseNormalized: number;
  surpriseDirectional: number;
  surpriseMagnitude: number;
  revisionDirectional: number;
  actualRevisionDirectional: number;
  importance: number;
  sourceConflict: boolean;
  dataQuality: number;
  historical: {
    meanMove5m: number;
    hitRate5m: number;
    absoluteMove5m: number;
    sampleConfidence: number;
    meanMove15m: number;
    hitRate15m: number;
  };
  /**
   * Directional support in symbol-return coordinates. Positive supports a
   * long and negative supports a short. It is zero outside the causal
   * post-release window and is evidence, never an execution permission.
   */
  directionalSupport: number;
};

type NumericEventInput = {
  featureNames: string[];
  features: number[];
  calendarQuality?: unknown;
  calendarEventTypeId?: unknown;
  isNewsBlackout?: unknown;
};

const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const clip = (value: number, minimum = -1, maximum = 1): number =>
  Math.max(minimum, Math.min(maximum, Number.isFinite(value) ? value : 0));

function phaseOf(
  byName: Map<string, number>,
  quality: string
): NumericEventPhase {
  if (quality === 'missing') return 'missing';
  if (finite(byName.get('cal_post_high_5m')) >= .5) return 'post_release_5m';
  if (finite(byName.get('cal_post_high_15m')) >= .5) return 'post_release_15m';
  if (finite(byName.get('cal_post_high_60m')) >= .5) return 'post_release_60m';
  if (finite(byName.get('cal_upcoming_high_5m')) >= .5) return 'pre_release_5m';
  if (finite(byName.get('cal_upcoming_high_15m')) >= .5) return 'pre_release_15m';
  if (finite(byName.get('cal_upcoming_high_60m')) >= .5) return 'pre_release_60m';
  return 'quiet';
}

/**
 * Converts the point-in-time calendar vector into an auditable decision
 * object. No text translation is required: Actual-vs-Forecast surprise,
 * revision, event family priors and historical reactions are already numeric.
 */
export function buildNumericEventContext(
  input: NumericEventInput
): NumericEventContext {
  const byName = new Map<string, number>();
  input.featureNames.forEach((name, index) => {
    const value = input.features[index];
    if (typeof value === 'number' && Number.isFinite(value)) {
      byName.set(name, value);
    }
  });
  const quality = String(input.calendarQuality ?? 'missing');
  const phase = phaseOf(byName, quality);
  const actualKnown = finite(byName.get('cal_last_actual_known')) >= .5;
  const surpriseDirectional = clip(
    finite(byName.get('cal_last_surprise_z_oriented'))
  );
  const surpriseMagnitude = clip(
    finite(byName.get('cal_last_surprise_z_abs')),
    0,
    1
  );
  const revisionDirectional = clip(finite(byName.get('cal_last_revision_z')));
  const actualRevisionDirectional = clip(
    finite(byName.get('cal_last_actual_revision_delta'))
  );
  const importance = clip(
    finite(byName.get('cal_last_event_importance')),
    0,
    1
  );
  const dataQuality = clip(
    finite(byName.get('cal_last_data_quality')),
    0,
    1
  );
  const meanMove5m = clip(finite(byName.get('cal_hist_mean_move_5m')));
  const hitRate5m = clip(finite(byName.get('cal_hist_hit_rate_5m')), 0, 1);
  const absoluteMove5m = clip(
    finite(byName.get('cal_hist_abs_move_5m')),
    0,
    1
  );
  const sampleConfidence = clip(
    finite(byName.get('cal_hist_sample_confidence')),
    0,
    1
  );
  const meanMove15m = clip(finite(byName.get('cal_hist_mean_move_15m')));
  const hitRate15m = clip(finite(byName.get('cal_hist_hit_rate_15m')), 0, 1);
  const isPostRelease = phase.startsWith('post_release');
  const historyDirection = sampleConfidence * (
    (.55 * meanMove5m)
    + (.25 * meanMove15m)
    + (.10 * ((2 * hitRate5m) - 1))
    + (.10 * ((2 * hitRate15m) - 1))
  );
  const releaseDirection = actualKnown
    ? (.60 * surpriseDirectional)
      + (.10 * revisionDirectional)
      + (.05 * actualRevisionDirectional)
      + (.25 * historyDirection)
    : 0;
  const directionalSupport = isPostRelease
    ? clip(releaseDirection * Math.max(.25, importance) * dataQuality)
    : 0;
  const eventTypeId = String(input.calendarEventTypeId ?? '').trim();
  return {
    schemaVersion: 'numeric-economic-event-v1',
    quality,
    eventTypeId: eventTypeId ? eventTypeId.slice(0, 160) : null,
    phase,
    blackout: input.isNewsBlackout === true,
    actualKnown,
    minutesSinceReleaseNormalized: clip(
      finite(byName.get('cal_last_minutes_since_release')),
      0,
      1
    ),
    surpriseDirectional,
    surpriseMagnitude,
    revisionDirectional,
    actualRevisionDirectional,
    importance,
    sourceConflict: finite(byName.get('cal_last_source_conflict')) >= .5,
    dataQuality,
    historical: {
      meanMove5m,
      hitRate5m,
      absoluteMove5m,
      sampleConfidence,
      meanMove15m,
      hitRate15m
    },
    directionalSupport
  };
}

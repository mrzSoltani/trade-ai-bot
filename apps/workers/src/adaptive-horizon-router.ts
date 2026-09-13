export type HorizonMinutes = 5 | 15 | 30;
export type FeedbackWindowKey = 'day' | 'week' | 'month';
export type MarketRegime =
  | 'trend'
  | 'range'
  | 'high_volatility'
  | 'low_volatility'
  | 'unknown';

export type HorizonFeedbackEvidence = {
  labeledPredictions?: number;
  activePredictions?: number;
  activeHitRate?: number;
  netDirectionalReturn?: number;
  averageDirectionalReturn?: number;
  lastLabeledAt?: string | Date | null;
  /**
   * Latest causal time at which this evidence existed. This must be derived
   * from the forecast/decision/outcome path, never from a labeling worker's
   * processing clock.
   */
  lastEvidenceAt?: string | Date | null;
  windows?: Partial<Record<FeedbackWindowKey, {
    labeledPredictions?: number;
    activePredictions?: number;
    activeHitRate?: number;
    netDirectionalReturn?: number;
    averageDirectionalReturn?: number;
    /** Non-overlapping symbol/horizon forecast cohorts. */
    independentDecisions?: number;
    /** Distinct UTC forecast dates represented by those cohorts. */
    independentDays?: number;
  }>>;
};

export type HorizonRouterInput = {
  featureNames: string[];
  features: number[];
  feedback?: Partial<Record<HorizonMinutes, HorizonFeedbackEvidence>>;
  nowMs?: number;
  minimumActiveSamples?: number;
  fixedShare?: number;
  minimumWeight?: number;
  minimumIndependentDecisions?: Partial<Record<FeedbackWindowKey, number>>;
  minimumIndependentDays?: Partial<Record<FeedbackWindowKey, number>>;
};

export type HorizonRouterResult = {
  schemaVersion: 'adaptive-horizon-router-v1';
  regime: MarketRegime;
  weights: Record<HorizonMinutes, number>;
  baseWeights: Record<HorizonMinutes, number>;
  evidence: Record<HorizonMinutes, {
    activeSamples: number;
    reliability: number;
    utility: number;
    multiplier: number;
    fresh: boolean;
    current: boolean;
    independentDecisions: number;
    independentDays: number;
    evidenceWindow: 'day_week_month_blend' | 'lifetime' | 'none';
  }>;
  adaptive: boolean;
  reason: 'ADAPTIVE_FEEDBACK_APPLIED' | 'BASE_REGIME_WEIGHTS_ONLY';
};

const horizons: HorizonMinutes[] = [5, 15, 30];
const feedbackWindows: FeedbackWindowKey[] = ['day', 'week', 'month'];
const defaultMinimumIndependentDecisions: Record<FeedbackWindowKey, number> = {
  day: 10,
  week: 20,
  month: 30
};
const defaultMinimumIndependentDays: Record<FeedbackWindowKey, number> = {
  day: 2,
  week: 3,
  month: 5
};
const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const clip = (value: number, minimum: number, maximum: number): number =>
  Math.max(minimum, Math.min(maximum, Number.isFinite(value) ? value : minimum));

const normalize = (
  weights: Record<HorizonMinutes, number>
): Record<HorizonMinutes, number> => {
  const total = horizons.reduce(
    (sum, horizon) => sum + Math.max(0, finite(weights[horizon])),
    0
  );
  if (total <= Number.EPSILON) return { 5: .15, 15: .25, 30: .60 };
  return {
    5: Math.max(0, weights[5]) / total,
    15: Math.max(0, weights[15]) / total,
    30: Math.max(0, weights[30]) / total
  };
};

/**
 * Reserves `floor` for every horizon first and shares only the remainder by
 * relative weight. Flooring and then normalising does not hold the floor: the
 * floored entries inflate the total, so dividing by it can push the weakest
 * horizon straight back under the minimum it was just raised to.
 */
const applyFloor = (
  weights: Record<HorizonMinutes, number>,
  floor: number
): Record<HorizonMinutes, number> => {
  const boundedFloor = Math.max(0, Math.min(floor, 1 / horizons.length));
  const remainder = 1 - (boundedFloor * horizons.length);
  const share = normalize(weights);
  return {
    5: boundedFloor + (remainder * share[5]),
    15: boundedFloor + (remainder * share[15]),
    30: boundedFloor + (remainder * share[30])
  };
};

function mean(values: number[]): number {
  return values.length
    ? values.reduce((sum, value) => sum + value, 0) / values.length
    : 0;
}

/**
 * Derive a bounded routing regime from already-causal, closed-candle
 * features. This does not predict direction; it only selects the prior mix
 * for trigger (5m), setup (15m), and context (30m).
 */
export function detectRoutingRegime(
  featureNames: string[],
  features: number[]
): MarketRegime {
  const byName = new Map<string, number>();
  featureNames.forEach((name, index) => {
    const value = features[index];
    if (typeof value === 'number' && Number.isFinite(value)) {
      byName.set(name, value);
    }
  });
  if (!byName.size) return 'unknown';
  const contextPrefixes = ['m15_', 'h1_', 'h4_', 'd1_'];
  const context = [...byName.entries()].filter(([name]) =>
    contextPrefixes.some((prefix) => name.startsWith(prefix))
  );
  const trend = mean(
    context
      .filter(([name]) =>
        name.endsWith('_trend_direction')
        || name.endsWith('_ema_spread_atr')
      )
      .map(([, value]) => Math.abs(value))
  );
  const acceleration = mean(
    [...byName.entries()]
      .filter(([name]) =>
        (name.startsWith('m1_') || name.startsWith('m5_'))
        && (
          name.endsWith('_range_acceleration_1_5')
          || name.endsWith('_volume_acceleration_3_20')
        )
      )
      .map(([, value]) => Math.abs(value))
  );
  const compression = mean(
    [...byName.entries()]
      .filter(([name]) =>
        (name.startsWith('m1_') || name.startsWith('m5_'))
        && (
          name.endsWith('_volatility_compression_5_20')
          || name.endsWith('_range_compression_5_20')
        )
      )
      .map(([, value]) => value)
  );
  if (acceleration >= 1.35 || compression >= 1.35) return 'high_volatility';
  if (trend >= .42) return 'trend';
  if (
    (compression > 0 && compression <= .72)
    || (acceleration > 0 && acceleration <= .65)
  ) {
    return 'low_volatility';
  }
  return 'range';
}

/**
 * The 5m head is the weakest of the three: on FX majors its cost-aware 2R label
 * fires on 0.27% of bars, so it cannot separate opportunity from noise and it
 * calls "active" on ~35% of bars anyway.  The 30m head sees a 7-40% base rate
 * and predicts active at 28-56%, which is the only horizon whose activation
 * rate is within the same order of magnitude as reality.  The prior therefore
 * leads with 30m; feedback can still move it through the Fixed-Share update.
 */
export function regimeBaseWeights(
  regime: MarketRegime
): Record<HorizonMinutes, number> {
  if (regime === 'trend') return { 5: .15, 15: .25, 30: .60 };
  if (regime === 'range') return { 5: .15, 15: .25, 30: .60 };
  if (regime === 'high_volatility') return { 5: .20, 15: .25, 30: .55 };
  if (regime === 'low_volatility') return { 5: .10, 15: .25, 30: .65 };
  return { 5: .15, 15: .25, 30: .60 };
}

/**
 * Bounded Fixed-Share update. Only matured shadow feedback can adjust the
 * regime prior. Small or stale samples keep the base mix, and the floor/share
 * prevent a temporarily lucky expert from monopolising the decision.
 */
export function buildAdaptiveHorizonRouter(
  input: HorizonRouterInput
): HorizonRouterResult {
  const regime = detectRoutingRegime(input.featureNames, input.features);
  const baseWeights = regimeBaseWeights(regime);
  const minimumActiveSamples = Math.max(
    5,
    Math.trunc(finite(input.minimumActiveSamples, 15))
  );
  const fixedShare = clip(finite(input.fixedShare, .20), 0, .50);
  const minimumWeight = clip(finite(input.minimumWeight, .08), 0, .25);
  const minimumIndependentDecisions = Object.fromEntries(
    feedbackWindows.map((key) => [
      key,
      Math.max(
        1,
        Math.trunc(finite(
          input.minimumIndependentDecisions?.[key],
          defaultMinimumIndependentDecisions[key]
        ))
      )
    ])
  ) as Record<FeedbackWindowKey, number>;
  const minimumIndependentDays = Object.fromEntries(
    feedbackWindows.map((key) => [
      key,
      Math.max(
        1,
        Math.trunc(finite(
          input.minimumIndependentDays?.[key],
          defaultMinimumIndependentDays[key]
        ))
      )
    ])
  ) as Record<FeedbackWindowKey, number>;
  const nowMs = finite(input.nowMs, Date.now());
  let adaptive = false;
  const raw = { ...baseWeights };
  const evidence = {} as HorizonRouterResult['evidence'];

  for (const horizon of horizons) {
    const feedback = input.feedback?.[horizon] ?? {};
    const lifetimeActiveSamples = Math.max(
      0,
      Math.trunc(finite(feedback.activePredictions))
    );
    // Deliberately do not fall back to lastLabeledAt: that is a processing
    // timestamp and a delayed backlog could otherwise look like new evidence.
    const lastMs = feedback.lastEvidenceAt instanceof Date
      ? feedback.lastEvidenceAt.getTime()
      : Date.parse(String(feedback.lastEvidenceAt ?? ''));
    const fresh = Number.isFinite(lastMs)
      && lastMs <= nowMs + 5_000
      && nowMs - lastMs <= 7 * 24 * 60 * 60 * 1_000;
    const utilityOf = (value: HorizonFeedbackEvidence): number => {
      const activeHitRate = clip(finite(value.activeHitRate, .5), 0, 1);
      const averageReturn = finite(value.averageDirectionalReturn);
      const returnUtility = Math.tanh(averageReturn / .0005);
      const hitUtility = clip((activeHitRate - .5) * 2, -1, 1);
      return clip((.65 * returnUtility) + (.35 * hitUtility), -1, 1);
    };
    const recentWeights = { day: .55, week: .30, month: .15 } as const;
    const recent = (Object.keys(recentWeights) as Array<keyof typeof recentWeights>)
      .map((key) => {
        const value = feedback.windows?.[key];
        const activeSamples = Math.max(
          0,
          Math.trunc(finite(value?.activePredictions))
        );
        const independentDecisions = Math.max(
          0,
          Math.trunc(finite(value?.independentDecisions))
        );
        const independentDays = Math.max(
          0,
          Math.trunc(finite(value?.independentDays))
        );
        return {
          key,
          value,
          activeSamples,
          independentDecisions,
          independentDays,
          weight: recentWeights[key]
        };
      })
      .filter((item) =>
        item.value
        && item.activeSamples >= minimumActiveSamples
        && item.independentDecisions >= minimumIndependentDecisions[item.key]
        && item.independentDays >= minimumIndependentDays[item.key]
      );
    const recentWeightTotal = recent.reduce(
      (sum, item) => sum + item.weight,
      0
    );
    const recentUtility = recentWeightTotal > 0
      ? recent.reduce(
          (sum, item) =>
            sum + (utilityOf(item.value ?? {}) * item.weight),
          0
        ) / recentWeightTotal
      : 0;
    const recentReliability = recentWeightTotal > 0
      ? recent.reduce(
          (sum, item) =>
            sum + (
              clip(
                Math.min(item.activeSamples, item.independentDecisions)
                / (Math.min(item.activeSamples, item.independentDecisions) + 50),
                0,
                1
              )
              * item.weight
            ),
          0
        ) / recentWeightTotal
      : 0;
    const allRecent = feedbackWindows.map((key) => ({
      activeSamples: Math.max(
        0,
        Math.trunc(finite(feedback.windows?.[key]?.activePredictions))
      ),
      independentDecisions: Math.max(
        0,
        Math.trunc(finite(feedback.windows?.[key]?.independentDecisions))
      ),
      independentDays: Math.max(
        0,
        Math.trunc(finite(feedback.windows?.[key]?.independentDays))
      )
    }));
    const activeSamples = allRecent.length
      ? Math.max(...allRecent.map((item) => item.activeSamples))
      : lifetimeActiveSamples;
    const independentDecisions = allRecent.length
      ? Math.max(...allRecent.map((item) => item.independentDecisions))
      : 0;
    const independentDays = allRecent.length
      ? Math.max(...allRecent.map((item) => item.independentDays))
      : 0;
    const current = fresh && recent.length > 0;
    const reliability = fresh
      ? recent.length
        ? recentReliability
        : 0
      : 0;
    const utility = recent.length
      ? recentUtility
      : 0;
    const evidenceWindow = !fresh || reliability <= 0
      ? 'none'
      : recent.length
        ? 'day_week_month_blend'
        : 'lifetime';
    const multiplier = reliability > 0
      ? Math.exp(1.25 * utility * reliability)
      : 1;
    if (reliability > 0 && Math.abs(multiplier - 1) > 1e-6) adaptive = true;
    raw[horizon] = baseWeights[horizon] * multiplier;
    evidence[horizon] = {
      activeSamples,
      reliability,
      utility,
      multiplier,
      fresh,
      current,
      independentDecisions,
      independentDays,
      evidenceWindow
    };
  }

  const performanceWeights = normalize(raw);
  const shared = normalize({
    5: ((1 - fixedShare) * performanceWeights[5]) + (fixedShare * baseWeights[5]),
    15: ((1 - fixedShare) * performanceWeights[15]) + (fixedShare * baseWeights[15]),
    30: ((1 - fixedShare) * performanceWeights[30]) + (fixedShare * baseWeights[30])
  });
  // Preserve the exact regime prior when there is no eligible evidence. Apart
  // from avoiding meaningless floating-point churn in audit records, this
  // makes the fail-closed fallback explicit and byte-stable.
  const floored = adaptive
    ? applyFloor(shared, minimumWeight)
    : { ...baseWeights };
  return {
    schemaVersion: 'adaptive-horizon-router-v1',
    regime,
    weights: floored,
    baseWeights,
    evidence,
    adaptive,
    reason: adaptive
      ? 'ADAPTIVE_FEEDBACK_APPLIED'
      : 'BASE_REGIME_WEIGHTS_ONLY'
  };
}

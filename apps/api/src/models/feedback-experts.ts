type FeedbackWindow = {
  labeledPredictions?: unknown;
  activePredictions?: unknown;
  activeHitRate?: unknown;
  netDirectionalReturn?: unknown;
  independentDecisions?: unknown;
  independentDays?: unknown;
  independentDecisionKeys?: unknown;
  independentDayKeys?: unknown;
};

export type VersionFeedbackSummary = {
  modelVersion?: unknown;
  modelType?: unknown;
  algorithm?: unknown;
  stateVersion?: unknown;
  labelContractVersion?: unknown;
  trainingSymbol?: unknown;
  labeledPredictions?: unknown;
  activePredictions?: unknown;
  activeHitRate?: unknown;
  averageConfidence?: unknown;
  netDirectionalReturn?: unknown;
  lastLabeledAt?: unknown;
  lastForecastAt?: unknown;
  lastOutcomeAt?: unknown;
  lastEvidenceAt?: unknown;
  windows?: {
    day?: FeedbackWindow;
    week?: FeedbackWindow;
    month?: FeedbackWindow;
  };
};

const finite = (value: unknown): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : 0;

const normalized = (value: unknown): string =>
  typeof value === 'string' ? value.trim().toLowerCase() : '';

const parsedDate = (value: unknown): Date | null => {
  const parsed = new Date(String(value ?? ''));
  return Number.isFinite(parsed.getTime()) ? parsed : null;
};

const stringValues = (value: unknown): string[] =>
  (Array.isArray(value) ? value : [])
    .map((item) => String(item ?? '').trim())
    .filter(Boolean);

export const stableFeedbackExpertKey = (input: {
  modelType?: unknown;
  algorithm?: unknown;
  stateVersion?: unknown;
  labelContractVersion?: unknown;
  trainingSymbol?: unknown;
}): string | null => {
  const modelType = normalized(input.modelType);
  const algorithm = normalized(input.algorithm);
  const stateVersion = normalized(input.stateVersion);
  const labelContractVersion = normalized(input.labelContractVersion);
  const trainingSymbol = normalized(input.trainingSymbol);
  if (
    !modelType.startsWith('unified_market_')
    || !algorithm
    || !stateVersion
    || !labelContractVersion
    || !trainingSymbol
  ) {
    return null;
  }
  return [
    algorithm,
    trainingSymbol,
    stateVersion,
    labelContractVersion,
    modelType
  ].join(':');
};

/**
 * Combines prequential evidence across retrains of the same logical expert.
 * A new artifact version therefore inherits decayed time-window evidence from
 * compatible predecessors instead of resetting the horizon router to zero
 * every 30 minutes. Different symbols/algorithms/state/label contracts never
 * mix.
 */
export function aggregateStableFeedbackExperts(
  rows: VersionFeedbackSummary[]
): Array<Record<string, unknown>> {
  type AggregateWindow = {
    labeledPredictions: number;
    activePredictions: number;
    activeCorrectPredictions: number;
    netDirectionalReturn: number;
    independentDecisionKeys: Set<string>;
    independentDayKeys: Set<string>;
    fallbackIndependentDecisions: number;
    fallbackIndependentDays: number;
  };
  type Aggregate = {
    expertKey: string;
    modelType: string;
    algorithm: string;
    stateVersion: string;
    labelContractVersion: string;
    trainingSymbol: string;
    labeledPredictions: number;
    activePredictions: number;
    activeCorrectPredictions: number;
    confidenceSum: number;
    netDirectionalReturn: number;
    lastLabeledAt: Date | null;
    lastForecastAt: Date | null;
    lastOutcomeAt: Date | null;
    lastEvidenceAt: Date | null;
    sourceModelVersions: Set<string>;
    windows: Record<'day' | 'week' | 'month', AggregateWindow>;
  };
  const aggregates = new Map<string, Aggregate>();

  for (const row of rows) {
    const expertKey = stableFeedbackExpertKey(row);
    if (!expertKey) continue;
    const labeledPredictions = Math.max(0, finite(row.labeledPredictions));
    const activePredictions = Math.max(0, finite(row.activePredictions));
    const activeCorrectPredictions =
      activePredictions * Math.max(0, Math.min(1, finite(row.activeHitRate)));
    const parsedLastLabeled = parsedDate(row.lastLabeledAt);
    const parsedLastForecast = parsedDate(row.lastForecastAt);
    const parsedLastOutcome = parsedDate(row.lastOutcomeAt);
    const parsedLastEvidence = parsedDate(row.lastEvidenceAt);
    const previous = aggregates.get(expertKey) ?? {
      expertKey,
      modelType: normalized(row.modelType),
      algorithm: normalized(row.algorithm),
      stateVersion: String(row.stateVersion ?? '').trim(),
      labelContractVersion: String(row.labelContractVersion ?? '').trim(),
      trainingSymbol: String(row.trainingSymbol ?? '').trim().toUpperCase(),
      labeledPredictions: 0,
      activePredictions: 0,
      activeCorrectPredictions: 0,
      confidenceSum: 0,
      netDirectionalReturn: 0,
      lastLabeledAt: null,
      lastForecastAt: null,
      lastOutcomeAt: null,
      lastEvidenceAt: null,
      sourceModelVersions: new Set<string>(),
      windows: {
        day: {
          labeledPredictions: 0,
          activePredictions: 0,
          activeCorrectPredictions: 0,
          netDirectionalReturn: 0,
          independentDecisionKeys: new Set<string>(),
          independentDayKeys: new Set<string>(),
          fallbackIndependentDecisions: 0,
          fallbackIndependentDays: 0
        },
        week: {
          labeledPredictions: 0,
          activePredictions: 0,
          activeCorrectPredictions: 0,
          netDirectionalReturn: 0,
          independentDecisionKeys: new Set<string>(),
          independentDayKeys: new Set<string>(),
          fallbackIndependentDecisions: 0,
          fallbackIndependentDays: 0
        },
        month: {
          labeledPredictions: 0,
          activePredictions: 0,
          activeCorrectPredictions: 0,
          netDirectionalReturn: 0,
          independentDecisionKeys: new Set<string>(),
          independentDayKeys: new Set<string>(),
          fallbackIndependentDecisions: 0,
          fallbackIndependentDays: 0
        }
      }
    };
    previous.labeledPredictions += labeledPredictions;
    previous.activePredictions += activePredictions;
    previous.activeCorrectPredictions += activeCorrectPredictions;
    previous.confidenceSum +=
      labeledPredictions * Math.max(0, Math.min(1, finite(row.averageConfidence)));
    previous.netDirectionalReturn += finite(row.netDirectionalReturn);
    if (
      parsedLastLabeled
      && (
        previous.lastLabeledAt === null
        || parsedLastLabeled.getTime() > previous.lastLabeledAt.getTime()
      )
    ) {
      previous.lastLabeledAt = parsedLastLabeled;
    }
    const updateLatest = (
      key: 'lastForecastAt' | 'lastOutcomeAt' | 'lastEvidenceAt',
      candidate: Date | null
    ) => {
      if (
        candidate
        && (
          previous[key] === null
          || candidate.getTime() > previous[key]!.getTime()
        )
      ) previous[key] = candidate;
    };
    updateLatest('lastForecastAt', parsedLastForecast);
    updateLatest('lastOutcomeAt', parsedLastOutcome);
    updateLatest('lastEvidenceAt', parsedLastEvidence);
    const modelVersion = String(row.modelVersion ?? '').trim();
    if (modelVersion) previous.sourceModelVersions.add(modelVersion);

    for (const key of ['day', 'week', 'month'] as const) {
      const window = row.windows?.[key] ?? {};
      const windowActive = Math.max(0, finite(window.activePredictions));
      previous.windows[key].labeledPredictions +=
        Math.max(0, finite(window.labeledPredictions));
      previous.windows[key].activePredictions += windowActive;
      previous.windows[key].activeCorrectPredictions +=
        windowActive
        * Math.max(0, Math.min(1, finite(window.activeHitRate)));
      previous.windows[key].netDirectionalReturn +=
        finite(window.netDirectionalReturn);
      const decisionKeys = stringValues(window.independentDecisionKeys);
      const dayKeys = stringValues(window.independentDayKeys);
      decisionKeys.forEach((value) =>
        previous.windows[key].independentDecisionKeys.add(value)
      );
      dayKeys.forEach((value) =>
        previous.windows[key].independentDayKeys.add(value)
      );
      // The fallback supports older callers in tests/API consumers. The live
      // aggregation supplies keys, so compatible versions are de-duplicated.
      previous.windows[key].fallbackIndependentDecisions += Math.max(
        0,
        finite(window.independentDecisions)
      );
      previous.windows[key].fallbackIndependentDays = Math.max(
        previous.windows[key].fallbackIndependentDays,
        Math.max(0, finite(window.independentDays))
      );
    }
    aggregates.set(expertKey, previous);
  }

  return [...aggregates.values()].map((row) => {
    const windowSummary = (key: 'day' | 'week' | 'month') => {
      const window = row.windows[key];
      const independentDecisions = window.independentDecisionKeys.size > 0
        ? window.independentDecisionKeys.size
        : window.fallbackIndependentDecisions;
      const independentDays = window.independentDayKeys.size > 0
        ? window.independentDayKeys.size
        : window.fallbackIndependentDays;
      return {
        labeledPredictions: window.labeledPredictions,
        activePredictions: window.activePredictions,
        coverage: window.labeledPredictions > 0
          ? window.activePredictions / window.labeledPredictions
          : 0,
        activeHitRate: window.activePredictions > 0
          ? window.activeCorrectPredictions / window.activePredictions
          : 0,
        netDirectionalReturn: window.netDirectionalReturn,
        averageDirectionalReturn: window.activePredictions > 0
          ? window.netDirectionalReturn / window.activePredictions
          : 0,
        independentDecisions,
        independentDays
      };
    };
    return {
      expertKey: row.expertKey,
      modelType: row.modelType,
      algorithm: row.algorithm,
      stateVersion: row.stateVersion,
      labelContractVersion: row.labelContractVersion,
      trainingSymbol: row.trainingSymbol,
      labeledPredictions: row.labeledPredictions,
      activePredictions: row.activePredictions,
      noTradePredictions:
        row.labeledPredictions - row.activePredictions,
      coverage: row.labeledPredictions > 0
        ? row.activePredictions / row.labeledPredictions
        : 0,
      activeHitRate: row.activePredictions > 0
        ? row.activeCorrectPredictions / row.activePredictions
        : 0,
      averageConfidence: row.labeledPredictions > 0
        ? row.confidenceSum / row.labeledPredictions
        : 0,
      netDirectionalReturn: row.netDirectionalReturn,
      averageDirectionalReturn: row.activePredictions > 0
        ? row.netDirectionalReturn / row.activePredictions
        : 0,
      windows: {
        day: windowSummary('day'),
        week: windowSummary('week'),
        month: windowSummary('month')
      },
      sourceModelVersions: [...row.sourceModelVersions],
      sourceVersionCount: row.sourceModelVersions.size,
      lastLabeledAt: row.lastLabeledAt?.toISOString() ?? null,
      lastForecastAt: row.lastForecastAt?.toISOString() ?? null,
      lastOutcomeAt: row.lastOutcomeAt?.toISOString() ?? null,
      lastEvidenceAt: row.lastEvidenceAt?.toISOString() ?? null,
      evidenceScope: 'compatible_expert_versions'
    };
  });
}

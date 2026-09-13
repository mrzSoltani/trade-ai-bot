import type { UnifiedTrainingProgress } from './api';

type UnknownRecord = Record<string, unknown>;

export type TrainingProgressOutcome = 'passed' | 'rejected' | 'partial';
export type TrainingEvidenceState = 'advanced' | 'overlap' | 'unknown';
export type TrainingCumulativeMetric =
  | 'walkForwardEvaluations'
  | 'validationHeadSamples'
  | 'holdoutHeadSamples';

export type TrainingProgressHeadView = {
  horizonMinutes: number | null;
  modelType: string | null;
  algorithm: string | null;
  status: string | null;
  datasetVersion: string | null;
  periodEnd: string | null;
  gatePassed: boolean | null;
  samples: {
    total: number | null;
    train: number | null;
    validation: number | null;
    holdout: number | null;
  };
  tests: {
    walkForwardFolds: number | null;
    walkForwardSeeds: number | null;
    walkForwardEvaluations: number | null;
    stressCostMultiplier: number | null;
  };
  quality: {
    failureCount: number | null;
    testNetReturn: number | null;
    testSharpe: number | null;
    testHitRate: number | null;
    testBalancedAccuracy: number | null;
    testRocAuc: number | null;
    testMaxDrawdown: number | null;
    stressNetReturn: number | null;
  };
};

export type TrainingPrequentialView = {
  available: boolean | null;
  totalPredictions: number | null;
  maturedPredictions: number | null;
  pendingPredictions: number | null;
  excludedPredictions: number | null;
  activePredictions: number | null;
  coverage: number | null;
  hitRate: number | null;
  activeHitRate: number | null;
  averageConfidence: number | null;
  netDirectionalReturn: number | null;
  cumulativeMaturedPredictions: number | null;
  lastLabeledAt: string | null;
};

export type TrainingProgressPointView = {
  key: string;
  bundleId: string | null;
  algorithm: string | null;
  status: string | null;
  outcome: TrainingProgressOutcome;
  complete: boolean | null;
  missingHorizons: number[];
  startedAt: string | null;
  finishedAt: string | null;
  durationMs: number | null;
  ordinal: number | null;
  thisRun: {
    walkForwardEvaluations: number | null;
    validationHeadSamples: number | null;
    holdoutHeadSamples: number | null;
    stressScenarios: number | null;
    newDatasetVersions: number | null;
  };
  cumulative: {
    walkForwardEvaluations: number | null;
    validationHeadSamples: number | null;
    holdoutHeadSamples: number | null;
    stressScenarios: number | null;
    distinctDatasetVersions: number | null;
  };
  evidence: {
    latestPeriodEnd: string | null;
    comparableHeadCount: number | null;
    advancedHeadCount: number | null;
    marketWindowAdvanced: boolean | null;
    state: TrainingEvidenceState;
  };
  quality: {
    gatePassed: boolean | null;
    failureCount: number | null;
    worstTestNetReturn: number | null;
    worstTestSharpe: number | null;
    worstTestHitRate: number | null;
    worstTestRocAuc: number | null;
    worstTestMaxDrawdown: number | null;
  };
  heads: TrainingProgressHeadView[];
  prequential: TrainingPrequentialView;
};

export type TrainingProgressView = {
  generatedAt: string | null;
  points: TrainingProgressPointView[];
  latest: TrainingProgressPointView | null;
  summary: {
    totalBundles: number | null;
    completeBundles: number | null;
    partialBundles: number | null;
    returnedBundles: number;
    passedReturned: number;
    rejectedReturned: number;
    partialReturned: number;
    cumulativeWalkForwardEvaluations: number | null;
    cumulativeValidationHeadSamples: number | null;
    cumulativeHoldoutHeadSamples: number | null;
    cumulativeStressScenarios: number | null;
    distinctDatasetVersions: number | null;
    maturedShadowPredictions: number | null;
  };
  policy: {
    overlappingTestWindowsMayRepeatSamples: boolean | null;
    cumulativeHeadSamplesAreIndependentEvidence: boolean | null;
    distinctDatasetVersionsAreIndependentSamples: boolean | null;
    prequentialShadowUsesOnlyMaturedPredictions: boolean | null;
    prequentialShadowLabelContract: string | null;
    prequentialShadowMatchesTrainingFirstPassageContract: boolean | null;
    prequentialShadowCanApprove: boolean | null;
  };
  hasCumulativeRegression: boolean;
};

export type TrainingSeriesNode = {
  index: number;
  value: number;
};

export type TrainingHeadQualityMetric =
  | 'testNetReturn'
  | 'testSharpe'
  | 'testHitRate'
  | 'testBalancedAccuracy'
  | 'testRocAuc'
  | 'testMaxDrawdown'
  | 'stressNetReturn';

export type TrainingHeadSeriesNode = TrainingSeriesNode & {
  gatePassed: boolean | null;
  family: string;
};

const asRecord = (value: unknown): UnknownRecord =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as UnknownRecord
    : {};

const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

const count = (value: unknown): number | null => {
  const parsed = finite(value);
  return parsed !== null && parsed >= 0 ? parsed : null;
};

const bool = (value: unknown): boolean | null =>
  typeof value === 'boolean' ? value : null;

const text = (value: unknown): string | null =>
  typeof value === 'string' && value.trim().length > 0 ? value : null;

const modelFamily = (...values: Array<string | null>): string => {
  const value = values.filter(Boolean).join(' ').toLowerCase();
  if (value.includes('patchtst')) return 'patchtst';
  if (value.includes('tabm')) return 'tabm';
  if (value.includes('temporal_cnn') || value.includes('causal_tcn') || /(^|[^a-z0-9])tcn([^a-z0-9]|$)/.test(value)) return 'tcn';
  if (value.includes('lightgbm') || value.includes('lgbm')) return 'lightgbm';
  return 'unknown';
};

const firstNumber = (...values: unknown[]): number | null => {
  for (const value of values) {
    const parsed = finite(value);
    if (parsed !== null) return parsed;
  }
  return null;
};

const firstCount = (...values: unknown[]): number | null => {
  for (const value of values) {
    const parsed = count(value);
    if (parsed !== null) return parsed;
  }
  return null;
};

const firstBoolean = (...values: unknown[]): boolean | null => {
  for (const value of values) {
    const parsed = bool(value);
    if (parsed !== null) return parsed;
  }
  return null;
};

const timeValue = (value: string | null): number | null => {
  if (!value) return null;
  const parsed = new Date(value).getTime();
  return Number.isFinite(parsed) ? parsed : null;
};

function outcomeFor(
  status: string | null,
  complete: boolean | null,
  gatePassed: boolean | null
): TrainingProgressOutcome {
  const normalized = status?.trim().toLowerCase() ?? '';
  if (complete === false || ['partial', 'incomplete', 'failed', 'skipped'].includes(normalized)) return 'partial';
  if (gatePassed === true) return 'passed';
  if (gatePassed === false) return 'rejected';
  if (['trained', 'approved', 'deployed', 'passed', 'completed'].includes(normalized)) return 'passed';
  if (normalized === 'rejected') return 'rejected';
  return 'partial';
}

function evidenceState(value: boolean | null): TrainingEvidenceState {
  if (value === true) return 'advanced';
  if (value === false) return 'overlap';
  return 'unknown';
}

function parsePrequential(value: unknown): TrainingPrequentialView {
  const source = asRecord(value);
  return {
    available: bool(source.available),
    totalPredictions: count(source.totalPredictions),
    maturedPredictions: count(source.maturedPredictions),
    pendingPredictions: count(source.pendingPredictions),
    excludedPredictions: count(source.excludedPredictions),
    activePredictions: count(source.activePredictions),
    coverage: finite(source.coverage),
    hitRate: finite(source.hitRate),
    activeHitRate: finite(source.activeHitRate),
    averageConfidence: finite(source.averageConfidence),
    netDirectionalReturn: finite(source.netDirectionalReturn),
    cumulativeMaturedPredictions: count(source.cumulativeMaturedPredictions),
    lastLabeledAt: text(source.lastLabeledAt)
  };
}

function parsePoint(value: unknown, index: number, topLevelPrequential: unknown): TrainingProgressPointView {
  const source = asRecord(value);
  const run = asRecord(source.thisRun);
  const cumulative = asRecord(source.cumulative);
  const evidence = asRecord(source.evidence);
  const quality = asRecord(source.quality);
  const worstHead = asRecord(quality.worstHead);
  const rawHeads = Array.isArray(source.heads)
    ? source.heads
    : Array.isArray(quality.heads)
      ? quality.heads
      : [];
  const heads = rawHeads.map((head): TrainingProgressHeadView => {
    const item = asRecord(head);
    const headQuality = asRecord(item.quality);
    const samples = asRecord(item.samples);
    const tests = asRecord(item.tests);
    return {
      horizonMinutes: count(item.horizonMinutes),
      modelType: text(item.modelType),
      algorithm: text(item.algorithm),
      status: text(item.status),
      datasetVersion: text(item.datasetVersion),
      periodEnd: text(item.periodEnd),
      gatePassed: bool(headQuality.gatePassed),
      samples: {
        total: count(samples.total),
        train: count(samples.train),
        validation: count(samples.validation),
        holdout: count(samples.holdout)
      },
      tests: {
        walkForwardFolds: count(tests.walkForwardFolds),
        walkForwardSeeds: count(tests.walkForwardSeeds),
        walkForwardEvaluations: count(tests.walkForwardEvaluations),
        stressCostMultiplier: finite(tests.stressCostMultiplier)
      },
      quality: {
        failureCount: count(headQuality.failureCount),
        testNetReturn: finite(headQuality.testNetReturn),
        testSharpe: finite(headQuality.testSharpe),
        testHitRate: finite(headQuality.testHitRate),
        testBalancedAccuracy: finite(headQuality.testBalancedAccuracy),
        testRocAuc: finite(headQuality.testRocAuc),
        testMaxDrawdown: finite(headQuality.testMaxDrawdown),
        stressNetReturn: finite(headQuality.stressNetReturn)
      }
    };
  });
  const gatePassed = firstBoolean(quality.gatePassed, quality.bundleGatePassed);
  const status = text(source.status);
  const complete = bool(source.complete);
  const missingHorizons = Array.isArray(source.missingHorizons)
    ? source.missingHorizons.flatMap((item) => {
      const parsed = count(item);
      return parsed === null ? [] : [parsed];
    })
    : [];
  const bundleId = text(source.bundleId);
  const ordinal = firstCount(cumulative.bundleOrdinal, cumulative.globalBundleOrdinal);
  const marketWindowAdvanced = bool(evidence.marketWindowAdvanced);
  const pointPrequential = source.prequentialShadow ?? topLevelPrequential;

  return {
    key: bundleId ?? `training-progress-${index}`,
    bundleId,
    algorithm: text(source.algorithm),
    status,
    outcome: outcomeFor(status, complete, gatePassed),
    complete,
    missingHorizons,
    startedAt: text(source.startedAt),
    finishedAt: text(source.finishedAt),
    durationMs: count(source.durationMs),
    ordinal,
    thisRun: {
      walkForwardEvaluations: count(run.walkForwardEvaluations),
      validationHeadSamples: count(run.validationHeadSamples),
      holdoutHeadSamples: count(run.holdoutHeadSamples),
      stressScenarios: count(run.stressScenarios),
      newDatasetVersions: firstCount(run.newDatasetVersions, evidence.newDatasetVersionCount)
    },
    cumulative: {
      walkForwardEvaluations: count(cumulative.walkForwardEvaluations),
      validationHeadSamples: count(cumulative.validationHeadSamples),
      holdoutHeadSamples: count(cumulative.holdoutHeadSamples),
      stressScenarios: count(cumulative.stressScenarios),
      distinctDatasetVersions: count(cumulative.distinctDatasetVersions)
    },
    evidence: {
      latestPeriodEnd: text(evidence.latestPeriodEnd),
      comparableHeadCount: count(evidence.comparableHeadCount),
      advancedHeadCount: count(evidence.advancedHeadCount),
      marketWindowAdvanced,
      state: evidenceState(marketWindowAdvanced)
    },
    quality: {
      gatePassed,
      failureCount: count(quality.failureCount),
      worstTestNetReturn: firstNumber(quality.worstTestNetReturn, worstHead.testReturn),
      worstTestSharpe: firstNumber(quality.worstTestSharpe, worstHead.testSharpe),
      worstTestHitRate: firstNumber(quality.worstTestHitRate, worstHead.hitRate),
      worstTestRocAuc: firstNumber(quality.worstTestRocAuc, worstHead.auc),
      worstTestMaxDrawdown: firstNumber(quality.worstTestMaxDrawdown, worstHead.maxDrawdown)
    },
    heads,
    prequential: parsePrequential(pointPrequential)
  };
}

const chronological = (left: TrainingProgressPointView, right: TrainingProgressPointView): number => {
  if (left.ordinal !== null && right.ordinal !== null && left.ordinal !== right.ordinal) {
    return left.ordinal - right.ordinal;
  }
  const leftTime = timeValue(left.finishedAt) ?? timeValue(left.startedAt);
  const rightTime = timeValue(right.finishedAt) ?? timeValue(right.startedAt);
  if (leftTime !== null && rightTime !== null && leftTime !== rightTime) return leftTime - rightTime;
  if (left.ordinal !== null && right.ordinal === null) return -1;
  if (left.ordinal === null && right.ordinal !== null) return 1;
  return 0;
};

function latestMetric(
  latest: TrainingProgressPointView | null,
  metric: keyof TrainingProgressPointView['cumulative']
): number | null {
  return latest?.cumulative[metric] ?? null;
}

function hasRegression(points: TrainingProgressPointView[]): boolean {
  const metrics: TrainingCumulativeMetric[] = [
    'walkForwardEvaluations',
    'validationHeadSamples',
    'holdoutHeadSamples'
  ];
  return metrics.some((metric) => {
    let previous: number | null = null;
    for (const point of points) {
      const current = point.cumulative[metric];
      if (current === null) continue;
      if (previous !== null && current < previous) return true;
      previous = current;
    }
    return false;
  });
}

export function buildTrainingProgressView(payload: UnifiedTrainingProgress | null | undefined): TrainingProgressView {
  const source = asRecord(payload);
  const rawPoints = Array.isArray(source.points) ? source.points : [];
  const points = rawPoints
    .map((point, index) => parsePoint(point, index, source.prequentialShadow))
    .sort(chronological);
  const latest = points.at(-1) ?? null;
  const rawSummary = asRecord(source.summary);
  const summaryCumulative = asRecord(rawSummary.cumulative);
  const rawPolicy = asRecord(source.policy);

  return {
    generatedAt: text(source.generatedAt),
    points,
    latest,
    summary: {
      totalBundles: count(rawSummary.totalBundles),
      completeBundles: count(rawSummary.completeBundles),
      partialBundles: count(rawSummary.partialBundles),
      returnedBundles: count(rawSummary.returnedBundles) ?? points.length,
      passedReturned: points.filter((point) => point.outcome === 'passed').length,
      rejectedReturned: points.filter((point) => point.outcome === 'rejected').length,
      partialReturned: points.filter((point) => point.outcome === 'partial').length,
      cumulativeWalkForwardEvaluations: firstCount(
        summaryCumulative.walkForwardEvaluations,
        latestMetric(latest, 'walkForwardEvaluations')
      ),
      cumulativeValidationHeadSamples: firstCount(
        summaryCumulative.validationHeadSamples,
        latestMetric(latest, 'validationHeadSamples')
      ),
      cumulativeHoldoutHeadSamples: firstCount(
        summaryCumulative.holdoutHeadSamples,
        latestMetric(latest, 'holdoutHeadSamples')
      ),
      cumulativeStressScenarios: firstCount(
        summaryCumulative.stressScenarios,
        latestMetric(latest, 'stressScenarios')
      ),
      distinctDatasetVersions: firstCount(
        summaryCumulative.distinctDatasetVersions,
        latestMetric(latest, 'distinctDatasetVersions')
      ),
      maturedShadowPredictions: firstCount(
        summaryCumulative.maturedShadowPredictions,
        latest?.prequential.cumulativeMaturedPredictions
      )
    },
    policy: {
      overlappingTestWindowsMayRepeatSamples: bool(rawPolicy.overlappingTestWindowsMayRepeatSamples),
      cumulativeHeadSamplesAreIndependentEvidence: bool(rawPolicy.cumulativeHeadSamplesAreIndependentEvidence),
      distinctDatasetVersionsAreIndependentSamples: bool(rawPolicy.distinctDatasetVersionsAreIndependentSamples),
      prequentialShadowUsesOnlyMaturedPredictions: bool(rawPolicy.prequentialShadowUsesOnlyMaturedPredictions),
      prequentialShadowLabelContract: text(rawPolicy.prequentialShadowLabelContract),
      prequentialShadowMatchesTrainingFirstPassageContract: bool(rawPolicy.prequentialShadowMatchesTrainingFirstPassageContract),
      prequentialShadowCanApprove: bool(rawPolicy.prequentialShadowCanApprove)
    },
    hasCumulativeRegression: hasRegression(points)
  };
}

export function trainingSeriesSegments(
  points: TrainingProgressPointView[],
  metric: TrainingCumulativeMetric
): TrainingSeriesNode[][] {
  const segments: TrainingSeriesNode[][] = [];
  let current: TrainingSeriesNode[] = [];
  points.forEach((point, index) => {
    const value = point.cumulative[metric];
    if (value === null) {
      if (current.length) segments.push(current);
      current = [];
      return;
    }
    current.push({ index, value });
  });
  if (current.length) segments.push(current);
  return segments;
}

export function trainingSeriesMaximum(
  points: TrainingProgressPointView[],
  metrics: TrainingCumulativeMetric[]
): number | null {
  const values = points.flatMap((point) =>
    metrics.flatMap((metric) => {
      const value = point.cumulative[metric];
      return value === null ? [] : [value];
    })
  );
  return values.length ? Math.max(...values) : null;
}

export function trainingHeadHorizons(points: TrainingProgressPointView[]): number[] {
  const horizons = points.flatMap((point) =>
    point.heads.flatMap((head) => head.horizonMinutes === null ? [] : [head.horizonMinutes])
  );
  return [...new Set(horizons)].sort((left, right) => left - right);
}

export function trainingHeadQualitySegments(
  points: TrainingProgressPointView[],
  horizonMinutes: number,
  metric: TrainingHeadQualityMetric
): TrainingHeadSeriesNode[][] {
  const segments: TrainingHeadSeriesNode[][] = [];
  const families = [...new Set(points.flatMap((point) => point.heads
    .filter((head) => head.horizonMinutes === horizonMinutes)
    .map((head) => modelFamily(head.algorithm, point.algorithm, head.modelType, point.bundleId))))];
  for (const family of families) {
    let current: TrainingHeadSeriesNode[] = [];
    for (const [index, point] of points.entries()) {
      const matchingHeads = point.heads.filter((candidate) => candidate.horizonMinutes === horizonMinutes);
      const head = matchingHeads.find((candidate) => (
        modelFamily(candidate.algorithm, point.algorithm, candidate.modelType, point.bundleId) === family
      ));
      const pointHasFamily = point.heads.some((candidate) => (
        modelFamily(candidate.algorithm, point.algorithm, candidate.modelType, point.bundleId) === family
      )) || modelFamily(point.algorithm, point.bundleId) === family;
      if (!pointHasFamily) continue;
      const value = head?.quality[metric] ?? null;
      if (value === null) {
        if (current.length) segments.push(current);
        current = [];
        continue;
      }
      current.push({ index, value, gatePassed: head?.gatePassed ?? null, family });
    }
    if (current.length) segments.push(current);
  }
  return segments;
}

const UNIFIED_HEADS = [
  ['unified_market_5m', 5],
  ['unified_market_15m', 15],
  ['unified_market_30m', 30]
] as const;

const DEFAULT_LIMIT = 24;
const MAX_LIMIT = 60;

type UnknownRecord = Record<string, unknown>;

export type UnifiedTrainingProgress = {
  generatedAt: string;
  order: 'ascending';
  policy: {
    defaultLimit: number;
    maxLimit: number;
    cumulativeScope: 'all_persisted_unified_bundles';
    walkForwardEvaluationUnit: 'one_fold_seed_evaluation_for_one_horizon_head';
    headSampleUnit: 'one_row_evaluated_by_one_horizon_head';
    overlappingTestWindowsMayRepeatSamples: true;
    cumulativeHeadSamplesAreIndependentEvidence: false;
    distinctDatasetVersionUnit: 'model_type_plus_dataset_version_snapshot';
    distinctDatasetVersionsAreIndependentSamples: false;
    prequentialShadowUsesOnlyMaturedPredictions: true;
    prequentialShadowLabelContract: 'close_to_close_directional_feedback_v1';
    prequentialShadowMatchesTrainingFirstPassageContract: false;
    prequentialShadowCanApprove: false;
  };
  summary: {
    totalBundles: number;
    completeBundles: number;
    partialBundles: number;
    returnedBundles: number;
    cumulative: {
      walkForwardEvaluations: number;
      validationHeadSamples: number;
      holdoutHeadSamples: number;
      stressScenarios: number;
      distinctDatasetVersions: number;
      maturedShadowPredictions: number;
    };
  };
  points: UnifiedTrainingProgressPoint[];
};

export type UnifiedTrainingProgressPoint = {
  bundleId: string;
  algorithm: string | null;
  status: 'trained' | 'rejected' | 'partial';
  complete: boolean;
  missingHorizons: number[];
  startedAt: string | null;
  finishedAt: string | null;
  durationMs: number | null;
  heads: UnifiedTrainingProgressHead[];
  thisRun: {
    walkForwardEvaluations: number;
    validationHeadSamples: number;
    holdoutHeadSamples: number;
    stressScenarios: number;
    newDatasetVersions: number;
  };
  cumulative: {
    bundleOrdinal: number;
    walkForwardEvaluations: number;
    validationHeadSamples: number;
    holdoutHeadSamples: number;
    stressScenarios: number;
    distinctDatasetVersions: number;
  };
  evidence: {
    latestPeriodEnd: string | null;
    comparableHeadCount: number;
    advancedHeadCount: number;
    marketWindowAdvanced: boolean | null;
  };
  quality: {
    gatePassed: boolean;
    failureCount: number;
    worstTestNetReturn: number | null;
    worstTestSharpe: number | null;
    worstTestHitRate: number | null;
    worstTestRocAuc: number | null;
    worstTestMaxDrawdown: number | null;
  };
  prequentialShadow: {
    mode: 'prequential_shadow';
    available: boolean;
    totalPredictions: number;
    maturedPredictions: number;
    pendingPredictions: number;
    excludedPredictions: number;
    activePredictions: number;
    coverage: number | null;
    hitRate: number | null;
    activeHitRate: number | null;
    averageConfidence: number | null;
    netDirectionalReturn: number;
    averageDirectionalReturn: number | null;
    firstPredictionAt: string | null;
    lastLabeledAt: string | null;
    cumulativeMaturedPredictions: number;
  };
};

export type UnifiedTrainingProgressHead = {
  horizonMinutes: number;
  modelType: string;
  algorithm: string | null;
  runId: string;
  status: string;
  modelVersion: string | null;
  datasetVersion: string | null;
  periodStart: string | null;
  periodEnd: string | null;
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
    gatePassed: boolean | null;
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

type BuildProgressInput = {
  runs: ReadonlyArray<UnknownRecord>;
  versions?: ReadonlyArray<UnknownRecord>;
  shadowRows?: ReadonlyArray<UnknownRecord>;
  limit?: number;
  generatedAt?: string | Date;
};

type VersionEvidence = {
  modelVersion: string | null;
  datasetVersion: string | null;
  periodStart: string | null;
  periodEnd: string | null;
  createdAtMs: number;
};

type ShadowAggregate = {
  totalPredictions: number;
  maturedPredictions: number;
  excludedPredictions: number;
  activePredictions: number;
  correctPredictions: number;
  activeCorrectPredictions: number;
  confidenceSum: number;
  netDirectionalReturn: number;
  firstPredictionAt: string | null;
  lastLabeledAt: string | null;
};

const asRecord = (value: unknown): UnknownRecord =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as UnknownRecord
    : {};

const text = (value: unknown, maximum = 240): string | null => {
  if (typeof value !== 'string') return null;
  const normalized = value.trim();
  return normalized ? normalized.slice(0, maximum) : null;
};

const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

const nonNegativeCount = (value: unknown): number => {
  const number = finite(value);
  return number === null ? 0 : Math.max(0, Math.floor(number));
};

const metricBoolean = (value: unknown): boolean | null => {
  const number = finite(value);
  return number === null ? null : number >= 1;
};

const dateValue = (value: unknown): { iso: string; milliseconds: number } | null => {
  if (!(typeof value === 'string' || value instanceof Date)) return null;
  const date = new Date(value);
  const milliseconds = date.getTime();
  return Number.isFinite(milliseconds)
    ? { iso: date.toISOString(), milliseconds }
    : null;
};

const ratio = (numerator: number, denominator: number): number | null =>
  denominator > 0 ? numerator / denominator : null;

const minimumFinite = (values: Array<number | null>): number | null => {
  const available = values.filter((value): value is number => value !== null);
  return available.length ? Math.min(...available) : null;
};

const horizonFor = (modelType: string): number | null =>
  UNIFIED_HEADS.find(([candidate]) => candidate === modelType)?.[1] ?? null;

function buildVersionEvidence(
  versions: ReadonlyArray<UnknownRecord>
): Map<string, VersionEvidence> {
  const evidence = new Map<string, VersionEvidence>();
  for (const version of versions) {
    const bundleId = text(version.bundleId);
    const modelType = text(version.modelType);
    if (!bundleId || !modelType || horizonFor(modelType) === null) continue;
    const trainingPeriod = asRecord(version.trainingPeriod);
    const createdAt = dateValue(version.createdAt);
    const key = `${bundleId}\u001f${modelType}`;
    const candidate: VersionEvidence = {
      modelVersion: text(version.modelVersion),
      datasetVersion: text(version.datasetVersion),
      periodStart: dateValue(trainingPeriod.start)?.iso ?? null,
      periodEnd: dateValue(trainingPeriod.end)?.iso ?? null,
      createdAtMs: createdAt?.milliseconds ?? 0
    };
    const previous = evidence.get(key);
    if (!previous || candidate.createdAtMs >= previous.createdAtMs) evidence.set(key, candidate);
  }
  return evidence;
}

function buildShadowAggregates(
  rows: ReadonlyArray<UnknownRecord>
): Map<string, ShadowAggregate> {
  const byBundle = new Map<string, ShadowAggregate>();
  for (const row of rows) {
    const identifier = asRecord(row._id);
    const bundleId = text(row.bundleId) ?? text(identifier.bundleId);
    if (!bundleId) continue;
    const previous = byBundle.get(bundleId) ?? {
      totalPredictions: 0,
      maturedPredictions: 0,
      excludedPredictions: 0,
      activePredictions: 0,
      correctPredictions: 0,
      activeCorrectPredictions: 0,
      confidenceSum: 0,
      netDirectionalReturn: 0,
      firstPredictionAt: null,
      lastLabeledAt: null
    };
    previous.totalPredictions += nonNegativeCount(row.totalPredictions);
    previous.maturedPredictions += nonNegativeCount(row.maturedPredictions);
    previous.excludedPredictions += nonNegativeCount(row.excludedPredictions);
    previous.activePredictions += nonNegativeCount(row.activePredictions);
    previous.correctPredictions += nonNegativeCount(row.correctPredictions);
    previous.activeCorrectPredictions += nonNegativeCount(row.activeCorrectPredictions);
    previous.confidenceSum += finite(row.confidenceSum) ?? 0;
    previous.netDirectionalReturn += finite(row.netDirectionalReturn) ?? 0;
    const first = dateValue(row.firstPredictionAt);
    const currentFirst = dateValue(previous.firstPredictionAt);
    if (first && (!currentFirst || first.milliseconds < currentFirst.milliseconds)) {
      previous.firstPredictionAt = first.iso;
    }
    const last = dateValue(row.lastLabeledAt);
    const currentLast = dateValue(previous.lastLabeledAt);
    if (last && (!currentLast || last.milliseconds > currentLast.milliseconds)) {
      previous.lastLabeledAt = last.iso;
    }
    byBundle.set(bundleId, previous);
  }
  return byBundle;
}

export function buildUnifiedTrainingProgress({
  runs,
  versions = [],
  shadowRows = [],
  limit = DEFAULT_LIMIT,
  generatedAt = new Date()
}: BuildProgressInput): UnifiedTrainingProgress {
  const boundedLimit = Math.max(1, Math.min(MAX_LIMIT, Math.floor(finite(limit) ?? DEFAULT_LIMIT)));
  const versionEvidence = buildVersionEvidence(versions);
  const grouped = new Map<string, Map<string, UnifiedTrainingProgressHead & {
    startedAtMs: number | null;
    finishedAtMs: number | null;
    stressAvailable: boolean;
  }>>();

  for (const run of runs) {
    const modelType = text(run.modelType);
    const horizonMinutes = modelType ? horizonFor(modelType) : null;
    if (!modelType || horizonMinutes === null) continue;
    const parameters = asRecord(run.parameters);
    const metrics = asRecord(run.metrics);
    const bundleId = text(parameters.bundleId);
    const runId = text(run.runId);
    if (!bundleId || !runId) continue;
    const version = versionEvidence.get(`${bundleId}\u001f${modelType}`);
    const startedAt = dateValue(run.startedAt);
    const finishedAt = dateValue(run.finishedAt);
    const candidate = {
      horizonMinutes,
      modelType,
      algorithm: text(run.algorithm, 100)
        ?? text(parameters.algorithm, 100),
      runId,
      status: text(run.status, 80) ?? 'unknown',
      modelVersion: version?.modelVersion ?? null,
      datasetVersion: text(parameters.datasetVersion) ?? version?.datasetVersion ?? null,
      periodStart: version?.periodStart ?? null,
      periodEnd: version?.periodEnd ?? null,
      samples: {
        total: finite(metrics.samples) ?? finite(parameters.sampleCount),
        train: finite(metrics.train_samples),
        validation: finite(metrics.validation_samples),
        holdout: finite(metrics.test_samples)
      },
      tests: {
        walkForwardFolds: finite(metrics.walk_forward_fold_count),
        walkForwardSeeds: finite(metrics.walk_forward_seed_count),
        walkForwardEvaluations: finite(metrics.walk_forward_evaluation_count),
        stressCostMultiplier: finite(metrics.stress_test_cost_multiplier)
      },
      quality: {
        gatePassed: metricBoolean(metrics.quality_gate_passed),
        failureCount: finite(metrics.quality_gate_failure_count),
        testNetReturn: finite(metrics.test_net_return_proxy),
        testSharpe: finite(metrics.test_sharpe_proxy),
        testHitRate: finite(metrics.test_directional_hit_rate),
        testBalancedAccuracy: finite(metrics.test_balanced_accuracy),
        testRocAuc: finite(metrics.test_roc_auc_ovr_macro),
        testMaxDrawdown: finite(metrics.test_max_drawdown_proxy),
        stressNetReturn: finite(metrics.stress_test_net_return_proxy)
      },
      startedAtMs: startedAt?.milliseconds ?? null,
      finishedAtMs: finishedAt?.milliseconds ?? null,
      stressAvailable: metricBoolean(metrics.stress_test_available) === true
    };
    const heads = grouped.get(bundleId) ?? new Map();
    const previous = heads.get(modelType);
    if (
      !previous
      || (candidate.finishedAtMs ?? 0) >= (previous.finishedAtMs ?? 0)
    ) {
      heads.set(modelType, candidate);
    }
    grouped.set(bundleId, heads);
  }

  const shadowByBundle = buildShadowAggregates(shadowRows);
  const allDatasetVersions = new Set<string>();
  const latestPeriodByHead = new Map<string, number>();
  let cumulativeWalkForwardEvaluations = 0;
  let cumulativeValidationHeadSamples = 0;
  let cumulativeHoldoutHeadSamples = 0;
  let cumulativeStressScenarios = 0;
  let cumulativeMaturedShadowPredictions = 0;

  const bundles = [...grouped.entries()]
    .map(([bundleId, heads]) => {
      const orderedHeads = [...heads.values()].sort((left, right) => left.horizonMinutes - right.horizonMinutes);
      const startedTimes = orderedHeads.flatMap((head) => head.startedAtMs === null ? [] : [head.startedAtMs]);
      const finishedTimes = orderedHeads.flatMap((head) => head.finishedAtMs === null ? [] : [head.finishedAtMs]);
      return {
        bundleId,
        orderedHeads,
        startedAtMs: startedTimes.length ? Math.min(...startedTimes) : null,
        finishedAtMs: finishedTimes.length ? Math.max(...finishedTimes) : null
      };
    })
    .sort((left, right) =>
      (left.finishedAtMs ?? 0) - (right.finishedAtMs ?? 0)
      || left.bundleId.localeCompare(right.bundleId)
    )
    .map(({ bundleId, orderedHeads, startedAtMs, finishedAtMs }, index): UnifiedTrainingProgressPoint => {
      const presentHorizons = new Set(orderedHeads.map((head) => head.horizonMinutes));
      const missingHorizons = UNIFIED_HEADS
        .map(([, horizon]) => horizon)
        .filter((horizon) => !presentHorizons.has(horizon));
      const complete = missingHorizons.length === 0;
      const status: UnifiedTrainingProgressPoint['status'] = !complete
        ? 'partial'
        : orderedHeads.every((head) => head.status === 'trained')
          ? 'trained'
          : 'rejected';
      const walkForwardEvaluations = orderedHeads.reduce(
        (total, head) => total + nonNegativeCount(head.tests.walkForwardEvaluations),
        0
      );
      const validationHeadSamples = orderedHeads.reduce(
        (total, head) => total + nonNegativeCount(head.samples.validation),
        0
      );
      const holdoutHeadSamples = orderedHeads.reduce(
        (total, head) => total + nonNegativeCount(head.samples.holdout),
        0
      );
      const stressScenarios = orderedHeads.filter((head) => head.stressAvailable).length;
      let newDatasetVersions = 0;
      for (const head of orderedHeads) {
        if (!head.datasetVersion) continue;
        const identity = `${head.modelType}\u001f${head.datasetVersion}`;
        if (!allDatasetVersions.has(identity)) {
          allDatasetVersions.add(identity);
          newDatasetVersions += 1;
        }
      }

      let comparableHeadCount = 0;
      let advancedHeadCount = 0;
      const periodEnds: Array<{ iso: string; milliseconds: number }> = [];
      for (const head of orderedHeads) {
        const periodEnd = dateValue(head.periodEnd);
        if (!periodEnd) continue;
        periodEnds.push(periodEnd);
        const previous = latestPeriodByHead.get(head.modelType);
        if (previous !== undefined) {
          comparableHeadCount += 1;
          if (periodEnd.milliseconds > previous) advancedHeadCount += 1;
        }
        if (previous === undefined || periodEnd.milliseconds > previous) {
          latestPeriodByHead.set(head.modelType, periodEnd.milliseconds);
        }
      }

      cumulativeWalkForwardEvaluations += walkForwardEvaluations;
      cumulativeValidationHeadSamples += validationHeadSamples;
      cumulativeHoldoutHeadSamples += holdoutHeadSamples;
      cumulativeStressScenarios += stressScenarios;

      const shadow = shadowByBundle.get(bundleId) ?? {
        totalPredictions: 0,
        maturedPredictions: 0,
        excludedPredictions: 0,
        activePredictions: 0,
        correctPredictions: 0,
        activeCorrectPredictions: 0,
        confidenceSum: 0,
        netDirectionalReturn: 0,
        firstPredictionAt: null,
        lastLabeledAt: null
      };
      cumulativeMaturedShadowPredictions += shadow.maturedPredictions;
      const latestPeriodEnd = periodEnds.sort((left, right) => right.milliseconds - left.milliseconds)[0]?.iso ?? null;
      const publicHeads: UnifiedTrainingProgressHead[] = orderedHeads.map(({
        startedAtMs: _startedAtMs,
        finishedAtMs: _finishedAtMs,
        stressAvailable: _stressAvailable,
        ...head
      }) => head);
      const algorithms = [...new Set(
        publicHeads
          .map((head) => head.algorithm)
          .filter((algorithm): algorithm is string => Boolean(algorithm))
      )];
      return {
        bundleId,
        algorithm: algorithms.length === 1 ? algorithms[0] : null,
        status,
        complete,
        missingHorizons,
        startedAt: startedAtMs === null ? null : new Date(startedAtMs).toISOString(),
        finishedAt: finishedAtMs === null ? null : new Date(finishedAtMs).toISOString(),
        durationMs: startedAtMs === null || finishedAtMs === null
          ? null
          : Math.max(0, finishedAtMs - startedAtMs),
        heads: publicHeads,
        thisRun: {
          walkForwardEvaluations,
          validationHeadSamples,
          holdoutHeadSamples,
          stressScenarios,
          newDatasetVersions
        },
        cumulative: {
          bundleOrdinal: index + 1,
          walkForwardEvaluations: cumulativeWalkForwardEvaluations,
          validationHeadSamples: cumulativeValidationHeadSamples,
          holdoutHeadSamples: cumulativeHoldoutHeadSamples,
          stressScenarios: cumulativeStressScenarios,
          distinctDatasetVersions: allDatasetVersions.size
        },
        evidence: {
          latestPeriodEnd,
          comparableHeadCount,
          advancedHeadCount,
          marketWindowAdvanced: comparableHeadCount > 0 ? advancedHeadCount > 0 : null
        },
        quality: {
          gatePassed: complete && publicHeads.every((head) => head.quality.gatePassed === true),
          failureCount: publicHeads.reduce((total, head) => total + nonNegativeCount(head.quality.failureCount), 0),
          worstTestNetReturn: minimumFinite(publicHeads.map((head) => head.quality.testNetReturn)),
          worstTestSharpe: minimumFinite(publicHeads.map((head) => head.quality.testSharpe)),
          worstTestHitRate: minimumFinite(publicHeads.map((head) => head.quality.testHitRate)),
          worstTestRocAuc: minimumFinite(publicHeads.map((head) => head.quality.testRocAuc)),
          worstTestMaxDrawdown: minimumFinite(publicHeads.map((head) => head.quality.testMaxDrawdown))
        },
        prequentialShadow: {
          mode: 'prequential_shadow',
          available: shadow.maturedPredictions > 0,
          totalPredictions: shadow.totalPredictions,
          maturedPredictions: shadow.maturedPredictions,
          pendingPredictions: Math.max(
            0,
            shadow.totalPredictions - shadow.maturedPredictions - shadow.excludedPredictions
          ),
          excludedPredictions: shadow.excludedPredictions,
          activePredictions: shadow.activePredictions,
          coverage: ratio(shadow.activePredictions, shadow.maturedPredictions),
          hitRate: ratio(shadow.correctPredictions, shadow.maturedPredictions),
          activeHitRate: ratio(shadow.activeCorrectPredictions, shadow.activePredictions),
          averageConfidence: ratio(shadow.confidenceSum, shadow.maturedPredictions),
          netDirectionalReturn: shadow.netDirectionalReturn,
          averageDirectionalReturn: ratio(shadow.netDirectionalReturn, shadow.maturedPredictions),
          firstPredictionAt: shadow.firstPredictionAt,
          lastLabeledAt: shadow.lastLabeledAt,
          cumulativeMaturedPredictions: cumulativeMaturedShadowPredictions
        }
      };
    });

  const points = bundles.slice(-boundedLimit);
  const generated = dateValue(generatedAt)?.iso ?? new Date().toISOString();
  const finalCumulative = bundles.at(-1);
  return {
    generatedAt: generated,
    order: 'ascending',
    policy: {
      defaultLimit: DEFAULT_LIMIT,
      maxLimit: MAX_LIMIT,
      cumulativeScope: 'all_persisted_unified_bundles',
      walkForwardEvaluationUnit: 'one_fold_seed_evaluation_for_one_horizon_head',
      headSampleUnit: 'one_row_evaluated_by_one_horizon_head',
      overlappingTestWindowsMayRepeatSamples: true,
      cumulativeHeadSamplesAreIndependentEvidence: false,
      distinctDatasetVersionUnit: 'model_type_plus_dataset_version_snapshot',
      distinctDatasetVersionsAreIndependentSamples: false,
      prequentialShadowUsesOnlyMaturedPredictions: true,
      prequentialShadowLabelContract: 'close_to_close_directional_feedback_v1',
      prequentialShadowMatchesTrainingFirstPassageContract: false,
      prequentialShadowCanApprove: false
    },
    summary: {
      totalBundles: bundles.length,
      completeBundles: bundles.filter((bundle) => bundle.complete).length,
      partialBundles: bundles.filter((bundle) => !bundle.complete).length,
      returnedBundles: points.length,
      cumulative: {
        walkForwardEvaluations: finalCumulative?.cumulative.walkForwardEvaluations ?? 0,
        validationHeadSamples: finalCumulative?.cumulative.validationHeadSamples ?? 0,
        holdoutHeadSamples: finalCumulative?.cumulative.holdoutHeadSamples ?? 0,
        stressScenarios: finalCumulative?.cumulative.stressScenarios ?? 0,
        distinctDatasetVersions: finalCumulative?.cumulative.distinctDatasetVersions ?? 0,
        maturedShadowPredictions: finalCumulative?.prequentialShadow.cumulativeMaturedPredictions ?? 0
      }
    },
    points
  };
}

export function limitUnifiedTrainingProgress(
  progress: UnifiedTrainingProgress,
  limit: number
): UnifiedTrainingProgress {
  const boundedLimit = Math.max(1, Math.min(MAX_LIMIT, Math.floor(finite(limit) ?? DEFAULT_LIMIT)));
  const points = progress.points.slice(-boundedLimit);
  return {
    ...progress,
    summary: {
      ...progress.summary,
      returnedBundles: points.length
    },
    points
  };
}

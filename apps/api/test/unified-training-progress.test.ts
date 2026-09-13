import assert from 'node:assert/strict';
import test from 'node:test';
import { buildUnifiedTrainingProgress } from '../src/models/unified-training-progress';

const modelTypes = [
  'unified_market_5m',
  'unified_market_15m',
  'unified_market_30m'
] as const;

function run(
  bundleId: string,
  modelType: typeof modelTypes[number],
  finishedAt: string,
  options: {
    datasetVersion?: string;
    evaluations?: number;
    validationSamples?: number;
    holdoutSamples?: number;
    metrics?: Record<string, unknown>;
    status?: string;
    algorithm?: string;
  } = {}
): Record<string, unknown> {
  const horizon = Number.parseInt(modelType.match(/_(\d+)m$/)?.[1] ?? '0', 10);
  return {
    runId: `${bundleId}-${horizon}m`,
    modelType,
    algorithm: options.algorithm,
    status: options.status ?? 'trained',
    startedAt: new Date(new Date(finishedAt).getTime() - 1_000),
    finishedAt,
    parameters: {
      bundleId,
      algorithm: options.algorithm,
      datasetVersion: options.datasetVersion ?? `${bundleId}-${horizon}-dataset`,
      sampleCount: 1_000
    },
    metrics: {
      samples: 1_000,
      train_samples: 700,
      validation_samples: options.validationSamples ?? 100,
      test_samples: options.holdoutSamples ?? 50,
      walk_forward_fold_count: 3,
      walk_forward_seed_count: 3,
      walk_forward_evaluation_count: options.evaluations ?? 9,
      stress_test_available: 1,
      stress_test_cost_multiplier: 1.5,
      quality_gate_passed: 1,
      quality_gate_failure_count: 0,
      test_net_return_proxy: .01,
      test_sharpe_proxy: 1.2,
      test_directional_hit_rate: .55,
      test_balanced_accuracy: .54,
      test_roc_auc_ovr_macro: .6,
      test_max_drawdown_proxy: -.02,
      stress_test_net_return_proxy: .005,
      ...(options.metrics ?? {})
    }
  };
}

test('publishes the persisted algorithm so comparisons never rely on bundle-name guessing', () => {
  const result = buildUnifiedTrainingProgress({
    runs: modelTypes.map((modelType, index) =>
      run(
        'algorithm-bundle',
        modelType,
        new Date(Date.UTC(2026, 0, 1, 0, 0, index)).toISOString(),
        { algorithm: 'lightgbm' }
      )
    ),
    generatedAt: '2026-01-02T00:00:00Z'
  });

  assert.equal(result.points[0]?.algorithm, 'lightgbm');
  assert.deepEqual(
    result.points[0]?.heads.map((head) => head.algorithm),
    ['lightgbm', 'lightgbm', 'lightgbm']
  );
});

function bundleRuns(bundleId: string, finishedAt: string): Record<string, unknown>[] {
  return modelTypes.map((modelType, index) =>
    run(
      bundleId,
      modelType,
      new Date(new Date(finishedAt).getTime() + index).toISOString()
    )
  );
}

function versions(
  bundleId: string,
  periodEndByModel: Partial<Record<typeof modelTypes[number], string>>
): Record<string, unknown>[] {
  return modelTypes.flatMap((modelType) => {
    const periodEnd = periodEndByModel[modelType];
    if (!periodEnd) return [];
    return [{
      bundleId,
      modelType,
      modelVersion: `${bundleId}-${modelType}-version`,
      datasetVersion: `${bundleId}-${modelType}-dataset`,
      createdAt: periodEnd,
      trainingPeriod: { start: '2026-01-01T00:00:00Z', end: periodEnd }
    }];
  });
}

test('groups Unified heads by bundle, sorts chronologically, and keeps the newest bounded points', () => {
  const result = buildUnifiedTrainingProgress({
    runs: [
      ...bundleRuns('bundle-latest', '2026-01-03T00:00:00Z'),
      ...bundleRuns('bundle-oldest', '2026-01-01T00:00:00Z'),
      ...bundleRuns('bundle-middle', '2026-01-02T00:00:00Z')
    ],
    limit: 2,
    generatedAt: '2026-01-04T00:00:00Z'
  });

  assert.deepEqual(result.points.map((point) => point.bundleId), ['bundle-middle', 'bundle-latest']);
  assert.deepEqual(result.points.map((point) => point.cumulative.bundleOrdinal), [2, 3]);
  assert.equal(result.summary.totalBundles, 3);
  assert.equal(result.summary.returnedBundles, 2);
});

test('keeps incomplete persisted attempts as explicit partial bundles', () => {
  const result = buildUnifiedTrainingProgress({
    runs: [
      run('partial-bundle', 'unified_market_15m', '2026-01-01T00:00:00Z'),
      run('partial-bundle', 'unified_market_30m', '2026-01-01T00:00:01Z')
    ],
    generatedAt: '2026-01-02T00:00:00Z'
  });

  assert.equal(result.summary.completeBundles, 0);
  assert.equal(result.summary.partialBundles, 1);
  assert.equal(result.points[0]?.complete, false);
  assert.equal(result.points[0]?.status, 'partial');
  assert.deepEqual(result.points[0]?.missingHorizons, [5]);
});

test('computes global cumulative evaluation, head-sample, stress, and distinct dataset-version counts', () => {
  const first = bundleRuns('bundle-a', '2026-01-01T00:00:00Z');
  const second = bundleRuns('bundle-b', '2026-01-02T00:00:00Z');
  const firstFiveMinuteVersion = asParameters(first[0]).datasetVersion;
  asParameters(second[0]).datasetVersion = firstFiveMinuteVersion;

  const result = buildUnifiedTrainingProgress({
    runs: [...second, ...first],
    generatedAt: '2026-01-03T00:00:00Z'
  });
  const latest = result.points.at(-1);

  assert.deepEqual(latest?.thisRun, {
    walkForwardEvaluations: 27,
    validationHeadSamples: 300,
    holdoutHeadSamples: 150,
    stressScenarios: 3,
    newDatasetVersions: 2
  });
  assert.deepEqual(latest?.cumulative, {
    bundleOrdinal: 2,
    walkForwardEvaluations: 54,
    validationHeadSamples: 600,
    holdoutHeadSamples: 300,
    stressScenarios: 6,
    distinctDatasetVersions: 5
  });
  assert.equal(result.summary.cumulative.distinctDatasetVersions, 5);
});

test('publishes an explicit overlapping-window and independent-evidence disclaimer', () => {
  const result = buildUnifiedTrainingProgress({
    runs: [],
    generatedAt: '2026-01-01T00:00:00Z'
  });

  assert.equal(result.policy.overlappingTestWindowsMayRepeatSamples, true);
  assert.equal(result.policy.cumulativeHeadSamplesAreIndependentEvidence, false);
  assert.equal(result.policy.distinctDatasetVersionsAreIndependentSamples, false);
  assert.equal(result.policy.prequentialShadowUsesOnlyMaturedPredictions, true);
  assert.equal(result.policy.prequentialShadowLabelContract, 'close_to_close_directional_feedback_v1');
  assert.equal(result.policy.prequentialShadowMatchesTrainingFirstPassageContract, false);
  assert.equal(result.policy.prequentialShadowCanApprove, false);
});

test('reports market-window advancement relative to the previous period of the same heads', () => {
  const firstRuns = bundleRuns('bundle-a', '2026-01-01T00:00:00Z');
  const secondRuns = bundleRuns('bundle-b', '2026-01-02T00:00:00Z');
  const thirdRuns = bundleRuns('bundle-c', '2026-01-03T00:00:00Z');
  const common = Object.fromEntries(modelTypes.map((modelType) => [modelType, '2026-01-01T12:00:00Z']));
  const advanced = {
    ...common,
    unified_market_5m: '2026-01-01T12:05:00Z'
  };
  const result = buildUnifiedTrainingProgress({
    runs: [...thirdRuns, ...firstRuns, ...secondRuns],
    versions: [
      ...versions('bundle-a', common),
      ...versions('bundle-b', common),
      ...versions('bundle-c', advanced)
    ],
    generatedAt: '2026-01-04T00:00:00Z'
  });

  assert.equal(result.points[0]?.evidence.marketWindowAdvanced, null);
  assert.equal(result.points[1]?.evidence.marketWindowAdvanced, false);
  assert.equal(result.points[1]?.evidence.comparableHeadCount, 3);
  assert.equal(result.points[2]?.evidence.marketWindowAdvanced, true);
  assert.equal(result.points[2]?.evidence.advancedHeadCount, 1);
});

test('returns an honest unavailable prequential shadow record when no predictions matured', () => {
  const result = buildUnifiedTrainingProgress({
    runs: bundleRuns('bundle-a', '2026-01-01T00:00:00Z'),
    generatedAt: '2026-01-02T00:00:00Z'
  });
  const shadow = result.points[0]?.prequentialShadow;

  assert.equal(shadow?.available, false);
  assert.equal(shadow?.maturedPredictions, 0);
  assert.equal(shadow?.coverage, null);
  assert.equal(shadow?.activeHitRate, null);
  assert.equal(shadow?.cumulativeMaturedPredictions, 0);
});

test('aggregates matured shadow feedback and keeps its cumulative count chronological', () => {
  const result = buildUnifiedTrainingProgress({
    runs: [
      ...bundleRuns('bundle-a', '2026-01-01T00:00:00Z'),
      ...bundleRuns('bundle-b', '2026-01-02T00:00:00Z')
    ],
    shadowRows: [
      {
        _id: { bundleId: 'bundle-a', modelType: 'unified_market_5m' },
        totalPredictions: 5,
        maturedPredictions: 4,
        excludedPredictions: 0,
        activePredictions: 2,
        correctPredictions: 3,
        activeCorrectPredictions: 1,
        confidenceSum: 2.8,
        netDirectionalReturn: .01,
        firstPredictionAt: '2026-01-01T01:00:00Z',
        lastLabeledAt: '2026-01-01T02:00:00Z'
      },
      {
        _id: { bundleId: 'bundle-b', modelType: 'unified_market_5m' },
        totalPredictions: 3,
        maturedPredictions: 2,
        excludedPredictions: 1,
        activePredictions: 2,
        correctPredictions: 1,
        activeCorrectPredictions: 1,
        confidenceSum: 1.4,
        netDirectionalReturn: -.002
      }
    ],
    generatedAt: '2026-01-03T00:00:00Z'
  });

  assert.equal(result.points[0]?.prequentialShadow.coverage, .5);
  assert.equal(result.points[0]?.prequentialShadow.hitRate, .75);
  assert.equal(result.points[0]?.prequentialShadow.cumulativeMaturedPredictions, 4);
  assert.equal(result.points[1]?.prequentialShadow.pendingPredictions, 0);
  assert.equal(result.points[1]?.prequentialShadow.cumulativeMaturedPredictions, 6);
  assert.equal(result.summary.cumulative.maturedShadowPredictions, 6);
});

test('sanitizes non-finite metrics instead of leaking invalid JSON values', () => {
  const dirty = run(
    'bundle-dirty',
    'unified_market_5m',
    '2026-01-01T00:00:00Z',
    {
      evaluations: Number.POSITIVE_INFINITY,
      validationSamples: Number.NaN,
      metrics: {
        test_net_return_proxy: Number.NaN,
        test_sharpe_proxy: Number.POSITIVE_INFINITY,
        test_max_drawdown_proxy: Number.NEGATIVE_INFINITY
      }
    }
  );
  const result = buildUnifiedTrainingProgress({
    runs: [dirty],
    shadowRows: [{
      _id: { bundleId: 'bundle-dirty' },
      maturedPredictions: 1,
      netDirectionalReturn: Number.POSITIVE_INFINITY
    }],
    generatedAt: 'invalid-date'
  });
  const head = result.points[0]?.heads[0];

  assert.equal(head?.tests.walkForwardEvaluations, null);
  assert.equal(head?.samples.validation, null);
  assert.equal(head?.quality.testNetReturn, null);
  assert.equal(head?.quality.testSharpe, null);
  assert.equal(head?.quality.testMaxDrawdown, null);
  assert.equal(result.points[0]?.prequentialShadow.netDirectionalReturn, 0);
  assert.doesNotMatch(JSON.stringify(result), /NaN|Infinity/);
});

function asParameters(value: Record<string, unknown>): Record<string, unknown> {
  return value.parameters as Record<string, unknown>;
}

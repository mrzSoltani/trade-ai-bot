import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import {
  readStagedUnifiedTrainingDataset,
  readUnifiedTrainingAttemptCheckpoint,
  stageUnifiedTrainingDataset,
  unifiedAverageUniquenessWeights,
  unifiedBoundedRecencyMultipliers,
  unifiedFastProfitSampleWeights,
  IMPULSE_LABEL_CONTRACT_VERSION,
  unifiedDatasetRequestTimeoutMs,
  isUnifiedDatasetBuildTimeout,
  isUnifiedDatasetTransportFailure,
  unifiedDatasetFingerprint,
  unifiedDeferredRemainingHeads,
  unifiedAttemptCheckpointEligible,
  unifiedTrainingAttemptFingerprint,
  unifiedTrainingCheckpointMatches,
  unifiedTrainingConfigFingerprint,
  unifiedTrainingRetryDelayMs,
  writeUnifiedTrainingAttemptCheckpoint,
  UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES,
  UNIFIED_MARKET_FEATURE_COUNT,
  UNIFIED_STATE_VERSION,
  type UnifiedFetchedMarketDataset,
  type UnifiedTrainingAttemptCheckpoint,
  type UnifiedTrainingDatasetLineage
} from '../src/unified-market-training';

const v7FeatureNames = [
  ...Array.from(
    { length: UNIFIED_MARKET_FEATURE_COUNT - UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES.length },
    (_, index) => `feature_${index}`
  ),
  ...UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES
];

const v7Features = (symbol: 'EURUSD' | 'GBPUSD'): number[] => {
  const symbolIndex = symbol === 'EURUSD' ? 0 : 1;
  return [
    ...Array(UNIFIED_MARKET_FEATURE_COUNT - UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES.length).fill(0),
    ...Array.from({ length: 6 }, (_, index) => index === symbolIndex ? 1 : 0),
    1, 0, 0, 0
  ];
};

test('overlapping label events receive normalized per-symbol uniqueness weights', () => {
  const oneSymbol = Array.from({ length: 10 }, (_, index) => ({
    timestamp: new Date(Date.UTC(2026, 7, 1, 0, index)).toISOString(),
    symbol: 'EURUSD'
  }));
  const weights = unifiedAverageUniquenessWeights(oneSymbol, 5);
  assert.equal(weights.length, oneSymbol.length);
  assert.ok(weights.every((value) => Number.isFinite(value) && value > 0));
  assert.ok(Math.abs(weights.reduce((sum, value) => sum + value, 0) / weights.length - 1) < 1e-12);
  assert.ok(weights[0]! > weights[4]!, 'boundary event should be more unique than the fully overlapped center');

  const twoSymbols = oneSymbol.flatMap((row) => [
    row,
    { ...row, symbol: 'GBPUSD' }
  ]);
  const twoSymbolWeights = unifiedAverageUniquenessWeights(twoSymbols, 5);
  assert.deepEqual(
    twoSymbolWeights.filter((_, index) => index % 2 === 0),
    weights,
    'concurrency must never leak across instruments'
  );
  assert.deepEqual(
    unifiedAverageUniquenessWeights(oneSymbol, 1),
    Array(10).fill(1)
  );
});

test('five-minute fit weights gradually favor aligned tier and speed evidence', () => {
  const rows = [1, 3, 5].map((barsTo2R, index) => ({
    timestamp: `2026-08-01T00:0${index}:00.000Z`,
    symbol: `TEST${index}`,
    label: 1 as const,
    impulseDefinitionVersion: IMPULSE_LABEL_CONTRACT_VERSION,
    impulseLabel: 1 as const,
    impulseDirection: 1 as const,
    impulseStrength: 3 as const,
    impulseTargetRiskReward: 2 as const,
    impulseBarsTo1R: 1,
    impulseBarsTo1p5R: 2,
    impulseBarsTo2R: barsTo2R
  }));
  const mismatch = {
    ...rows[0]!,
    timestamp: '2026-08-01T00:03:00.000Z',
    symbol: 'TEST3',
    impulseDirection: -1 as const
  };
  const weights = unifiedFastProfitSampleWeights([...rows, mismatch], 5);
  assert.ok(weights[0]! > weights[1]!);
  assert.ok(weights[1]! > weights[2]!);
  assert.ok(weights[2]! > weights[3]!);
  assert.ok(weights.every((value) => Number.isFinite(value) && value > 0));
  assert.ok(Math.abs(weights.reduce((sum, value) => sum + value, 0)
    / weights.length - 1) < 1e-12);
  assert.deepEqual(
    unifiedFastProfitSampleWeights(rows, 15),
    [1, 1, 1]
  );
});

test('fit recency is gradual, symbol-local and never erases historical replay', () => {
  const rows = [
    { timestamp: '2026-04-01T00:00:00.000Z', symbol: 'EURUSD' },
    { timestamp: '2026-05-01T00:00:00.000Z', symbol: 'EURUSD' },
    { timestamp: '2026-06-01T00:00:00.000Z', symbol: 'EURUSD' },
    { timestamp: '2025-01-01T00:00:00.000Z', symbol: 'GBPUSD' }
  ];
  const weights = unifiedBoundedRecencyMultipliers(rows, 30, .85, 1.25);
  assert.ok(weights[0]! < weights[1]!);
  assert.ok(weights[1]! < weights[2]!);
  assert.equal(weights[2], 1.25);
  assert.equal(
    weights[3],
    1.25,
    'a symbol is aged only against its own available history'
  );
  assert.ok(weights.every((value) => value >= .85 && value <= 1.25));

  const oneSymbol = rows.slice(0, 3).map((row) => ({ ...row, label: 0 as const }));
  const fit = unifiedFastProfitSampleWeights(oneSymbol, 15);
  assert.ok(fit[0]! < fit[1]! && fit[1]! < fit[2]!);
  assert.ok(Math.abs(fit.reduce((sum, value) => sum + value, 0) / fit.length - 1) < 1e-12);
});

const lineage = (
  overrides: Partial<UnifiedTrainingDatasetLineage> = {}
): UnifiedTrainingDatasetLineage => ({
  horizonMinutes: 5,
  datasetVersion: 'unified-market-v7-content-a',
  manifestId: 'manifest-a',
  featureSetVersion: UNIFIED_STATE_VERSION,
  costModelVersion: 'cost-v1',
  labelContractVersion: 'label-v3',
  featureNames: v7FeatureNames,
  rowCount: 12_000,
  periodStart: '2026-01-01T00:00:00.000Z',
  periodEnd: '2026-07-01T00:00:00.000Z',
  executionPlan: {
    targetR: 2,
    costs: { commission: 0.1, spread: 0.2 }
  },
  ...overrides
});

test('dataset fingerprint is canonical and changes with semantic lineage', () => {
  const config = 'config-a';
  const first = unifiedDatasetFingerprint(lineage(), config);
  const reordered = unifiedDatasetFingerprint(lineage({
    executionPlan: {
      costs: { spread: 0.2, commission: 0.1 },
      targetR: 2
    }
  }), config);
  assert.equal(first, reordered);
  assert.notEqual(
    first,
    unifiedDatasetFingerprint(lineage({ manifestId: 'manifest-b' }), config)
  );
  assert.notEqual(
    first,
    unifiedDatasetFingerprint(lineage({ rowCount: 12_001 }), config)
  );
  assert.notEqual(
    first,
    unifiedDatasetFingerprint(lineage(), 'config-b')
  );
});

test('training config fingerprint tracks quality settings but not schedule', () => {
  const keys = [
    'MODEL_MIN_TEST_ROC_AUC',
    'UNIFIED_MARKET_TRAINING_INTERVAL_SECONDS',
    'UNIFIED_MARKET_TRAINING_ALGORITHM',
    'UNIFIED_FIT_RECENCY_HALF_LIFE_DAYS'
  ] as const;
  const previous = Object.fromEntries(keys.map((key) => [key, process.env[key]]));
  try {
    delete process.env.MODEL_MIN_TEST_ROC_AUC;
    delete process.env.UNIFIED_MARKET_TRAINING_INTERVAL_SECONDS;
    delete process.env.UNIFIED_FIT_RECENCY_HALF_LIFE_DAYS;
    process.env.UNIFIED_MARKET_TRAINING_ALGORITHM = 'lightgbm';
    const baseline = unifiedTrainingConfigFingerprint(2_000, 30_000);

    process.env.MODEL_MIN_TEST_ROC_AUC = '0.55';
    assert.equal(
      unifiedTrainingConfigFingerprint(2_000, 30_000),
      baseline,
      'an explicitly configured default must have the same identity'
    );
    process.env.UNIFIED_MARKET_TRAINING_INTERVAL_SECONDS = '1800';
    assert.equal(
      unifiedTrainingConfigFingerprint(2_000, 30_000),
      baseline,
      'scheduler cadence does not change the fit or evaluation contract'
    );

    process.env.MODEL_MIN_TEST_ROC_AUC = '0.56';
    assert.notEqual(
      unifiedTrainingConfigFingerprint(2_000, 30_000),
      baseline
    );
    process.env.MODEL_MIN_TEST_ROC_AUC = '0.55';
    process.env.UNIFIED_MARKET_TRAINING_ALGORITHM = 'random_forest';
    assert.notEqual(
      unifiedTrainingConfigFingerprint(2_000, 30_000),
      baseline
    );
    process.env.UNIFIED_MARKET_TRAINING_ALGORITHM = 'lightgbm';
    process.env.UNIFIED_FIT_RECENCY_HALF_LIFE_DAYS = '21';
    assert.notEqual(
      unifiedTrainingConfigFingerprint(2_000, 30_000),
      baseline,
      'fit-only recency semantics must invalidate a stale checkpoint'
    );
  } finally {
    for (const key of keys) {
      const value = previous[key];
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
});

test('bundle attempt identity is horizon-order independent and exact', () => {
  const ordered = [
    { trainingSymbol: 'EURUSD', horizonMinutes: 5, fingerprint: 'five' },
    { trainingSymbol: 'EURUSD', horizonMinutes: 15, fingerprint: 'fifteen' },
    { trainingSymbol: 'EURUSD', horizonMinutes: 30, fingerprint: 'thirty' }
  ];
  const first = unifiedTrainingAttemptFingerprint(ordered, 'config-a');
  assert.equal(
    first,
    unifiedTrainingAttemptFingerprint([...ordered].reverse(), 'config-a')
  );
  assert.notEqual(
    first,
    unifiedTrainingAttemptFingerprint(
      ordered.map((item) => item.horizonMinutes === 15
        ? { ...item, fingerprint: 'changed' }
        : item),
      'config-a'
    )
  );
  assert.notEqual(
    first,
    unifiedTrainingAttemptFingerprint(
      ordered.map((item) => ({ ...item, trainingSymbol: 'GBPUSD' })),
      'config-a'
    )
  );
});

test('trainer resource deferral covers every later symbol and cannot checkpoint', () => {
  const prepared = [
    { trainingSymbol: 'EURUSD', horizonMinutes: 5 as const, samples: 500 },
    { trainingSymbol: 'EURUSD', horizonMinutes: 15 as const, samples: 500 },
    { trainingSymbol: 'EURUSD', horizonMinutes: 30 as const, samples: 500 },
    { trainingSymbol: 'GBPUSD', horizonMinutes: 5 as const, samples: 500 },
    { trainingSymbol: 'GBPUSD', horizonMinutes: 15 as const, samples: 500 },
    { trainingSymbol: 'GBPUSD', horizonMinutes: 30 as const, samples: 500 }
  ];
  const remaining = unifiedDeferredRemainingHeads(
    prepared,
    1,
    'TRAINING_DEFERRED:MODEL_RESOURCE_GUARD'
  );
  assert.deepEqual(
    remaining.map((item) => `${item.trainingSymbol}:${item.horizonMinutes}`),
    ['EURUSD:30', 'GBPUSD:5', 'GBPUSD:15', 'GBPUSD:30']
  );
  const results = [
    { trainingSymbol: 'EURUSD', horizonMinutes: 5, status: 'trained' },
    { trainingSymbol: 'EURUSD', horizonMinutes: 15, status: 'skipped', detail: 'TRAINING_DEFERRED:MODEL_RESOURCE_GUARD' },
    ...remaining
  ];
  assert.equal(
    unifiedAttemptCheckpointEligible('fingerprint', results, prepared.length),
    false
  );
  assert.equal(
    unifiedAttemptCheckpointEligible(
      'fingerprint',
      prepared.map((item) => ({ ...item, status: 'rejected' })),
      prepared.length
    ),
    true
  );
  assert.equal(
    unifiedAttemptCheckpointEligible(
      'fingerprint',
      prepared.map((item, index) => ({
        ...item,
        status: index === 0 ? 'failed' : 'rejected',
        detail: index === 0 ? 'UNIFIED_TRAINING_HTTP_422' : undefined
      })),
      prepared.length
    ),
    false,
    'a technical head failure must remain retryable even when evidence is unchanged'
  );
});

test('large head matrices are staged behind a lightweight descriptor and round-trip exactly', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'unified-spool-'));
  const dataset: UnifiedFetchedMarketDataset = {
    datasetVersion: 'dataset-a',
    manifestId: 'manifest-a',
    featureSetVersion: UNIFIED_STATE_VERSION,
    costModelVersion: 'cost-v1',
    labelContractVersion: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
    featureNames: v7FeatureNames,
    marketStructureFeatureNames: [],
    rows: [
      {
        timestamp: '2026-08-01T00:00:00.000Z',
        symbol: 'EURUSD',
        price: 1.1,
        features: v7Features('EURUSD'),
        label: 1,
        returnValue: 0.003,
        longReturn: 0.003,
        shortReturn: -0.003,
        transactionCost: 0.0001,
        impulseLabel: 1,
        impulseDirection: 1,
        impulseBarsToTarget: 2,
        impulseBarsTo1R: 1,
        impulseBarsTo1p5R: 2,
        impulseBarsTo2R: 2,
        impulseTargetRPerBar: 1,
        impulseTargetRiskReward: 2,
        impulseTier: 'exceptional',
        impulseStrength: 3,
        fastProfitBucket: 'immediate_1_2',
        impulseMaxFavorableMove5mPrice: 2,
        impulseMaxAdverseMove5mPrice: .25,
        impulseMaxFavorableMove5mR: 2,
        impulseMaxAdverseMove5mR: .25,
        xauSixDollarLabel: null,
        xauSixDollarDirection: null,
        xauSixDollarBarsToTarget: null,
        xauSixDollarThresholdPrice: null,
        impulseMaturityAt: '2026-08-01T00:05:00.000Z',
        impulseDefinitionVersion: 'impulse-v1'
      },
      {
        timestamp: '2026-08-01T00:01:00.000Z',
        symbol: 'GBPUSD',
        price: 1.2,
        features: v7Features('GBPUSD'),
        label: 0,
        returnValue: 0,
        longReturn: -0.001,
        shortReturn: 0.001,
        transactionCost: 0.0001,
        impulseLabel: 0,
        impulseDirection: 0,
        impulseBarsToTarget: null,
        impulseBarsTo1R: null,
        impulseBarsTo1p5R: null,
        impulseBarsTo2R: null,
        impulseTargetRPerBar: null,
        impulseTargetRiskReward: 0,
        impulseTier: 'quiet',
        impulseStrength: 0,
        fastProfitBucket: 'no_fast_profit',
        impulseMaxFavorableMove5mPrice: .4,
        impulseMaxAdverseMove5mPrice: .5,
        impulseMaxFavorableMove5mR: .4,
        impulseMaxAdverseMove5mR: .5,
        xauSixDollarLabel: null,
        xauSixDollarDirection: null,
        xauSixDollarBarsToTarget: null,
        xauSixDollarThresholdPrice: null,
        impulseMaturityAt: '2026-08-01T00:06:00.000Z',
        impulseDefinitionVersion: 'impulse-v1'
      }
    ],
    metadata: {
      executionPlan: { minimumRiskReward: 2, maxHorizonMinutes: 5 }
    }
  };
  try {
    await assert.rejects(
      stageUnifiedTrainingDataset(
        dataset,
        5,
        'config-a',
        directory
      ),
      /UNIFIED_TRAINING_SYMBOL_REQUIRED/
    );
    dataset.rows[1]!.symbol = 'EURUSD';
    dataset.rows[1]!.features = v7Features('EURUSD');
    const staged = await stageUnifiedTrainingDataset(
      dataset,
      5,
      'config-a',
      directory
    );
    assert.equal(staged.samples, 2);
    assert.deepEqual(staged.classDistribution, { sell: 0, flat: 1, buy: 1 });
    assert.equal(Object.hasOwn(staged, 'rows'), false);
    assert.equal(Object.hasOwn(staged, 'dataset'), false);
    assert.equal(
      staged.fingerprint,
      unifiedDatasetFingerprint({
        trainingSymbol: 'EURUSD',
        horizonMinutes: 5,
        datasetVersion: dataset.datasetVersion,
        manifestId: dataset.manifestId,
        featureSetVersion: dataset.featureSetVersion,
        costModelVersion: dataset.costModelVersion,
        labelContractVersion: dataset.labelContractVersion,
        featureNames: dataset.featureNames,
        rowCount: dataset.rows.length,
        periodStart: dataset.rows[0]!.timestamp,
        periodEnd: dataset.rows[1]!.timestamp,
        executionPlan: dataset.metadata.executionPlan as Record<string, unknown>
      }, 'config-a')
    );
    assert.deepEqual(
      await readStagedUnifiedTrainingDataset(staged.spoolPath),
      dataset
    );
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('failed training retry delay grows exponentially and remains bounded', () => {
  const base = 15 * 60_000;
  const maximum = 2 * 60 * 60_000;
  assert.equal(unifiedTrainingRetryDelayMs(base, 1, maximum), base);
  assert.equal(unifiedTrainingRetryDelayMs(base, 2, maximum), base * 2);
  assert.equal(unifiedTrainingRetryDelayMs(base, 3, maximum), base * 4);
  assert.equal(unifiedTrainingRetryDelayMs(base, 4, maximum), maximum);
  assert.equal(unifiedTrainingRetryDelayMs(base, 20, maximum), maximum);
});

test('large unified dataset requests have a bounded long-running timeout', () => {
  assert.equal(unifiedDatasetRequestTimeoutMs({}), 600_000);
  assert.equal(unifiedDatasetRequestTimeoutMs({ UNIFIED_MARKET_DATASET_TIMEOUT_SECONDS: '60' }), 180_000);
  assert.equal(unifiedDatasetRequestTimeoutMs({ UNIFIED_MARKET_DATASET_TIMEOUT_SECONDS: '900' }), 900_000);
  assert.equal(unifiedDatasetRequestTimeoutMs({ UNIFIED_MARKET_DATASET_TIMEOUT_SECONDS: '9999' }), 1_800_000);
});

test('only transport timeout errors defer the remaining unified dataset heads', () => {
  const timeout = new Error('The operation was aborted due to timeout');
  timeout.name = 'TimeoutError';
  assert.equal(isUnifiedDatasetBuildTimeout(timeout), true);
  const nestedHeadersTimeout = new Error('UNIFIED_DATASET_TRANSPORT', {
    cause: Object.assign(new Error('Headers Timeout Error'), {
      code: 'UND_ERR_HEADERS_TIMEOUT'
    })
  });
  assert.equal(isUnifiedDatasetBuildTimeout(nestedHeadersTimeout), true);
  assert.equal(isUnifiedDatasetTransportFailure(
    new Error('UNIFIED_DATASET_TRANSPORT:fetch failed')
  ), true);
  assert.equal(isUnifiedDatasetBuildTimeout(new Error('TRAINING_INTERNAL_ERROR')), false);
  assert.equal(isUnifiedDatasetTransportFailure(
    new Error('TRAINING_INTERNAL_ERROR')
  ), false);
  assert.equal(isUnifiedDatasetBuildTimeout('timeout'), false);
});

test('attempt checkpoint persists atomically and only exact identity matches', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'unified-attempt-'));
  const target = join(directory, 'checkpoint.json');
  const previousPath = process.env.UNIFIED_MARKET_CHECKPOINT_PATH;
  const checkpoint: UnifiedTrainingAttemptCheckpoint = {
    schemaVersion: 'unified-market-attempt-checkpoint-v2',
    attemptFingerprint: 'attempt-a',
    configFingerprint: 'config-a',
    datasets: { '5': 'five', '15': 'fifteen', '30': 'thirty' },
    bundleId: 'unified-20260801-example',
    attemptedAt: '2026-08-01T12:00:00.000Z',
    outcome: 'rejected',
    headStatuses: { '5': 'rejected', '15': 'rejected', '30': 'rejected' }
  };
  try {
    process.env.UNIFIED_MARKET_CHECKPOINT_PATH = target;
    await writeUnifiedTrainingAttemptCheckpoint(checkpoint);
    const restored = await readUnifiedTrainingAttemptCheckpoint();
    assert.deepEqual(restored, checkpoint);
    assert.equal(
      unifiedTrainingCheckpointMatches(restored, 'attempt-a', 'config-a'),
      true
    );
    assert.equal(
      unifiedTrainingCheckpointMatches(restored, 'attempt-b', 'config-a'),
      false
    );
    assert.equal(
      unifiedTrainingCheckpointMatches(restored, 'attempt-a', 'config-b'),
      false
    );

    await writeFile(target, '{"schemaVersion":"wrong"}', 'utf8');
    assert.equal(await readUnifiedTrainingAttemptCheckpoint(), null);
  } finally {
    if (previousPath === undefined) {
      delete process.env.UNIFIED_MARKET_CHECKPOINT_PATH;
    } else {
      process.env.UNIFIED_MARKET_CHECKPOINT_PATH = previousPath;
    }
    await rm(directory, { recursive: true, force: true });
  }
});

import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import {
  rlDatasetFailureDisposition,
  buildUnifiedRlTrainingContract,
  inspectUnifiedRlFit,
  prioritizeUnifiedRlSymbols,
  readUnifiedRlCycleCheckpoint,
  selectUnifiedRlTrainingSymbol,
  unifiedRlFitFingerprints,
  unifiedRlDemoTargetAction,
  unifiedRlDemoOutcomeClass,
  unifiedRlDemoSampleWeights,
  unifiedRlDatasetLineage,
  unifiedRlExitAwareDemoReward,
  unifiedRlTrainingConfigFingerprint,
  unifiedRlTemporalEpisodes,
  writeUnifiedRlCycleCheckpoint,
  type MatureUnifiedExperience,
  type UnifiedRlCycleCheckpoint,
  type UnifiedRlTrainingDataset
} from '../src/rl-training';
import {
  fetchUnifiedMarketDataset,
  UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES,
  UNIFIED_MARKET_FEATURE_COUNT,
  UNIFIED_STATE_VERSION
} from '../src/unified-market-training';
import { unifiedRlFeatureSetHash } from '../src/unified-rl-critic';

const v7FeatureNames = [
  ...Array.from(
    { length: UNIFIED_MARKET_FEATURE_COUNT - UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES.length },
    (_, index) => `feature_${index}`
  ),
  ...UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES
];
const eurusdV7Features = [
  ...Array(UNIFIED_MARKET_FEATURE_COUNT - UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES.length).fill(0),
  1, 0, 0, 0, 0, 0,
  1, 0, 0, 0
];

test('RL dataset transport timeout is deferred before any fit starts', () => {
  assert.deepEqual(
    rlDatasetFailureDisposition(
      new Error('UNIFIED_DATASET_TRANSPORT:LONG_HTTP_TOTAL_TIMEOUT')
    ),
    {
      deferred: true,
      detail: 'UNIFIED_RL_DATASET_BUILD_DEFERRED:TIMEOUT'
    }
  );
  assert.deepEqual(
    rlDatasetFailureDisposition(new Error('RL_RESPONSE_INVALID')),
    { deferred: false, detail: 'RL_RESPONSE_INVALID' }
  );
});

const dataset = (): UnifiedRlTrainingDataset => ({
  datasetVersion: 'unified-market-dataset-v1',
  manifestId: 'manifest-v1',
  featureSetVersion: 'unified-market-v7',
  costModelVersion: 'spread_plus_max_25pct_spread_3pct_risk_v1',
  labelContractVersion: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
  featureNames: ['feature_a', 'feature_b'],
  marketStructureFeatureNames: [],
  rows: [],
  metadata: {}
});

test('RL scheduler prioritizes mature XAU replay once, then fairly covers untouched symbols', () => {
  const symbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'XAUUSD'];
  const replay = Array.from({ length: 36 }, () => ({ symbol: 'XAUUSD' }));
  assert.deepEqual(prioritizeUnifiedRlSymbols(symbols, replay), [
    'XAUUSD', 'EURUSD', 'GBPUSD', 'USDJPY'
  ]);
  assert.equal(selectUnifiedRlTrainingSymbol(symbols, replay, null), 'XAUUSD');
  assert.equal(selectUnifiedRlTrainingSymbol(symbols, replay, {
    schemaVersion: 'unified-rl-cycle-checkpoint-v2',
    attemptedAtBySymbol: { XAUUSD: '2026-08-03T12:00:00.000Z' },
    fitBySymbol: {},
    updatedAt: '2026-08-03T12:00:00.000Z'
  }), 'EURUSD');
  assert.equal(selectUnifiedRlTrainingSymbol(symbols, replay, {
    schemaVersion: 'unified-rl-cycle-checkpoint-v2',
    attemptedAtBySymbol: {
      XAUUSD: '2026-08-03T12:00:00.000Z',
      EURUSD: '2026-08-03T13:00:00.000Z',
      GBPUSD: '2026-08-03T14:00:00.000Z',
      USDJPY: '2026-08-03T15:00:00.000Z'
    },
    fitBySymbol: {},
    updatedAt: '2026-08-03T15:00:00.000Z'
  }), 'XAUUSD');
});

test('Unified RL training contract binds exact shared state/action/reward and dataset lineage', () => {
  const value = dataset();
  const contract = buildUnifiedRlTrainingContract(value, 'eurusd');
  assert.deepEqual(contract, {
    policy_contract_version: 'unified-rl-entry-policy-v1',
    state_version: 'unified-market-v7',
    label_contract_version: value.labelContractVersion,
    cost_model_version: value.costModelVersion,
    action_contract_version: 'target-position-5-v1',
    reward_contract_version: 'net-return-dd-turnover-v1',
    temporal_episode_contract_version: 'source-window-and-exact-m1-contiguity-v1',
    feature_set_hash: unifiedRlFeatureSetHash(value.featureNames),
    dataset_lineage: unifiedRlDatasetLineage(value, 'EURUSD')
  });
  assert.notEqual(
    unifiedRlDatasetLineage(value, 'EURUSD'),
    unifiedRlDatasetLineage(value, 'GBPUSD')
  );
});

test('RL temporal episodes never bridge sampled history windows or timestamp gaps', () => {
  const rows = [
    { timestamp: '2026-01-01T00:00:00.000Z', symbol: 'EURUSD', sourceWindowId: 'old' },
    { timestamp: '2026-01-01T00:01:00.000Z', symbol: 'EURUSD', sourceWindowId: 'old' },
    { timestamp: '2026-06-01T00:00:00.000Z', symbol: 'EURUSD', sourceWindowId: 'recent' },
    { timestamp: '2026-06-01T00:01:00.000Z', symbol: 'EURUSD', sourceWindowId: 'recent' },
    { timestamp: '2026-06-01T00:03:00.000Z', symbol: 'EURUSD', sourceWindowId: 'recent' }
  ];
  const episodes = unifiedRlTemporalEpisodes(rows);
  assert.deepEqual(episodes.nextIsContiguous, [true, false, true, false, false]);
  assert.equal(episodes.continuousTransitions, 2);
  assert.equal(episodes.brokenTransitions, 2);
  assert.equal(new Set(episodes.episodeIds).size, 3);
});

test('mature Demo exit path keeps a correct entry separate from an exit failure', () => {
  const experience = {
    rewardReturn: .001,
    entryPrice: 1.1,
    stopLoss: 1.099,
    rMultiple: 1,
    maxAdverseR: -.5,
    maxFavorableR: 1.5,
    peakToExitGivebackR: 5,
    barsHeld: 30,
    executedAction: 1 as const,
    labelDirection: 1 as const
  };
  const reward = unifiedRlExitAwareDemoReward(experience);
  assert.equal(reward.exitOutcomeAvailable, true);
  assert.equal(reward.riskReturnPerR, .001);
  assert.ok(reward.givebackPenaltyReturn > reward.baseReward);
  assert.ok(reward.holdingTimePenaltyReturn > 0);
  assert.equal(reward.fastProfitBonusReturn, 0);
  assert.ok(reward.shapedReward < 0);
  assert.equal(unifiedRlDemoTargetAction(experience, reward), 1);
  assert.equal(
    unifiedRlDemoOutcomeClass(experience, reward),
    'entry_correct_exit_failure'
  );

  const missingPath = unifiedRlExitAwareDemoReward({
    rewardReturn: .001,
    entryPrice: 1.1,
    stopLoss: undefined,
    rMultiple: undefined,
    maxAdverseR: undefined,
    peakToExitGivebackR: undefined
  });
  assert.equal(missingPath.exitOutcomeAvailable, false);
  assert.equal(missingPath.shapedReward, .001);

  const fastProfit = unifiedRlExitAwareDemoReward({
    rewardReturn: .002,
    entryPrice: 1.1,
    stopLoss: 1.099,
    rMultiple: 1,
    maxAdverseR: -.05,
    maxFavorableR: 1,
    peakToExitGivebackR: 0,
    barsHeld: 3
  });
  assert.ok(fastProfit.fastProfitBonusReturn > 0);
  assert.equal(fastProfit.holdingTimePenaltyReturn, 0);
  assert.ok(fastProfit.shapedReward > fastProfit.baseReward - fastProfit.adversePenaltyReturn);
});

test('slow negative Demo evidence teaches flat and never strengthens its old direction', () => {
  const slow = {
    rewardReturn: -.0005,
    entryPrice: 1.1,
    stopLoss: 1.099,
    rMultiple: -.5,
    maxAdverseR: -.6,
    maxFavorableR: .2,
    peakToExitGivebackR: 0,
    barsHeld: 12,
    executedAction: 1 as const,
    labelDirection: 1 as const
  };
  const fast = {
    rewardReturn: .001,
    entryPrice: 1.1,
    stopLoss: 1.099,
    rMultiple: 1,
    maxAdverseR: -.1,
    maxFavorableR: 1,
    peakToExitGivebackR: 0,
    barsHeld: 3,
    executedAction: 1 as const,
    labelDirection: 1 as const
  };
  const slowReward = unifiedRlExitAwareDemoReward(slow);
  const fastReward = unifiedRlExitAwareDemoReward(fast);
  assert.equal(unifiedRlDemoOutcomeClass(slow, slowReward), 'slow_no_opportunity');
  assert.equal(unifiedRlDemoTargetAction(slow, slowReward), 3);
  assert.equal(unifiedRlDemoOutcomeClass(fast, fastReward), 'fast_profitable');
  assert.equal(unifiedRlDemoTargetAction(fast, fastReward), 1);
  const weights = unifiedRlDemoSampleWeights([
    { experience: slow, reward: slowReward },
    { experience: fast, reward: fastReward }
  ]);
  assert.ok(weights.every((value) => value >= .5 && value <= 1.5));
  assert.ok(Math.abs(weights.reduce((sum, value) => sum + value, 0) / 2 - 1) < 1e-12);
});

const fingerprintDataset = (
  symbol: string,
  timestamps = [
    '2026-08-07T20:00:00.000Z',
    '2026-08-07T20:01:00.000Z'
  ]
): UnifiedRlTrainingDataset => ({
  ...dataset(),
  rows: timestamps.map((timestamp, index) => ({
    timestamp,
    symbol,
    sourceWindowId: `${symbol}:recent:0`,
    sourceWindowTemporalRole: 'recent_regime' as const,
    price: 1.1 + index * .0001,
    features: [.1 + index, .2 + index],
    label: 1 as const,
    returnValue: .001,
    longReturn: .001,
    shortReturn: -.001,
    transactionCost: .0001,
    impulseLabel: null,
    impulseDirection: null,
    impulseBarsToTarget: null,
    impulseBarsTo1R: null,
    impulseBarsTo1p5R: null,
    impulseBarsTo2R: null,
    impulseTargetRPerBar: null,
    impulseTargetRiskReward: null,
    impulseTier: null,
    impulseStrength: null,
    fastProfitBucket: null,
    impulseMaxFavorableMove5mPrice: null,
    impulseMaxAdverseMove5mPrice: null,
    impulseMaxFavorableMove5mR: null,
    impulseMaxAdverseMove5mR: null,
    xauSixDollarLabel: null,
    xauSixDollarDirection: null,
    xauSixDollarBarsToTarget: null,
    xauSixDollarThresholdPrice: null,
    impulseMaturityAt: null,
    impulseDefinitionVersion: null
  }))
});

const matureReplay = (
  symbol: string,
  signalId = `${symbol}-signal-1`
): MatureUnifiedExperience => ({
  signalId,
  strategy: 'unified_candidate',
  modelVersion: 'unified-test-v1',
  symbol,
  timeframe: 'M1',
  timestamp: '2026-08-07T20:00:00.000Z',
  decisionTimestamp: '2026-08-07T20:00:00.000Z',
  stateTimestamp: '2026-08-07T20:00:00.000Z',
  labelAvailableAt: '2026-08-07T20:05:00.000Z',
  maturedAt: '2026-08-07T20:05:00.000Z',
  closedAt: '2026-08-07T20:04:00.000Z',
  featureNames: ['feature_a', 'feature_b'],
  features: [.1, .2],
  rawPrediction: 1,
  executedAction: 1,
  probabilities: { '-1': .1, '0': .2, '1': .7 },
  confidence: .7,
  entryPrice: 1.1,
  exitPrice: 1.101,
  rewardReturn: .0008,
  estimatedCostReturn: .0001,
  actualCostReturn: .0001,
  labelDirection: 1,
  stopLoss: 1.099,
  takeProfit: 1.102,
  barsHeld: 4,
  maxFavorableR: 1.2,
  maxAdverseR: -.2,
  peakToExitGivebackR: .2,
  rMultiple: .8
});

const fittedCheckpoint = (
  symbol: string,
  fingerprints: ReturnType<typeof unifiedRlFitFingerprints>,
  fittedAt = '2026-08-07T21:00:00.000Z'
): UnifiedRlCycleCheckpoint => ({
  schemaVersion: 'unified-rl-cycle-checkpoint-v2',
  attemptedAtBySymbol: { [symbol]: fittedAt },
  fitBySymbol: {
    [symbol]: {
      ...fingerprints,
      checkedAt: fittedAt,
      fittedAt,
      outcome: 'rejected',
      samples: 2,
      eligibleReplaySamples: 0,
      policyVersion: `${symbol}-policy-v1`
    }
  },
  updatedAt: fittedAt
});

test('unchanged weekend RL inputs skip fit and advance durable fairness', () => {
  const value = fingerprintDataset('EURUSD');
  const env = { CODE_COMMIT: 'test-revision' } as NodeJS.ProcessEnv;
  const fingerprints = unifiedRlFitFingerprints(value, 'EURUSD', [], env);
  const checkpoint = fittedCheckpoint('EURUSD', fingerprints);
  const inspection = inspectUnifiedRlFit(
    checkpoint,
    'EURUSD',
    fingerprints,
    value.rows.length,
    0,
    '2026-08-08T12:00:00.000Z'
  );
  assert.equal(inspection.action, 'skip_unchanged');
  assert.equal(inspection.reason, 'RL_FIT_INPUTS_UNCHANGED');

  const afterCheck: UnifiedRlCycleCheckpoint = {
    ...checkpoint,
    attemptedAtBySymbol: {
      EURUSD: inspection.checkedAt,
      GBPUSD: '2026-08-07T22:00:00.000Z'
    },
    updatedAt: inspection.checkedAt
  };
  assert.equal(
    selectUnifiedRlTrainingSymbol(['EURUSD', 'GBPUSD'], [], afterCheck),
    'GBPUSD'
  );
});

test('a new matured M1 bar or eligible Demo replay causes a fresh RL fit', () => {
  const env = { CODE_COMMIT: 'test-revision' } as NodeJS.ProcessEnv;
  const original = fingerprintDataset('EURUSD');
  const baseline = unifiedRlFitFingerprints(original, 'EURUSD', [], env);
  const checkpoint = fittedCheckpoint('EURUSD', baseline);
  const withNewBar = fingerprintDataset('EURUSD', [
    '2026-08-07T20:00:00.000Z',
    '2026-08-07T20:01:00.000Z',
    '2026-08-07T20:02:00.000Z'
  ]);
  const barInspection = inspectUnifiedRlFit(
    checkpoint,
    'EURUSD',
    unifiedRlFitFingerprints(withNewBar, 'EURUSD', [], env),
    withNewBar.rows.length,
    0
  );
  assert.equal(barInspection.action, 'fit');
  assert.equal(barInspection.reason, 'DATASET_CHANGED');

  const replayInspection = inspectUnifiedRlFit(
    checkpoint,
    'EURUSD',
    unifiedRlFitFingerprints(
      original,
      'EURUSD',
      [matureReplay('EURUSD')],
      env
    ),
    original.rows.length,
    1
  );
  assert.equal(replayInspection.action, 'fit');
  assert.equal(replayInspection.reason, 'ELIGIBLE_MATURE_REPLAY_CHANGED');
});

test('an RL training configuration change invalidates only the matching fit', () => {
  const value = fingerprintDataset('EURUSD');
  const oldEnv = {
    CODE_COMMIT: 'test-revision',
    RL_TRAINING_STEPS: '10000'
  } as NodeJS.ProcessEnv;
  const newEnv = {
    ...oldEnv,
    RL_TRAINING_STEPS: '20000'
  } as NodeJS.ProcessEnv;
  assert.notEqual(
    unifiedRlTrainingConfigFingerprint(oldEnv),
    unifiedRlTrainingConfigFingerprint(newEnv)
  );
  const checkpoint = fittedCheckpoint(
    'EURUSD',
    unifiedRlFitFingerprints(value, 'EURUSD', [], oldEnv)
  );
  const inspection = inspectUnifiedRlFit(
    checkpoint,
    'EURUSD',
    unifiedRlFitFingerprints(value, 'EURUSD', [], newEnv),
    value.rows.length,
    0
  );
  assert.equal(inspection.action, 'fit');
  assert.equal(inspection.reason, 'TRAINING_CONFIG_CHANGED');
});

test('RL fingerprints and fit checkpoints are isolated per symbol', () => {
  const env = { CODE_COMMIT: 'test-revision' } as NodeJS.ProcessEnv;
  const eur = fingerprintDataset('EURUSD');
  const gbp = fingerprintDataset('GBPUSD');
  const eurFingerprints = unifiedRlFitFingerprints(eur, 'EURUSD', [], env);
  const gbpFingerprints = unifiedRlFitFingerprints(gbp, 'GBPUSD', [], env);
  assert.notEqual(eurFingerprints.attemptFingerprint, gbpFingerprints.attemptFingerprint);
  const checkpoint = fittedCheckpoint('EURUSD', eurFingerprints);
  const inspection = inspectUnifiedRlFit(
    checkpoint,
    'GBPUSD',
    gbpFingerprints,
    gbp.rows.length,
    0
  );
  assert.equal(inspection.action, 'fit');
  assert.equal(inspection.reason, 'SYMBOL_NEVER_FITTED');
});

test('missing or corrupt durable RL checkpoint fails safe to a fresh fit', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'unified-rl-checkpoint-'));
  const path = join(directory, 'cycle.json');
  try {
    assert.equal(await readUnifiedRlCycleCheckpoint(path), null);
    await writeFile(path, '{not-json', 'utf8');
    assert.equal(await readUnifiedRlCycleCheckpoint(path), null);
    await writeFile(path, JSON.stringify({
      schemaVersion: 'unified-rl-cycle-checkpoint-v1',
      attemptedAtBySymbol: { EURUSD: '2026-08-07T21:00:00.000Z' },
      updatedAt: '2026-08-07T21:00:00.000Z'
    }), 'utf8');
    const migrated = await readUnifiedRlCycleCheckpoint(path);
    assert.equal(migrated?.schemaVersion, 'unified-rl-cycle-checkpoint-v2');
    assert.deepEqual(migrated?.fitBySymbol, {});
    await writeFile(path, '{not-json', 'utf8');
    const value = fingerprintDataset('EURUSD');
    const fingerprints = unifiedRlFitFingerprints(
      value,
      'EURUSD',
      [],
      { CODE_COMMIT: 'test-revision' } as NodeJS.ProcessEnv
    );
    const durable = fittedCheckpoint('EURUSD', fingerprints);
    await writeUnifiedRlCycleCheckpoint(durable, path);
    assert.deepEqual(await readUnifiedRlCycleCheckpoint(path), durable);
    await writeFile(path, '{not-json', 'utf8');
    const inspection = inspectUnifiedRlFit(
      await readUnifiedRlCycleCheckpoint(path),
      'EURUSD',
      fingerprints,
      value.rows.length,
      0
    );
    assert.equal(inspection.action, 'fit');
    assert.equal(inspection.reason, 'CHECKPOINT_MISSING_OR_INVALID');
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('Unified dataset fetch is symbol-scoped and retains executable prices for RL', async () => {
  let requestedUrl = '';
  let receivedSecret = '';
  const server = createServer((request, response) => {
    requestedUrl = String(request.url);
    receivedSecret = String(request.headers['x-internal-secret'] ?? '');
    response.setHeader('content-type', 'application/json');
    response.end(JSON.stringify({
      success: true,
      data: {
        datasetVersion: 'dataset',
        manifest: {
          manifestId: 'manifest',
          stateVersion: UNIFIED_STATE_VERSION,
          featureSetVersion: UNIFIED_STATE_VERSION,
          costModelVersion: 'spread_plus_max_25pct_spread_3pct_risk_v1',
          labelContractVersion: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3'
          , symbols: ['EURUSD']
        },
        featureNames: v7FeatureNames,
        rows: [{
          timestamp: '2026-08-03T12:00:00.000Z',
          symbol: 'EURUSD',
          sourceWindowId: 'EURUSD:history-window:0:offset:0',
          sourceWindowTemporalRole: 'recent_regime',
          price: 1.12345,
          features: eurusdV7Features,
          labelDirection: 1,
          executionReturn: .001,
          executionLongReturn: .001,
          executionShortReturn: -.001,
          transactionCost: .0001
        }],
        metadata: {}
      }
    }));
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  assert.ok(address && typeof address === 'object');
  const previousApiUrl = process.env.API_URL;
  const previousSecret = process.env.API_INTERNAL_SECRET;
  try {
    process.env.API_URL = `http://127.0.0.1:${address.port}`;
    process.env.API_INTERNAL_SECRET = 'test-internal-secret';
    const result = await fetchUnifiedMarketDataset(5, 500, 'eurusd');
    const parsed = new URL(requestedUrl, process.env.API_URL);
    assert.equal(parsed.searchParams.get('symbol'), 'EURUSD');
    assert.equal(parsed.searchParams.get('horizonMinutes'), '5');
    assert.equal(receivedSecret, 'test-internal-secret');
    assert.equal(result.rows.length, 1);
    assert.equal(result.rows[0]?.symbol, 'EURUSD');
    assert.equal(result.rows[0]?.sourceWindowId, 'EURUSD:history-window:0:offset:0');
    assert.equal(result.rows[0]?.price, 1.12345);
  } finally {
    if (previousApiUrl === undefined) delete process.env.API_URL;
    else process.env.API_URL = previousApiUrl;
    if (previousSecret === undefined) delete process.env.API_INTERNAL_SECRET;
    else process.env.API_INTERNAL_SECRET = previousSecret;
    await new Promise<void>((resolve, reject) => server.close((error) => {
      if (error) reject(error);
      else resolve();
    }));
  }
});

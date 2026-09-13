import assert from 'node:assert/strict';
import test from 'node:test';
import {
  cleanCompactStatusMetrics,
  cleanPromotionGate,
  selectLatestUnifiedBundle,
  selectRankedUnifiedCandidateChampion,
  selectServingUnifiedCandidateBundle
} from '../src/models/model-registry.module';
import {
  UNIFIED_MARKET_FEATURE_NAMES,
  UNIFIED_MARKET_STATE_VERSION
} from '../src/research/multi-timeframe-state';

test('compact v7 status preserves hard promotion evidence and sanitizes reasons', () => {
  const metrics = cleanCompactStatusMetrics({
    quality_gate_passed: 0,
    quality_gate_failure_count: 7,
    validation_oos_net_return_proxy: -.02,
    validation_oos_profit_factor_proxy: .7,
    promotion_scope_evidence_available: 1,
    selection_trial_ledger_complete: 0,
    selection_bias_gate_passed: 0,
    feature_stability_evidence_available: 1,
    private_training_counter: 999
  });
  assert.equal(metrics.quality_gate_passed, 0);
  assert.equal(metrics.validation_oos_profit_factor_proxy, .7);
  assert.equal(metrics.promotion_scope_evidence_available, 1);
  assert.equal(metrics.selection_trial_ledger_complete, 0);
  assert.equal(metrics.feature_stability_evidence_available, 1);
  assert.equal('private_training_counter' in metrics, false);

  const gate = cleanPromotionGate({
    contractVersion: 'unified-hard-promotion-v1',
    passed: false,
    reasons: ['SELECTION_TRIAL_LEDGER_REQUIRED', 'unsafe reason with spaces'],
    requireHardPromotionEvidence: true,
    accuracyOrAucCanGrantPromotion: false
  });
  assert.deepEqual(gate.reasons, ['SELECTION_TRIAL_LEDGER_REQUIRED']);
  assert.equal(gate.passed, false);
  assert.equal(gate.requireHardPromotionEvidence, true);
  assert.equal(gate.accuracyOrAucCanGrantPromotion, false);
});

const head = (
  modelType: string,
  bundleId: string,
  createdAt: string,
  status = 'trained',
  trainingSymbol = 'EURUSD'
) => ({ modelType, bundleId, createdAt, status, trainingSymbol, modelVersion: `${bundleId}-${trainingSymbol}-${modelType}` });
const rankedHead = (
  horizon: 5 | 15 | 30,
  bundleId: string,
  createdAt: string,
  metrics: { stress: number; test: number; sharpe: number },
  overrides: Record<string, unknown> = {}
) => ({
  ...head(`unified_market_${horizon}m`, bundleId, createdAt, 'rejected'),
  algorithm: 'lightgbm',
  stateVersion: UNIFIED_MARKET_STATE_VERSION,
  featureSet: [...UNIFIED_MARKET_FEATURE_NAMES],
  labelContract: {
    version: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
    costModel: 'spread_plus_max_25pct_spread_3pct_risk_v1',
    stopAtrMultiplier: .75,
    minimumRiskReward: 2,
    targetAtrMultiplier: 1.5,
    instrumentIdentityContract: { trainingSymbol: 'EURUSD' }
  },
  validationMetrics: {
    test_net_return_proxy: metrics.test,
    test_sharpe_proxy: metrics.sharpe
  },
  backtestMetrics: { stress_test_net_return_proxy: metrics.stress },
  ...overrides
});

test('registry selects the newest complete unified bundle, not mixed latest heads', () => {
  const versions = [
    head('unified_market_5m', 'new-incomplete', '2026-07-22T12:03:00Z'),
    head('unified_market_5m', 'old-complete', '2026-07-22T11:01:00Z'),
    head('unified_market_15m', 'old-complete', '2026-07-22T11:02:00Z'),
    head('unified_market_30m', 'old-complete', '2026-07-22T11:03:00Z'),
    head('unified_market_5m', 'new-complete', '2026-07-22T12:01:00Z'),
    head('unified_market_15m', 'new-complete', '2026-07-22T12:02:00Z'),
    head('unified_market_30m', 'new-complete', '2026-07-22T12:04:00Z')
  ];
  const selected = selectLatestUnifiedBundle(versions, ['trained']);
  assert.equal(selected?.bundleId, 'new-complete');
  assert.deepEqual(selected?.heads.map((item) => item.modelType), ['unified_market_5m', 'unified_market_15m', 'unified_market_30m']);
});

test('registry ignores rejected or legacy heads when selecting a bundle', () => {
  const selected = selectLatestUnifiedBundle([
    head('unified_market_5m', 'x', '2026-07-22T12:00:00Z', 'rejected'),
    head('unified_market_15m', 'x', '2026-07-22T12:00:01Z'),
    head('unified_market_30m', 'x', '2026-07-22T12:00:02Z')
  ], ['trained']);
  assert.equal(selected, null);
});

test('registry can select one complete mixed trained/rejected bundle for candidate shadow only', () => {
  const selected = selectLatestUnifiedBundle([
    head('unified_market_5m', 'candidate-complete', '2026-07-22T12:00:00Z', 'rejected'),
    head('unified_market_15m', 'candidate-complete', '2026-07-22T12:00:01Z', 'trained'),
    head('unified_market_30m', 'candidate-complete', '2026-07-22T12:00:02Z', 'rejected'),
    head('unified_market_5m', 'candidate-incomplete', '2026-07-22T13:00:00Z', 'rejected')
  ], ['trained', 'rejected']);
  assert.equal(selected?.bundleId, 'candidate-complete');
  assert.deepEqual(selected?.heads.map((item) => item.status), ['rejected', 'trained', 'rejected']);
});

test('registry rejects legacy pooled or mixed-symbol heads and selects exact symbol bundles', () => {
  const pooled = [5, 15, 30].map((horizon, index) => ({
    ...head(`unified_market_${horizon}m`, 'legacy-pooled', `2026-07-22T10:0${index}:00Z`),
    trainingSymbol: undefined
  }));
  const mixed = [
    head('unified_market_5m', 'mixed', '2026-07-22T11:00:00Z', 'trained', 'EURUSD'),
    head('unified_market_15m', 'mixed', '2026-07-22T11:01:00Z', 'trained', 'GBPUSD'),
    head('unified_market_30m', 'mixed', '2026-07-22T11:02:00Z', 'trained', 'EURUSD')
  ];
  const gbp = [5, 15, 30].map((horizon, index) =>
    head(`unified_market_${horizon}m`, 'same-id', `2026-07-22T12:0${index}:00Z`, 'trained', 'GBPUSD'));
  const eur = [5, 15, 30].map((horizon, index) =>
    head(`unified_market_${horizon}m`, 'same-id', `2026-07-22T13:0${index}:00Z`, 'trained', 'EURUSD'));
  const versions = [...pooled, ...mixed, ...gbp, ...eur];
  assert.equal(selectLatestUnifiedBundle([...pooled, ...mixed], ['trained']), null);
  assert.equal(selectLatestUnifiedBundle(versions, ['trained'], 'GBPUSD')?.trainingSymbol, 'GBPUSD');
  assert.equal(selectLatestUnifiedBundle(versions, ['trained'], 'EURUSD')?.trainingSymbol, 'EURUSD');
  assert.ok(selectLatestUnifiedBundle(versions, ['trained'], 'GBPUSD')?.heads.every(
    (item) => item.trainingSymbol === 'GBPUSD'
  ));
});

test('serving status selects LightGBM and keeps a newer TCN in research shadow', () => {
  const versions = [
    ...[5, 15, 30].map((horizon, index) => ({
      ...head(
        `unified_market_${horizon}m`,
        'lightgbm-serving',
        `2026-07-22T12:0${index}:00Z`,
        'rejected'
      ),
      algorithm: 'lightgbm',
      architecture: 'shared_state_multi_horizon_gbdt_v4'
    })),
    ...[5, 15, 30].map((horizon, index) => ({
      ...head(
        `unified_market_${horizon}m`,
        'newer-tcn-research',
        `2026-07-22T13:0${index}:00Z`,
        'rejected'
      ),
      algorithm: 'temporal_cnn',
      architecture: 'causal_tcn_v1',
      inputContract: { kind: 'causal_sequence' }
    }))
  ];

  const selected = selectServingUnifiedCandidateBundle(
    versions,
    'lightgbm',
    ['trained', 'rejected']
  );
  assert.equal(selected?.bundleId, 'lightgbm-serving');
  assert.ok(selected?.heads.every((item) => item.algorithm === 'lightgbm'));
});

test('ranked candidate champion keeps a stronger older OOS bundle over a newer flat bundle', () => {
  const olderBetter = [5, 15, 30].map((horizon, index) => rankedHead(
    horizon as 5 | 15 | 30,
    'older-better',
    `2026-07-22T12:0${index}:00Z`,
    { stress: .003 - index * .0002, test: .006 - index * .0002, sharpe: 1.1 - index * .1 }
  ));
  const newerFlat = [5, 15, 30].map((horizon, index) => rankedHead(
    horizon as 5 | 15 | 30,
    'newer-flat',
    `2026-07-22T13:0${index}:00Z`,
    { stress: 0, test: 0, sharpe: 0 }
  ));

  const selected = selectRankedUnifiedCandidateChampion([...newerFlat, ...olderBetter]);

  assert.equal(selected?.bundleId, 'older-better');
  assert.ok(selected?.heads.every((item) => item.status === 'rejected'));
  assert.equal(selected?.score.worstStressNetReturn, .0026);
});

test('newest-approved semantics remain chronological and independent of candidate ranking', () => {
  const approved = [
    ...[5, 15, 30].map((horizon, index) => head(`unified_market_${horizon}m`, 'older-approved', `2026-07-22T12:0${index}:00Z`, 'approved')),
    ...[5, 15, 30].map((horizon, index) => head(`unified_market_${horizon}m`, 'newer-approved', `2026-07-22T13:0${index}:00Z`, 'approved'))
  ];
  assert.equal(selectLatestUnifiedBundle(approved, ['approved'])?.bundleId, 'newer-approved');
});

test('ranked champion excludes incomplete and serving-contract-incompatible bundles', () => {
  const compatible = [5, 15, 30].map((horizon, index) => rankedHead(
    horizon as 5 | 15 | 30,
    'compatible',
    `2026-07-22T11:0${index}:00Z`,
    { stress: .001, test: .002, sharpe: .5 }
  ));
  const incomplete = [5, 15].map((horizon, index) => rankedHead(
    horizon as 5 | 15,
    'incomplete',
    `2026-07-22T14:0${index}:00Z`,
    { stress: .2, test: .2, sharpe: 10 }
  ));
  const incompatible = [5, 15, 30].map((horizon, index) => rankedHead(
    horizon as 5 | 15 | 30,
    'incompatible-state',
    `2026-07-22T15:0${index}:00Z`,
    { stress: .3, test: .3, sharpe: 12 },
    { stateVersion: index === 2 ? 'unified-market-v5' : UNIFIED_MARKET_STATE_VERSION }
  ));

  const selected = selectRankedUnifiedCandidateChampion([
    ...incomplete,
    ...incompatible,
    ...compatible
  ]);

  assert.equal(selected?.bundleId, 'compatible');
});

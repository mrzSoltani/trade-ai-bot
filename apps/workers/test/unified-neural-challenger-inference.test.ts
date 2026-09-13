import assert from 'node:assert/strict';
import test from 'node:test';
import {
  tabmStateAvailabilityStatus,
  neuralBundleReady,
  prepareLatestNeuralState
} from '../src/unified-neural-challenger-inference';

const bundle = {
  bundleId: 'tabm-bundle-12345678',
  trainingSymbol: 'EURUSD',
  candidateShadow: true,
  executionEligible: false,
  requestedAlgorithm: 'tabm',
  heads: [5, 15, 30].map((horizon) => ({
    trainingSymbol: 'EURUSD',
    modelVersion: `tabm-${horizon}m`,
    modelType: `unified_market_${horizon}m`,
    algorithm: 'tabm',
    architecture: 'neural_tabm_v1',
    bundleId: 'tabm-bundle-12345678',
    status: 'rejected',
    researchOnly: true,
    executionEligible: false,
    stateVersion: 'unified-market-v7',
    featureSetVersion: 'unified-market-v7',
    labelContract: {
      version: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
      fillPolicy: 'next_m1_open_after_decision_v1',
      costModel: 'spread_plus_max_25pct_spread_3pct_risk_v1',
      horizonMinutes: horizon,
      minimumRiskReward: 2
    }
  }))
};

test('stale or unavailable TabM state waits without reporting model failure', () => {
  assert.equal(tabmStateAvailabilityStatus(new Error('TABM_STATE_STALE')), 'waiting');
  assert.equal(
    tabmStateAvailabilityStatus(new Error('TABM_POINT_IN_TIME_STATE_UNAVAILABLE')),
    'waiting'
  );
  assert.equal(tabmStateAvailabilityStatus(new Error('TABM_ARTIFACT_INVALID')), 'failed');
});

test('TabM shadow accepts only a coherent non-executable three-head bundle', () => {
  assert.equal(neuralBundleReady(bundle, 'EURUSD'), true);
  assert.equal(neuralBundleReady(bundle, 'GBPUSD'), false);
  assert.equal(neuralBundleReady({ ...bundle, executionEligible: true }), false);
  assert.equal(neuralBundleReady({ ...bundle, heads: bundle.heads.slice(0, 2) }), false);
  assert.equal(neuralBundleReady({
    ...bundle,
    heads: bundle.heads.map((head, index) => index === 0
      ? { ...head, researchOnly: false }
      : head)
  }), false);
  assert.equal(neuralBundleReady({
    ...bundle,
    heads: bundle.heads.map((head, index) => index === 0
      ? {
          ...head,
          labelContract: { ...head.labelContract, costModel: 'legacy-cost' }
        }
      : head)
  }), false);
  assert.equal(neuralBundleReady({
    ...bundle,
    heads: bundle.heads.map((head, index) => index === 0
      ? { ...head, algorithm: 'lightgbm' }
      : head)
  }), false);
});

test('TabM state selection is symbol-local, finite and point-in-time versioned', () => {
  const state = prepareLatestNeuralState([
    {
      symbol: 'EURUSD',
      timestamp: '2026-08-07T18:00:00.000Z',
      stateVersion: 'unified-market-v7',
      features: [1, 2],
      price: 1.1,
      riskDistance: .001,
      targetDistance: .002,
      spreadPoints: 10,
      transactionCost: .0001
    },
    {
      symbol: 'EURUSD',
      timestamp: '2026-08-07T18:01:00.000Z',
      stateVersion: 'unified-market-v7',
      features: [3, 4],
      price: 1.2,
      riskDistance: .002,
      targetDistance: .004,
      spreadPoints: 12,
      transactionCost: .0002
    },
    {
      symbol: 'GBPUSD',
      timestamp: '2026-08-07T18:02:00.000Z',
      stateVersion: 'unified-market-v7',
      features: [9, 9],
      price: 1.3,
      riskDistance: .002
    }
  ], ['a', 'b'], 'EURUSD');
  assert.ok(state);
  assert.equal(state.timestamp, '2026-08-07T18:01:00.000Z');
  assert.deepEqual(state.features, [3, 4]);
  assert.equal(state.riskDistance, .002);
});

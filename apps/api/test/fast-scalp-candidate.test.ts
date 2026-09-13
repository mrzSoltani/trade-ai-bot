import test from 'node:test';
import assert from 'node:assert/strict';
import { selectFastScalpDemoCandidate } from '../src/models/fast-scalp-candidate';

const candidate = (overrides: Record<string, unknown> = {}): Record<string, unknown> => ({
  modelVersion: 'candidate-1',
  artifactPath: 'storage/models/candidate-1.joblib',
  featureSet: ['return_1'],
  status: 'rejected',
  validationMetrics: {
    validation_net_return_proxy: .002,
    test_net_return_proxy: .001,
    stress_test_available: 1,
    stress_test_net_return_proxy: .003,
    validation_max_drawdown_proxy: -.01,
    test_max_drawdown_proxy: -.008,
    test_active_trade_count: 30,
    test_directional_hit_rate: .55
  },
  ...overrides
});

const policy = { maxDrawdown: .03, minimumTestTrades: 20, minimumDirectionalHitRate: .4 };

test('selects the rejected candidate with the best worst-case cost-aware return', () => {
  const weaker = candidate({
    modelVersion: 'weaker',
    validationMetrics: { ...candidate().validationMetrics as object, validation_net_return_proxy: -.009 }
  });
  const better = candidate({ modelVersion: 'better' });
  assert.equal(selectFastScalpDemoCandidate([weaker, better], policy)?.modelVersion, 'better');
});

test('rejects candidates outside drawdown, activity or artifact constraints', () => {
  assert.equal(selectFastScalpDemoCandidate([candidate({ artifactPath: '' })], policy), null);
  assert.equal(selectFastScalpDemoCandidate([candidate({ validationMetrics: { ...candidate().validationMetrics as object, test_max_drawdown_proxy: -.05 } })], policy), null);
  assert.equal(selectFastScalpDemoCandidate([candidate({ validationMetrics: { ...candidate().validationMetrics as object, test_active_trade_count: 2 } })], policy), null);
});

test('never selects a rejected candidate with negative stress-adjusted return', () => {
  assert.equal(selectFastScalpDemoCandidate([candidate({ validationMetrics: { ...candidate().validationMetrics as object, test_net_return_proxy: -.001 } })], policy), null);
});

import assert from 'node:assert/strict';
import test from 'node:test';
import { detectOnlineRegimeTransition } from '../src/online-regime-transition';

const names = [
  'm1_return_1',
  'm1_realized_volatility',
  'm1_spread_pct',
  'm1_range_acceleration_1_5'
];
const rows = (shock = false): Array<{ timestamp: string; features: number[] }> =>
  Array.from({ length: 36 }, (_, index) => ({
    timestamp: new Date(Date.UTC(2026, 7, 5, 0, index)).toISOString(),
    features: index >= 24 && shock
      ? [.006 + (index % 2) * .001, .008, .003, 4]
      : [(index % 2 ? 1 : -1) * .0001, .001, .0002, 1]
  }));

test('causal transition detector remains stable on an unchanged distribution', () => {
  const evidence = detectOnlineRegimeTransition(rows(), names);
  assert.equal(evidence.status, 'observed');
  assert.equal(evidence.shadowOnly, true);
  assert.equal(evidence.level, 'stable');
  assert.ok(evidence.riskScore < .35);
});

test('causal transition detector surfaces a joint return, volatility and liquidity shock', () => {
  const evidence = detectOnlineRegimeTransition(rows(true), names);
  assert.equal(evidence.status, 'observed');
  assert.equal(evidence.level, 'high');
  assert.ok(evidence.directionalShiftZ > 3);
  assert.ok(evidence.volatilityRatio > 4);
  assert.ok(evidence.spreadRatio > 4);
});

test('transition detector fails explicit when history or its feature contract is absent', () => {
  assert.equal(detectOnlineRegimeTransition(rows().slice(0, 20), names).status, 'insufficient_history');
  assert.equal(detectOnlineRegimeTransition(rows(), ['m1_return_1']).status, 'feature_contract_missing');
});

import assert from 'node:assert/strict';
import test from 'node:test';
import { FAST_SCALP_FEATURE_NAMES, type FastFeatureRow } from '../src/fast-scalp-features';
import { mergeFastScalpDemoReplay } from '../src/fast-scalp-training';
import type { MatureDemoExperience } from '../src/demo-experience';
import { rlDemoDirectionalProbabilities } from '../src/rl-demo';

const features = (value: number): number[] => FAST_SCALP_FEATURE_NAMES.map(() => value);

test('demo replay replaces matching realized label and cost without duplicating rows', () => {
  const timestamp = '2026-07-21T10:00:00.000Z';
  const rows: FastFeatureRow[] = [{
    timestamp,
    decisionTimestamp: '2026-07-21T10:00:05.000Z',
    symbol: 'EURUSD',
    price: 1.1,
    atr: .001,
    spreadPoints: 10,
    features: features(0),
    labelDirection: 0,
    rawReturn: 0,
    estimatedTotalCostReturn: .0001,
    candle: { open: 1.1, high: 1.101, low: 1.099, close: 1.1005 }
  }];
  const experience: MatureDemoExperience = {
    signalId: 'signal-1',
    strategy: 'fast_scalp',
    modelVersion: 'model-1',
    symbol: 'eurusd',
    timeframe: 'M1',
    timestamp,
    featureNames: [...FAST_SCALP_FEATURE_NAMES],
    features: features(.5),
    rawPrediction: 0,
    executedAction: -1,
    entryPrice: 1.1,
    marketReturn: -.001,
    rewardReturn: .0008,
    actualCostReturn: .0002,
    labelDirection: -1
  };

  assert.equal(mergeFastScalpDemoReplay(rows, [experience]), 1);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].labelDirection, -1);
  assert.equal(rows[0].rawReturn, -.001);
  assert.equal(rows[0].estimatedTotalCostReturn, .0002);
  assert.deepEqual(rows[0].features, features(.5));
});

test('demo replay ignores incompatible feature contracts', () => {
  const rows: FastFeatureRow[] = [];
  assert.equal(mergeFastScalpDemoReplay(rows, [{
    signalId: 'signal-2',
    strategy: 'fast_scalp',
    modelVersion: 'model-1',
    symbol: 'EURUSD',
    timeframe: 'M1',
    timestamp: '2026-07-21T10:00:00.000Z',
    featureNames: ['wrong'],
    features: [1],
    rawPrediction: 1,
    executedAction: 1,
    entryPrice: 1.1,
    marketReturn: .001,
    labelDirection: 1
  }]), 0);
});

test('RL five-action policy probabilities are safely projected to down/flat/up', () => {
  const projected = rlDemoDirectionalProbabilities({ hold: .1, target_long: .4, target_short: .2, target_flat: .2, reduce_half: .1 }, 1);
  assert.ok(Math.abs(projected['-1'] - .2) < 1e-12);
  assert.ok(Math.abs(projected['0'] - .4) < 1e-12);
  assert.ok(Math.abs(projected['1'] - .4) < 1e-12);
  assert.deepEqual(rlDemoDirectionalProbabilities({}, 2), { '-1': 1, '0': 0, '1': 0 });
});

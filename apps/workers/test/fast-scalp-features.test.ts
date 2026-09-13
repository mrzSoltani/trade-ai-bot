import test from 'node:test';
import assert from 'node:assert/strict';
import { buildFastScalpFeature, buildFastScalpTrainingRows, FAST_SCALP_FEATURE_NAMES, type FastScalpSample } from '../src/fast-scalp-features';

function samples(count: number): FastScalpSample[] {
  const start = 1_700_000_000;
  return Array.from({ length: count }, (_, index) => {
    const price = 1.1 + (Math.sin(index / 7) * .0005) + (index * .000001);
    return {
      timestamp: start + (index * 60),
      candle: { open: price, high: price + .00025, low: price - .0002, close: price + (Math.cos(index / 5) * .0001), tickVolume: 100 + (index % 20), spread: 12 },
      opening: { available: true, firstMid: price, lastMid: price + .00002, highMid: price + .00004, lowMid: price - .00001, meanSpreadPrice: .00012, maxSpreadPrice: .00016, tickCount: 20, upTicks: 11, downTicks: 8 }
    };
  });
}

test('M1 feature vector has stable order and no target-candle OHLC leakage', () => {
  const original = samples(90);
  const altered = samples(90);
  altered[89].candle.high = 9;
  altered[89].candle.low = .1;
  altered[89].candle.close = 9;
  const first = buildFastScalpFeature(original, 89, 'EURUSD', 5);
  const second = buildFastScalpFeature(altered, 89, 'EURUSD', 5);
  assert.ok(first);
  assert.ok(second);
  assert.equal(first.features.length, FAST_SCALP_FEATURE_NAMES.length);
  assert.deepEqual(first.features, second.features);
});

test('training rows require contiguous M1 bars and label after observed cost', () => {
  const data = samples(100);
  data[70].timestamp = Number(data[69].timestamp) + 120;
  const rows = buildFastScalpTrainingRows(data, 'EURUSD', 5);
  assert.ok(rows.length > 0);
  assert.ok(rows.every((row) => row.labelDirection === -1 || row.labelDirection === 0 || row.labelDirection === 1));
  assert.ok(rows.every((row) => (row.estimatedTotalCostReturn ?? 0) >= 0));
});

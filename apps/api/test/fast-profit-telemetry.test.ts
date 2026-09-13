import assert from 'node:assert/strict';
import test from 'node:test';
import { buildFastProfitTelemetry, fastProfitSessionAt } from '../src/models/fast-profit-telemetry';

const prediction = (
  index: number,
  overrides: Record<string, unknown> = {}
): Record<string, unknown> => ({
  modelVersion: 'unified-5m-real-v1',
  modelType: 'unified_market_5m',
  symbol: index % 2 ? 'XAUUSD' : 'EURUSD',
  timestamp: new Date(Date.UTC(2026, index < 10 ? 5 : 6, 1 + Math.floor(index / 5), 6 + (index % 18), index)).toISOString(),
  prediction: index % 2 ? 1 : -1,
  probabilityUp: index % 2 ? .72 : .12,
  probabilityDown: index % 2 ? .12 : .68,
  metadata: { bundleId: 'bundle-real-v1', labelContractVersion: 'label-v3' },
  realizedOutcome: {
    status: 'labeled',
    labelContractVersion: 'label-v3',
    actualDirection: index % 3 === 0 ? -1 : 1,
    barrierOutcome: index % 4 === 0 ? 'long_stop' : 'long_target',
    labelEndIndex: index % 5,
    fastProfit: {
      label: index % 4 === 0 ? 0 : 1,
      direction: index % 3 === 0 ? -1 : 1,
      barsTo1R: index % 4 === 0 ? null : (index % 5) + 1,
      barsTo1p5R: null,
      barsTo2R: null,
      bucket: index % 4 === 0 ? 'no_fast_profit' : 'fast_3',
      maxFavorableMoveR: index % 4 === 0 ? .4 : 1.25,
      maxAdverseMoveR: .3
    }
  },
  ...overrides
});

test('fast-profit telemetry uses persisted five-bar labels without duplicating model cohorts', () => {
  const current = Array.from({ length: 24 }, (_, index) => prediction(index));
  const staleDuplicateExperiment = Array.from({ length: 80 }, (_, index) => prediction(index, {
    modelVersion: 'stale-model-with-more-rows',
    timestamp: new Date(Date.UTC(2025, 1, 1, 0, index)).toISOString()
  }));
  const view = buildFastProfitTelemetry([...current, ...staleDuplicateExperiment], [], new Date('2026-08-08T00:00:00.000Z'));

  assert.equal(view.source.modelVersion, 'unified-5m-real-v1');
  assert.equal(view.source.samples, 24);
  assert.equal(view.fastProfitCdf[4]?.cumulativeTargets, 18);
  assert.equal(view.fastProfitCdf[4]?.cumulativeRate, .75);
  assert.equal(view.cumulativeIncidence[4]?.stopCount, 6);
  assert.ok(view.thresholdCurve.length > 0);
  assert.ok(view.calibration.length > 0);
  assert.ok(view.sessionMonthHeatmap.length > 0);
  assert.equal(view.excursionVelocity.length, 24);
  assert.equal(view.availability.predictedVsRealizedTime?.available, false);
  assert.equal(view.availability.predictedVsRealizedTime?.reason, 'PREDICTED_TIME_TO_PROFIT_NOT_RECORDED');
});

test('canonical fast-profit inference metadata drives predicted-versus-realized and calibration', () => {
  const rows = Array.from({ length: 20 }, (_, index) => {
    const source = prediction(index) as Record<string, any>;
    source.metadata.fastProfitPrediction = {
      contractVersion: 'fast-profit-inference-v1',
      targetCdf1R: [.1, .2, .35, .5, .65],
      targetCdf1p5R: [.05, .1, .2, .3, .4],
      targetCdf2R: [.01, .05, .1, .15, .2],
      eventProbabilities: { targetBeforeStop: .65, stopBeforeTarget: .25, timeout: .1 },
      expectedBarsTo1R: 3.2,
      predictedBarsTo1R: 3,
      predictedFastDirection: 1,
      mfeR: 1.4,
      maeR: .25
    };
    return source;
  });
  const view = buildFastProfitTelemetry(rows, [], new Date('2026-08-08T00:00:00.000Z'));

  assert.equal(view.source.scoreSource, 'fast_profit_event_probability');
  assert.ok(Math.abs(Number(view.fastProfitCdf[4]?.predictedCumulativeRate) - .65) < 1e-12);
  assert.equal(view.fastProfitCdf[4]?.predictedSamples, 20);
  assert.equal(view.predictedVsRealizedTime.length, 15);
  assert.equal(view.availability.predictedVsRealizedTime?.available, true);
  assert.equal(view.excursionVelocity[0]?.predictedMfeR, 1.4);
  assert.equal(view.excursionVelocity[0]?.predictedMaeR, .25);
});

test('fold and seed stability is reduced to finite public metrics and missing evidence stays unavailable', () => {
  const view = buildFastProfitTelemetry([], [{
    runId: 'neural-run-1',
    modelType: 'unified_market_5m',
    algorithm: 'tabm',
    finishedAt: '2026-08-08T00:00:00.000Z',
    evaluation: {
      seed_results: [{ seed: 41, metrics: { validation_net_return_proxy: .01, validation_sharpe_proxy: 1.2 } }],
      fold_results: [{ fold: 0, metrics: { validation_net_return_proxy: -.02, validation_balanced_accuracy: .54 } }],
      fold_seed_results: [{ artifactPath: 'must-not-escape' }]
    }
  }], new Date('2026-08-08T00:00:00.000Z'));

  assert.equal(view.availability.fastProfitCdf?.available, false);
  assert.equal(view.fastProfitCdf.every((row) => row.cumulativeTargets === 0), true);
  assert.equal(view.stability.length, 2);
  assert.equal(view.stability[0]?.family, 'tabm');
  assert.equal(JSON.stringify(view).includes('artifactPath'), false);
  assert.equal(JSON.stringify(view).includes('must-not-escape'), false);
});

test('session boundaries exactly match the historical PIT census UTC contract', () => {
  const at = (hour: number, minute = 0): string =>
    `2026-08-08T${String(hour).padStart(2, '0')}:${String(minute).padStart(2, '0')}:00.000Z`;
  assert.equal(fastProfitSessionAt(at(6, 59)), 'asia');
  assert.equal(fastProfitSessionAt(at(7)), 'london');
  assert.equal(fastProfitSessionAt(at(11, 59)), 'london');
  assert.equal(fastProfitSessionAt(at(12)), 'london_new_york_overlap');
  assert.equal(fastProfitSessionAt(at(15, 59)), 'london_new_york_overlap');
  assert.equal(fastProfitSessionAt(at(16)), 'new_york');
  assert.equal(fastProfitSessionAt(at(20, 59)), 'new_york');
  assert.equal(fastProfitSessionAt(at(21)), 'off_hours');
});

import assert from 'node:assert/strict';
import test from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { FastProfitNeuralCharts } from '../components/fast-profit-neural-charts';
import {
  calibrationPoints,
  cumulativeIncidencePoints,
  excursionPoints,
  fastProfitCdfPoints,
  fastProfitSeriesSegments,
  heatmapCells,
  modelAgreementPoints,
  predictedTimePoints,
  stabilityPoints,
  thresholdPoints
} from '../lib/fast-profit-analytics';

const fastProfit: any = {
  source: {
    modelVersion: 'unified-5m-v1',
    samples: 40,
    activePredictionSamples: 25,
    scoreSource: 'fast_profit_event_probability',
    lastObservedAt: '2026-08-08T12:00:00.000Z'
  },
  availability: Object.fromEntries([
    'fastProfitCdf', 'cumulativeIncidence', 'predictedVsRealizedTime',
    'thresholdCurve', 'calibration', 'sessionMonthHeatmap', 'excursionVelocity', 'stability'
  ].map((key) => [key, { available: true, samples: 2, reason: null }])),
  fastProfitCdf: [
    { bar: 1, cumulativeTargets: 2, cumulativeRate: .05, predictedCumulativeRate: .06, predictedSamples: 30 },
    { bar: 5, cumulativeTargets: 16, cumulativeRate: .4, predictedCumulativeRate: .38, predictedSamples: 30 }
  ],
  cumulativeIncidence: [
    { bar: 1, targetCount: 2, stopCount: 3, targetRate: .05, stopRate: .075 },
    { bar: 5, targetCount: 16, stopCount: 18, targetRate: .4, stopRate: .45 }
  ],
  predictedVsRealizedTime: [{ timestamp: '2026-08-08T12:00:00.000Z', symbol: 'XAUUSD', predictedBars: 2, realizedBars: 3 }],
  thresholdCurve: [{ threshold: .6, selected: 20, coverage: .8, precision: .55, lift: 1.4 }],
  calibration: [{ binStart: .6, binEnd: .7, samples: 20, meanPredicted: .65, observedTargetRate: .55 }],
  sessionMonthHeatmap: [{ month: '2026-08', session: 'london', samples: 20, targets: 10, targetRate: .5 }],
  excursionVelocity: [{ timestamp: '2026-08-08T12:00:00.000Z', symbol: 'XAUUSD', maxFavorableR: 1.3, maxAdverseR: .2, barsTo1R: 2, profitVelocityRPerBar: .5, predictedMfeR: 1.2, predictedMaeR: .25 }],
  stability: [
    { runId: 'run-1', modelType: 'unified_market_5m', family: 'tabm', axis: 'seed', member: '41', netReturn: .01, sharpe: 1.2, balancedAccuracy: .53, activeTrades: 50 },
    { runId: 'run-1', modelType: 'unified_market_5m', family: 'tabm', axis: 'fold', member: '0', netReturn: -.01, sharpe: -.2, balancedAccuracy: .49, activeTrades: 30 }
  ]
};

test('fast-profit data builders preserve only finite recorded telemetry', () => {
  assert.equal(fastProfitCdfPoints(fastProfit).length, 2);
  assert.equal(cumulativeIncidencePoints(fastProfit)[1]?.values.stop, .45);
  assert.equal(predictedTimePoints(fastProfit)[0]?.values.realized, 3);
  assert.equal(thresholdPoints(fastProfit)[0]?.values.lift, 1.4);
  assert.equal(calibrationPoints(fastProfit)[0]?.values.observed, .55);
  assert.equal(heatmapCells(fastProfit)[0]?.samples, 20);
  assert.equal(excursionPoints(fastProfit)[0]?.values.velocity, .5);
  assert.equal(stabilityPoints(fastProfit, 'seed').length, 1);
  assert.equal(stabilityPoints(fastProfit, 'fold').length, 1);
});

test('agreement and uncertainty are derived only from recorded head probabilities', () => {
  const points = modelAgreementPoints({
    decisions: [{
      timestamp: '2026-08-08T12:00:00.000Z',
      symbol: 'XAUUSD',
      heads: [
        { prediction: 1, pUp: .8, pFlat: .1, pDown: .1 },
        { prediction: 1, pUp: .7, pFlat: .2, pDown: .1 },
        { prediction: -1, pUp: .2, pFlat: .2, pDown: .6 }
      ]
    }]
  });
  assert.equal(points[0]?.values.agreement, 2 / 3);
  assert.ok(Number(points[0]?.values.uncertainty) > 0);
  assert.deepEqual(modelAgreementPoints({ decisions: [{ timestamp: 'bad', heads: [] }] }), []);
});

test('line segments never join different symbols or model families', () => {
  const agreement = modelAgreementPoints({
    decisions: [
      { timestamp: '2026-08-08T12:00:00Z', symbol: 'EURUSD', heads: [{ prediction: 1, pUp: .8, pFlat: .1, pDown: .1 }] },
      { timestamp: '2026-08-08T12:01:00Z', symbol: 'XAUUSD', heads: [{ prediction: 1, pUp: .7, pFlat: .2, pDown: .1 }] },
      { timestamp: '2026-08-08T12:02:00Z', symbol: 'EURUSD', heads: [{ prediction: -1, pUp: .1, pFlat: .2, pDown: .7 }] }
    ]
  });
  assert.deepEqual(
    fastProfitSeriesSegments(agreement, 'agreement').map((segment) => segment.map((node) => node.index)),
    [[0, 2], [1]]
  );
  const stability = stabilityPoints({
    availability: { stability: { available: true } },
    stability: [
      { runId: 'a', family: 'tabm', axis: 'seed', member: '1', netReturn: .1 },
      { runId: 'b', family: 'tcn', axis: 'seed', member: '1', netReturn: .2 }
    ]
  }, 'seed');
  assert.equal(fastProfitSeriesSegments(stability, 'netReturn').length, 2);
});

test('a missing value breaks only its own provenance line', () => {
  const points = [
    { key: 'a-1', label: '1', continuityKey: 'A', title: 'A1', values: { score: .1 } },
    { key: 'b-1', label: '1', continuityKey: 'B', title: 'B1', values: { score: .2 } },
    { key: 'a-gap', label: '2', continuityKey: 'A', title: 'A gap', values: { score: null } },
    { key: 'b-2', label: '2', continuityKey: 'B', title: 'B2', values: { score: .3 } },
    { key: 'a-3', label: '3', continuityKey: 'A', title: 'A3', values: { score: .4 } }
  ];
  assert.deepEqual(
    fastProfitSeriesSegments(points, 'score').map((segment) => segment.map((node) => node.point.key)),
    [['a-1'], ['a-3'], ['b-1', 'b-2']]
  );
});

test('fast-profit neural dashboard renders real evidence and watermarks missing panels', () => {
  const complete = renderToStaticMarkup(createElement(FastProfitNeuralCharts, {
    analytics: {
      fastProfit,
      decisions: [{
        timestamp: '2026-08-08T12:00:00.000Z',
        symbol: 'XAUUSD',
        heads: [
          { prediction: 1, pUp: .8, pFlat: .1, pDown: .1 },
          { prediction: 1, pUp: .7, pFlat: .2, pDown: .1 }
        ]
      }]
    }
  }));
  const missing = renderToStaticMarkup(createElement(FastProfitNeuralCharts, { analytics: null }));

  assert.match(complete, /FAST-PROFIT &amp; NEURAL EVIDENCE/);
  assert.match(complete, /FAST 1R CDF/);
  assert.match(complete, /COMPETING RISKS/);
  assert.match(complete, /TIME-TO-PROFIT/);
  assert.match(complete, /SESSION × MONTH/);
  assert.match(complete, /SEED ROBUSTNESS/);
  assert.match(missing, /data-watermark="N\/A"/);
  for (const markup of [complete, missing]) {
    assert.equal(markup.includes('NaN'), false);
    assert.equal(markup.includes('Infinity'), false);
  }
});

test('malformed telemetry does not become zero-valued chart evidence', () => {
  const malformed: any = {
    fastProfitCdf: [{ bar: 1, cumulativeRate: Number.NaN }],
    thresholdCurve: [{ threshold: .5, precision: Number.POSITIVE_INFINITY }],
    calibration: [{ samples: 0, meanPredicted: .5, observedTargetRate: .5 }],
    excursionVelocity: [{ timestamp: 'bad', maxFavorableR: 1, maxAdverseR: .2, profitVelocityRPerBar: .5 }]
  };
  assert.deepEqual(fastProfitCdfPoints(malformed), []);
  assert.deepEqual(thresholdPoints(malformed), []);
  assert.deepEqual(calibrationPoints(malformed), []);
  assert.deepEqual(excursionPoints(malformed), []);
});

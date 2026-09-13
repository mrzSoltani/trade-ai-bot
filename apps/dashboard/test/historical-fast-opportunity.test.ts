import assert from 'node:assert/strict';
import test from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { FastProfitNeuralCharts } from '../components/fast-profit-neural-charts';
import {
  buildBoundedFastOpportunityTelemetry,
  parseHistoricalFastOpportunitySnapshot
} from '../lib/historical-fast-opportunity';

const row = (overrides: Record<string, unknown> = {}): Record<string, unknown> => ({
  symbol: 'XAUUSD',
  candleTimestamp: '2026-08-08T12:00:00.000Z',
  label: 1,
  tier: 'strong',
  barsTo1R: 2,
  barsTo1p5R: 3,
  barsTo2R: 5,
  targetBeforeStop: { oneR: true, onePointFiveR: true, twoR: true },
  maxFavorableMove5mR: 2.2,
  maxAdverseMove5mR: .3,
  xauSixDollarLabel: 1,
  session: 'london_new_york_overlap',
  regime: 'trend',
  hardNegative: false,
  hardNegativeReason: 'none',
  ...overrides
});

test('bounded API rows become aggregate-only partial telemetry without extrapolation', () => {
  const view = buildBoundedFastOpportunityTelemetry([{
    contractVersion: 'historical-fast-opportunity-census-pit-v1',
    symbol: 'XAUUSD',
    asOf: '2026-08-08T13:00:00.000Z',
    pointInTime: true,
    executionAuthority: false,
    page: { scannedCandidates: 3, acceptedRows: 2, hasMore: true, nextCursor: '2026-08-08T12:01:00.000Z' },
    skippedByReason: { M1_WARMUP_INSUFFICIENT: 1 },
    rows: [
      row(),
      row({
        candleTimestamp: '2026-08-08T12:01:00.000Z',
        label: 0,
        tier: 'quiet',
        barsTo1R: null,
        barsTo1p5R: null,
        barsTo2R: null,
        targetBeforeStop: { oneR: false, onePointFiveR: false, twoR: false },
        maxFavorableMove5mR: .4,
        maxAdverseMove5mR: .8,
        xauSixDollarLabel: 0,
        hardNegative: true,
        hardNegativeReason: 'stop_before_1R'
      })
    ]
  }]);

  assert.ok(view);
  assert.equal(view.source, 'bounded_api_fallback');
  assert.equal(view.coverage.complete, false);
  assert.equal(view.coverage.hasMore, true);
  assert.equal(view.coverage.scanned, 3);
  assert.equal(view.coverage.accepted, 2);
  assert.equal(view.speedCdf.oneR.cumulative[1]?.rate, .5);
  assert.equal(view.targetVsStop.twoR.targetBeforeStopRate, .5);
  assert.equal(view.histograms.mfeR.count, 2);
  assert.equal(view.cohorts.bySession[0]?.rows, 2);
  assert.equal(JSON.stringify(view).includes('directionalPaths'), false);
});

test('durable snapshot parser fails closed on unsafe provenance', () => {
  const unsafe = {
    schemaVersion: 'fast-opportunity-census-snapshot-v1',
    status: 'complete',
    asOf: '2026-08-08T13:00:00.000Z',
    source: { contractVersion: 'historical-fast-opportunity-census-pit-v1', pointInTime: true, executionAuthority: true },
    coverage: {},
    aggregates: {}
  };
  assert.equal(parseHistoricalFastOpportunitySnapshot(unsafe), null);
  assert.equal(parseHistoricalFastOpportunitySnapshot({ ...unsafe, schemaVersion: 'unknown', source: { ...unsafe.source, executionAuthority: false } }), null);
});

test('historical chart visibly watermarks partial coverage and renders only recorded aggregates', () => {
  const historical = buildBoundedFastOpportunityTelemetry([{
    contractVersion: 'historical-fast-opportunity-census-pit-v1',
    symbol: 'XAUUSD',
    asOf: '2026-08-08T13:00:00.000Z',
    pointInTime: true,
    executionAuthority: false,
    page: { scannedCandidates: 1, acceptedRows: 1, hasMore: true, nextCursor: '2026-08-08T12:00:00.000Z' },
    skippedByReason: {},
    rows: [row()]
  }]);
  const markup = renderToStaticMarkup(createElement(FastProfitNeuralCharts, {
    analytics: null,
    historical
  }));
  assert.match(markup, /data-coverage="partial"/);
  assert.match(markup, /PARTIAL — unseen history is not estimated/);
  assert.match(markup, /HISTORICAL PIT CDF/);
  assert.match(markup, /HISTORICAL EXCURSIONS/);
  assert.doesNotMatch(markup, /NaN|Infinity/);
});


import assert from 'node:assert/strict';
import test from 'node:test';
import {
  fastOpportunitySessionAt,
  mineHistoricalFastOpportunityPage,
  summarizeFastOpportunityCensus,
  type HistoricalFastCandle
} from '../src/research/historical-fast-opportunity';

const MINUTE = 60_000;
const origin = new Date('2026-08-03T11:00:00.000Z').getTime();

const candle = (
  timestamp: number,
  close = 2_000,
  timeframeMinutes = 1
): HistoricalFastCandle => ({
  timestamp: new Date(timestamp),
  availableTime: new Date(timestamp + timeframeMinutes * MINUTE),
  open: close,
  high: close + (timeframeMinutes === 5 ? 1 : .2),
  low: close - (timeframeMinutes === 5 ? 1 : .2),
  close,
  spread: 0,
  tickVolume: 100
});

const fixture = (future: HistoricalFastCandle[]) => {
  const candidateIndex = 60;
  const candidateTimestamp = origin + candidateIndex * MINUTE;
  const history = Array.from({ length: candidateIndex + 1 }, (_, index) =>
    candle(origin + index * MINUTE));
  const m5Start = origin - 40 * MINUTE;
  const m5 = Array.from({ length: 20 }, (_, index) =>
    candle(m5Start + index * 5 * MINUTE, 2_000, 5));
  return {
    candidateTimestamp,
    m1: [...history, ...future],
    m5,
    asOf: new Date(candidateTimestamp + 7 * MINUTE)
  };
};

test('census records 1R/1.5R/2R first passage, MFE/MAE and XAU $6 on a mature PIT row', () => {
  const candidateTimestamp = origin + 60 * MINUTE;
  const future = [
    { ...candle(candidateTimestamp + MINUTE), open: 2_000, high: 2_002, low: 1_999.8, close: 2_001.8 },
    { ...candle(candidateTimestamp + 2 * MINUTE), open: 2_001.8, high: 2_004, low: 2_001.5, close: 2_003.8 },
    { ...candle(candidateTimestamp + 3 * MINUTE), open: 2_003.8, high: 2_006.2, low: 2_003.5, close: 2_006 },
    { ...candle(candidateTimestamp + 4 * MINUTE), open: 2_006, high: 2_007, low: 2_005.5, close: 2_006.5 },
    { ...candle(candidateTimestamp + 5 * MINUTE), open: 2_006.5, high: 2_008, low: 2_006, close: 2_007.5 }
  ];
  const data = fixture(future);
  const page = mineHistoricalFastOpportunityPage({
    symbol: 'XAUUSD',
    m1Candles: data.m1,
    m5Candles: data.m5,
    candidateTimestamps: [data.candidateTimestamp],
    brokerPointTimeline: [
      { availableTime: new Date(origin), point: .01, metadataVersion: 'known-v1' },
      { availableTime: new Date(data.candidateTimestamp + 2 * MINUTE), point: 100, metadataVersion: 'future-leak' }
    ],
    asOf: data.asOf,
    fallbackPoint: .01
  });

  assert.equal(page.rows.length, 1);
  const row = page.rows[0]!;
  assert.equal(row.label, 1);
  assert.equal(row.direction, 1);
  assert.equal(row.barsTo1R, 1);
  assert.equal(row.barsTo1p5R, 2);
  assert.equal(row.barsTo2R, 2);
  assert.deepEqual(row.targetBeforeStop, {
    oneR: true,
    onePointFiveR: true,
    twoR: true
  });
  assert.ok(row.maxFavorableMove5mR > row.maxAdverseMove5mR);
  assert.equal(row.xauSixDollarLabel, 1);
  assert.equal(row.xauSixDollarBarsToTarget, 3);
  assert.equal(row.point, .01);
  assert.equal(row.brokerMetadataVersion, 'known-v1');
  assert.ok(new Date(row.pit.maxMarketFeatureAvailableAt).getTime()
    <= new Date(row.decisionAt).getTime());
  assert.equal(row.pit.futureBarsUsedOnlyForLabel, 5);
});

test('same-bar target and stop is a hard negative, never target-before-stop', () => {
  const candidateTimestamp = origin + 60 * MINUTE;
  const future = [
    { ...candle(candidateTimestamp + MINUTE), open: 2_000, high: 2_002, low: 1_998.3, close: 2_000 },
    ...Array.from({ length: 4 }, (_, index) => candle(candidateTimestamp + (index + 2) * MINUTE))
  ];
  const data = fixture(future);
  const page = mineHistoricalFastOpportunityPage({
    symbol: 'XAUUSD',
    m1Candles: data.m1,
    m5Candles: data.m5,
    candidateTimestamps: [data.candidateTimestamp],
    asOf: data.asOf,
    fallbackPoint: .01
  });

  assert.equal(page.rows.length, 1);
  const row = page.rows[0]!;
  assert.equal(row.label, 0);
  assert.equal(row.hardNegative, true);
  assert.equal(row.hardNegativeReason, 'same_bar_ambiguous');
  assert.equal(row.targetBeforeStop.oneR, false);
  assert.equal(row.directionalPaths.long.ambiguousBar, 1);
});

test('a 1R target reached before a later stop remains an observed target-before-stop event', () => {
  const candidateTimestamp = origin + 60 * MINUTE;
  const future = [
    { ...candle(candidateTimestamp + MINUTE), open: 2_000, high: 2_002, low: 1_999.8, close: 2_001.8 },
    { ...candle(candidateTimestamp + 2 * MINUTE), open: 2_001.8, high: 2_001.9, low: 1_998.3, close: 1_999 },
    ...Array.from({ length: 3 }, (_, index) => candle(candidateTimestamp + (index + 3) * MINUTE, 1_999))
  ];
  const data = fixture(future);
  const row = mineHistoricalFastOpportunityPage({
    symbol: 'XAUUSD',
    m1Candles: data.m1,
    m5Candles: data.m5,
    candidateTimestamps: [data.candidateTimestamp],
    asOf: data.asOf,
    fallbackPoint: .01
  }).rows[0]!;

  assert.equal(row.directionalPaths.long.barsTo1R, 1);
  assert.equal(row.directionalPaths.long.stopBar, 2);
  assert.equal(row.directionalPaths.long.targetBeforeStop.oneR, true);
  assert.equal(row.directionalPaths.long.targetBeforeStop.onePointFiveR, false);
});

test('candidate and ATR inputs unavailable at decision time cannot leak into the census', () => {
  const candidateTimestamp = origin + 60 * MINUTE;
  const future = Array.from({ length: 5 }, (_, index) =>
    candle(candidateTimestamp + (index + 1) * MINUTE));
  const data = fixture(future);
  const delayedCandidate = data.m1.map((item) =>
    new Date(item.timestamp).getTime() === candidateTimestamp
      ? { ...item, availableTime: new Date(candidateTimestamp + 2 * MINUTE) }
      : item);
  const page = mineHistoricalFastOpportunityPage({
    symbol: 'XAUUSD',
    m1Candles: delayedCandidate,
    m5Candles: data.m5,
    candidateTimestamps: [data.candidateTimestamp],
    asOf: data.asOf,
    fallbackPoint: .01
  });

  assert.equal(page.rows.length, 0);
  assert.equal(page.skippedByReason.CANDIDATE_NOT_AVAILABLE_AT_DECISION, 1);
});

test('a delayed high-range M5 candle cannot alter the causal risk ATR', () => {
  const candidateTimestamp = origin + 60 * MINUTE;
  const future = Array.from({ length: 5 }, (_, index) =>
    candle(candidateTimestamp + (index + 1) * MINUTE));
  const data = fixture(future);
  const delayedM5 = data.m5.map((item, index) => index === data.m5.length - 1
    ? {
        ...item,
        high: 2_100,
        low: 1_900,
        availableTime: new Date(candidateTimestamp + 2 * MINUTE)
      }
    : item);
  const row = mineHistoricalFastOpportunityPage({
    symbol: 'XAUUSD',
    m1Candles: data.m1,
    m5Candles: delayedM5,
    candidateTimestamps: [data.candidateTimestamp],
    asOf: data.asOf,
    fallbackPoint: .01
  }).rows[0]!;

  assert.equal(row.riskAtr, 2);
  assert.ok(new Date(row.pit.maxMarketFeatureAvailableAt).getTime()
    <= new Date(row.decisionAt).getTime());
});

test('summary exposes speed, target-before-stop, session and regime cohorts', () => {
  const candidateTimestamp = origin + 60 * MINUTE;
  const future = [
    { ...candle(candidateTimestamp + MINUTE), open: 2_000, high: 2_002, low: 1_999.8, close: 2_001.8 },
    { ...candle(candidateTimestamp + 2 * MINUTE), open: 2_001.8, high: 2_004, low: 2_001.5, close: 2_003.8 },
    { ...candle(candidateTimestamp + 3 * MINUTE), open: 2_003.8, high: 2_006.2, low: 2_003.5, close: 2_006 },
    candle(candidateTimestamp + 4 * MINUTE, 2_006),
    candle(candidateTimestamp + 5 * MINUTE, 2_006)
  ];
  const data = fixture(future);
  const rows = mineHistoricalFastOpportunityPage({
    symbol: 'XAUUSD',
    m1Candles: data.m1,
    m5Candles: data.m5,
    candidateTimestamps: [data.candidateTimestamp],
    asOf: data.asOf,
    fallbackPoint: .01
  }).rows;
  const summary = summarizeFastOpportunityCensus(rows);

  assert.equal(summary.rows, 1);
  assert.equal(summary.positives, 1);
  assert.equal(summary.barsTo1R['1'], 1);
  assert.equal(summary.targetBeforeStop.twoR, 1);
  assert.equal(summary.xauSixDollar.positives, 1);
  assert.equal(Object.values(summary.bySession).reduce((sum, cohort) => sum + (cohort?.rows ?? 0), 0), 1);
  assert.equal(Object.values(summary.byRegime).reduce((sum, cohort) => sum + (cohort?.rows ?? 0), 0), 1);
});

test('session cohorts are deterministic UTC cohorts with explicit overlap', () => {
  assert.equal(fastOpportunitySessionAt('2026-08-03T02:00:00Z'), 'asia');
  assert.equal(fastOpportunitySessionAt('2026-08-03T09:00:00Z'), 'london');
  assert.equal(fastOpportunitySessionAt('2026-08-03T13:00:00Z'), 'london_new_york_overlap');
  assert.equal(fastOpportunitySessionAt('2026-08-03T18:00:00Z'), 'new_york');
  assert.equal(fastOpportunitySessionAt('2026-08-03T22:00:00Z'), 'off_hours');
});

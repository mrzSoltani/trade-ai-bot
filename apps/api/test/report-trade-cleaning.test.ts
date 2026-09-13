import assert from 'node:assert/strict';
import test from 'node:test';
import { cleanTradeReportRecord } from '../src/reports/reports.module';

test('report trade cleaning preserves missing numeric telemetry as null and recorded zero as zero', () => {
  const missing = cleanTradeReportRecord({
    tradeId: 'missing-numerics',
    source: 'paper',
    strategy: 'unified_candidate',
    pnl: Number.NaN,
    rMultiple: Number.POSITIVE_INFINITY
  });

  for (const key of [
    'lot',
    'entryPrice',
    'exitPrice',
    'pnl',
    'pnlPercent',
    'rMultiple',
    'maxFavorableR',
    'maxAdverseR',
    'peakToExitGivebackR',
    'peakUnrealizedPnl',
    'troughUnrealizedPnl',
    'barsHeld'
  ]) assert.equal(missing[key], null, `${key} must remain unavailable`);
  assert.equal(missing.lane, 'candidate_paper');

  const recordedZero = cleanTradeReportRecord({
    tradeId: 'recorded-zero',
    source: 'demo',
    strategy: 'unified_candidate',
    lot: 0,
    entryPrice: 0,
    exitPrice: 0,
    pnl: 0,
    pnlPercent: 0,
    rMultiple: 0,
    maxFavorableR: 0,
    maxAdverseR: 0,
    peakToExitGivebackR: 0,
    peakUnrealizedPnl: 0,
    troughUnrealizedPnl: 0,
    barsHeld: 0
  });

  for (const key of [
    'lot',
    'entryPrice',
    'exitPrice',
    'pnl',
    'pnlPercent',
    'rMultiple',
    'maxFavorableR',
    'maxAdverseR',
    'peakToExitGivebackR',
    'peakUnrealizedPnl',
    'troughUnrealizedPnl',
    'barsHeld'
  ]) assert.equal(recordedZero[key], 0, `${key} must preserve a recorded zero`);
  assert.equal(recordedZero.lane, 'candidate_demo_direct');
});

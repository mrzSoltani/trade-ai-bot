import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildRecordedBrokerBalanceCurve,
  calculatePaperMetrics,
  calculateRecordedBrokerMetrics
} from '../src/reports/report.metrics';

test('calculates paper-trading metrics without inventing results', () => {
  const metrics = calculatePaperMetrics([{ pnl: 100, rMultiple: 1 }, { pnl: -50, rMultiple: -1 }, { pnl: 25, rMultiple: .5 }], 1_000);
  assert.equal(metrics.closedTrades, 3);
  assert.equal(metrics.totalPnl, 75);
  assert.equal(metrics.finalEquity, 1_075);
  assert.equal(metrics.winRate, 2 / 3);
  assert.equal(metrics.profitFactor, 2.5);
  assert.ok(metrics.maxDrawdown > 0);
});

test('broker metrics preserve missing R and do not invent a profit factor', () => {
  const metrics = calculateRecordedBrokerMetrics([
    { pnl: 12, rMultiple: 1.2 },
    { pnl: 8, rMultiple: null },
    { pnl: null, rMultiple: 9 }
  ]);
  assert.equal(metrics.closedTrades, 2);
  assert.equal(metrics.totalPnl, 20);
  assert.equal(metrics.averageR, 1.2);
  assert.equal(metrics.profitFactor, null);
});

test('broker balance curve is anchored to MT5 balance without fabricating historical equity', () => {
  const points = buildRecordedBrokerBalanceCurve([
    { tradeId: 'late', symbol: 'XAUUSD', pnl: -5, result: 'loss', closedAt: '2026-08-08T12:02:00Z' },
    { tradeId: 'early', symbol: 'XAUUSD', pnl: 10, result: 'win', closedAt: '2026-08-08T12:01:00Z' }
  ], 105);
  assert.deepEqual(points.map((point) => point.key), ['early', 'late']);
  assert.deepEqual(points.map((point) => point.balance), [110, 105]);
  assert.deepEqual(points.map((point) => point.equity), [null, null]);
  assert.ok((points[1]?.drawdown ?? 0) > 0);
});

test('broker balance curve leaves balance unavailable when MT5 snapshot is absent', () => {
  const points = buildRecordedBrokerBalanceCurve([
    { pnl: 10, closedAt: '2026-08-08T12:01:00Z' }
  ], null);
  assert.equal(points[0]?.balance, null);
  assert.equal(points[0]?.drawdown, null);
});

import assert from 'node:assert/strict';
import test from 'node:test';
import type { UnifiedMarketStatus } from '../lib/api';
import {
  buildBrokerPerformanceChartData,
  buildPaperChartData,
  buildExecutionExitChartData,
  buildExitLearningChartData,
  buildRDistribution,
  chronologicalDecisions,
  decisionDistribution,
  paperOutcomeCounts,
  stopProtectionState
} from '../lib/chart-data';

test('broker performance uses server curve and never turns an account mark into a fake trade', () => {
  const view = buildBrokerPerformanceChartData({
    mode: 'demo',
    metrics: { totalPnl: 15 },
    account: { available: true, balance: 115, equity: 117 },
    risk: { currentDrawdown: .03 },
    freshness: { accountObservedAt: '2026-08-08T12:02:00Z' },
    curve: [
      { key: 'trade-1', kind: 'closed_trade', symbol: 'XAUUSD', timestamp: '2026-08-08T12:01:00Z', pnl: 15, balance: 115, equity: null, drawdown: 0, result: 'win' },
      { key: 'mark', kind: 'account_mark', timestamp: '2026-08-08T12:02:00Z', pnl: null, balance: 115, equity: 117, drawdown: .03 }
    ]
  });
  assert.equal(view.apiAvailable, true);
  assert.equal(view.points.length, 2);
  assert.equal(view.trades.length, 1);
  assert.equal(view.trades[0]?.key, 'trade-1');
  assert.equal(view.points[1]?.pnl, null);
  assert.equal(view.points[1]?.equity, 117);
});

test('broker performance rejects malformed curve timestamps and preserves missing broker values', () => {
  const view = buildBrokerPerformanceChartData({
    account: { available: false },
    curve: [
      { key: 'bad', kind: 'closed_trade', timestamp: 'not-a-date', pnl: 99, balance: 99 },
      { key: 'missing', kind: 'closed_trade', timestamp: '2026-08-08T12:00:00Z', pnl: null, balance: null }
    ]
  });
  assert.equal(view.points.length, 1);
  assert.equal(view.trades.length, 0);
  assert.equal(view.points[0]?.balance, null);
});

test('paper chart data uses only finite recorded trades and reconstructs the returned equity window', () => {
  const view = buildPaperChartData({
    metrics: {
      finalEquity: 10_060,
      totalPnl: 60
    },
    // Production returns newest first.
    recentTrades: [
      {
        tradeId: 'trade-4',
        symbol: 'EURUSD',
        pnl: 20,
        rMultiple: 0.4,
        result: 'win',
        closedAt: '2026-07-04T10:00:00.000Z'
      },
      {
        tradeId: 'trade-3',
        symbol: 'USDJPY',
        pnl: 0,
        rMultiple: 0,
        result: 'breakeven',
        closedAt: '2026-07-03T10:00:00.000Z'
      },
      {
        tradeId: 'trade-2',
        symbol: 'GBPUSD',
        pnl: -60,
        rMultiple: -1,
        result: 'loss',
        closedAt: '2026-07-02T10:00:00.000Z'
      },
      {
        tradeId: 'trade-1',
        symbol: 'XAUUSD',
        pnl: 100,
        rMultiple: 2,
        result: 'win',
        closedAt: '2026-07-01T10:00:00.000Z'
      },
      {
        tradeId: 'invalid',
        pnl: Number.NaN,
        result: 'win',
        closedAt: '2026-07-05T10:00:00.000Z'
      }
    ],
    dataStatus: 'data_available'
  });

  assert.equal(view.apiAvailable, true);
  assert.deepEqual(view.points.map((point) => point.key), ['trade-1', 'trade-2', 'trade-3', 'trade-4']);
  assert.deepEqual(view.points.map((point) => point.equity), [10_100, 10_040, 10_040, 10_060]);
  assert.equal(view.points[1]?.drawdown, 60 / 10_100);
  assert.deepEqual(view.points.map((point) => point.rMultiple), [2, -1, 0, 0.4]);
});

test('execution exit chart data preserves recorded MFE, MAE, giveback and open trailing state', () => {
  const view = buildExecutionExitChartData({
    recentTrades: [{
      tradeId: 'demo-1',
      symbol: 'XAUUSD',
      source: 'demo',
      rMultiple: 0.35,
      maxFavorableR: 1.2,
      maxAdverseR: -0.18,
      peakToExitGivebackR: 0.85,
      closedAt: '2026-08-01T10:00:00.000Z'
    }],
    openPositions: [{
      positionId: 'position-1',
      symbol: 'EURUSD',
      source: 'demo',
      direction: 'buy',
      entryPrice: 1.1,
      currentR: 0.42,
      maxFavorableR: 0.74,
      givebackR: 0.32,
      brokerStopLoss: 1.101,
      initialStopLoss: 1.099,
      lastExitRecommendation: 'protect_breakeven',
      lastBrokerMarkAt: '2026-08-01T10:01:00.000Z'
    }]
  });

  assert.equal(view.apiAvailable, true);
  assert.deepEqual(view.trades[0], {
    key: 'demo-1',
    symbol: 'XAUUSD',
    source: 'demo',
    closedAt: '2026-08-01T10:00:00.000Z',
    rMultiple: 0.35,
    maxFavorableR: 1.2,
    maxAdverseR: -0.18,
    givebackR: 0.85
  });
  assert.equal(view.openPositions[0]?.recommendation, 'protect_breakeven');
  assert.equal(view.openPositions[0]?.givebackR, 0.32);
  assert.equal(view.openPositions[0]?.direction, 'buy');
  assert.equal(view.openPositions[0]?.entryPrice, 1.1);
  assert.equal(stopProtectionState(view.openPositions[0]!), 'improved');
});

test('stop protection requires valid direction, entry and a genuinely improved stop', () => {
  const position = (overrides: Record<string, unknown>) => buildExecutionExitChartData({
    recentTrades: [],
    openPositions: [{
      positionId: 'position',
      source: 'demo',
      symbol: 'EURUSD',
      direction: 'buy',
      entryPrice: 1.1,
      initialStopLoss: 1.09,
      brokerStopLoss: 1.09,
      ...overrides
    }]
  }).openPositions[0]!;

  assert.equal(stopProtectionState(position({ brokerStopLoss: 1.095 })), 'improved');
  assert.equal(stopProtectionState(position({ brokerStopLoss: 1.085 })), 'worsened');
  assert.equal(stopProtectionState(position({ direction: 'sell', initialStopLoss: 1.11, brokerStopLoss: 1.105 })), 'improved');
  assert.equal(stopProtectionState(position({ direction: 'sell', initialStopLoss: 1.11, brokerStopLoss: 1.115 })), 'worsened');
  assert.equal(stopProtectionState(position({ direction: undefined })), 'unavailable');
  assert.equal(stopProtectionState(position({ entryPrice: undefined })), 'unavailable');
});

test('Demo observability never mixes historical Live rows into its charts', () => {
  const view = buildExecutionExitChartData({
    recentTrades: [
      { tradeId: 'demo', source: 'demo', rMultiple: 1 },
      { tradeId: 'live', source: 'live', rMultiple: 3 }
    ],
    openPositions: [
      { positionId: 'demo-open', source: 'demo', currentR: .2 },
      { positionId: 'live-open', source: 'live', currentR: .8 }
    ]
  });

  assert.deepEqual(view.trades.map((trade) => trade.key), ['demo']);
  assert.deepEqual(view.openPositions.map((position) => position.key), ['demo-open']);
});

test('R distribution uses stable non-overlapping risk buckets and skips missing values', () => {
  const bins = buildRDistribution([-1.4, -1, -.8, -.05, 0, .049, .05, .6, 1, 2.4, null]);

  assert.deepEqual(bins.map((bin) => bin.count), [2, 1, 3, 2, 2]);
  assert.equal(bins.reduce((sum, bin) => sum + bin.count, 0), 10);
});

test('exit-learning chart keeps label classes separate and caps readiness at one', () => {
  const view = buildExitLearningChartData({
    exitLearning: {
      maturedObservations: 1_250,
      distinctMaturedPositions: 29,
      trainingEligibleObservations: 1_050,
      trainingEligiblePositions: 29,
      trainingAvailabilityMinuteGroups: 40,
      trainingEligibleLabels: { exitNow: 94, defer: 139 },
      legacyMaturedObservationsExcluded: 14,
      labels: { exitNow: 94, hold: 139, indifferent: 66 },
      trainingReady: false,
      labelContractVersion: 'interval_extreme_first_passage_giveback_vs_recovery_5bar_v4',
      trainingRequirements: {
        eligibleObservations: 1_000,
        distinctPositions: 100,
        availabilityMinuteGroups: 80,
        exitNowLabels: 50,
        deferLabels: 50
      }
    }
  });

  assert.deepEqual(view.labels, { exitNow: 94, hold: 139, indifferent: 66 });
  assert.deepEqual(view.readiness.map((item) => item.progress), [1, .29, .5, 1, 1]);
  assert.equal(view.trainingReady, false);
  assert.equal(view.legacyExcluded, 14);
  assert.equal(view.labelContractVersion, 'interval_extreme_first_passage_giveback_vs_recovery_5bar_v4');
});

test('exit-learning chart preserves unavailable readiness instead of turning it into zero', () => {
  const view = buildExitLearningChartData({});

  assert.deepEqual(view.labels, { exitNow: null, hold: null, indifferent: null });
  assert.ok(view.readiness.every((item) => item.progress === null));
  assert.equal(view.trainingReady, null);
});

test('outcomes remain tied to API result labels and are never inferred from PnL', () => {
  const view = buildPaperChartData({
    metrics: { finalEquity: 10_050 },
    recentTrades: [
      { tradeId: 'unlabeled-profit', pnl: 50, rMultiple: null, result: null },
      { tradeId: 'recorded-loss', pnl: -10, rMultiple: -0.2, result: 'loss' }
    ]
  });
  const outcomes = paperOutcomeCounts(view.points);

  assert.equal(outcomes.win, 0);
  assert.equal(outcomes.loss, 1);
  assert.equal(outcomes.unknown, 1);
  assert.equal(outcomes.known, 1);
  assert.equal(view.points.find((point) => point.key === 'unlabeled-profit')?.rMultiple, null);
});

test('transport failure and a valid no-data response remain distinct', () => {
  assert.equal(buildPaperChartData(null).apiAvailable, false);

  const empty = buildPaperChartData({
    metrics: { closedTrades: 0, finalEquity: 10_000 },
    recentTrades: [],
    dataStatus: 'no_paper_trading_data_yet'
  });
  assert.equal(empty.apiAvailable, true);
  assert.equal(empty.points.length, 0);
  assert.equal(empty.dataStatus, 'no_paper_trading_data_yet');
});

test('decision distribution maps every non-directional recorded action to no_trade', () => {
  const status: UnifiedMarketStatus = {
    recentDecisions: [
      { symbol: 'EURUSD', decision: 'waiting', timestamp: '2026-07-04T10:00:00.000Z' },
      { symbol: 'GBPUSD', decision: 'sell', timestamp: '2026-07-03T10:00:00.000Z' },
      { symbol: 'USDJPY', decision: 'abstain', timestamp: '2026-07-02T10:00:00.000Z' },
      { symbol: 'XAUUSD', decision: 'buy', timestamp: '2026-07-01T10:00:00.000Z' }
    ]
  };
  const decisions = chronologicalDecisions(status);

  assert.deepEqual(decisions.map((decision) => decision.symbol), ['XAUUSD', 'USDJPY', 'GBPUSD', 'EURUSD']);
  assert.deepEqual(decisionDistribution(decisions), {
    buy: 1,
    sell: 1,
    noTrade: 2,
    total: 4
  });
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  buildPrivateDailyCaption,
  buildPrivateDailySvg,
  parsePrivateDailyPending,
  renderPrivateDailyPng
} from '../src/private-daily-report';

const literalEnginePayload = JSON.parse(readFileSync(
  new URL('./fixtures/mt5-account-daily-pnl.json', import.meta.url),
  'utf8'
)) as unknown;

const pendingPayload = {
  contractVersion: 'telegram-private-daily-pnl-v1',
  generatedAt: '2026-08-10T22:05:00.000Z',
  available: true,
  reason: null,
  reportId: 'a'.repeat(64),
  delivery: {
    destination: 'telegram_admin_private',
    delivered: false,
    deliveredAt: null,
    messageId: null
  },
  report: {
    schemaVersion: 'mt5-account-daily-pnl-v1',
    available: true,
    source: 'mt5_immutable_deal_history',
    generatedAt: '2026-08-10T22:05:00.000Z',
    account: { accountKey: 'a1b2c3d4e5f60718293a4b5c', currency: 'USD', tradeMode: 'demo' },
    accountDay: {
      key: '2026-08-10',
      basis: 'mt5_broker_server_calendar_day',
      startUtc: '2026-08-09T21:00:00.000Z',
      endUtcExclusive: '2026-08-10T21:00:00.000Z',
      startBrokerOffsetSeconds: 10_800,
      endBrokerOffsetSeconds: 10_800,
      durationHours: 24,
      complete: true
    },
    pnl: { grossProfit: 7, commission: -2, swap: -1, fee: -1, netTradingPnl: 3 },
    metrics: {
      closedPositions: 2,
      wins: 1,
      losses: 1,
      breakeven: 0,
      winRate: .5,
      profitFactor: 1.5,
      totalVolume: .04,
      best: { symbol: 'XAU<&USD', closedAt: '2026-08-10T10:00:00.000Z', netPnl: 12, volume: .02, attribution: 'managed_application' },
      worst: { symbol: 'EURUSD', closedAt: '2026-08-10T14:00:00.000Z', netPnl: -9, volume: .02, attribution: 'managed_application' },
      averageR: null,
      initialRiskCoverage: { coveredClosedPositions: 0, totalClosedPositions: 2, ratio: 0 }
    },
    activity: { dealCount: 4, entryDealCount: 2, exitDealCount: 2, affectedPositions: 2, entryVolume: .04, exitVolume: .04 },
    curve: [
      { timestamp: '2026-08-10T09:00:00.000Z', cumulativeNetPnl: -1 },
      { timestamp: '2026-08-10T10:00:00.000Z', cumulativeNetPnl: 12 },
      { timestamp: '2026-08-10T13:00:00.000Z', cumulativeNetPnl: 11 },
      { timestamp: '2026-08-10T14:00:00.000Z', cumulativeNetPnl: 3 }
    ],
    closedPositionSeries: [
      { symbol: 'XAU<&USD', closedAt: '2026-08-10T10:00:00.000Z', netPnl: 12, volume: .02, attribution: 'managed_application' },
      { symbol: 'EURUSD', closedAt: '2026-08-10T14:00:00.000Z', netPnl: -9, volume: .02, attribution: 'managed_application' }
    ],
    symbolBreakdown: [
      { symbol: 'XAUUSD', netTradingPnl: 12, dealCount: 2, entryVolume: .02, exitVolume: .02 },
      { symbol: 'EURUSD', netTradingPnl: -9, dealCount: 2, entryVolume: .02, exitVolume: .02 }
    ],
    attribution: [
      { owner: 'managed_unified_candidate', netTradingPnl: 12, dealCount: 2 },
      { owner: 'manual_or_external', netTradingPnl: -9, dealCount: 2 }
    ],
    nonTradingCashFlow: { dealCount: 1, netAmount: 100, excludedFromPnl: true },
    accountSnapshot: { balance: 10_103, equity: 10_105, floatingPnl: 2, observedAt: '2026-08-10T22:05:00.000Z', scope: 'current_snapshot_not_account_day_close' },
    integrity: {
      immutableMt5DealHistory: true,
      accountWideIncludesManualTrades: true,
      entryAndExitCostsIncludedWhenPosted: true,
      nonTradingCashFlowExcluded: true,
      noMongoTradeReconstruction: true,
      ticketsAndLoginExcluded: true,
      curveSourcePointCount: 4,
      curvePointCount: 4,
      curveTruncated: false,
      closedPositionSourceCount: 2,
      closedPositionPointCount: 2,
      closedPositionTruncated: false,
      positionHistoryUnavailableCount: 0,
      queriedDealsMissingClock: 0,
      averageRUnavailableWithoutImmutableInitialRisk: true
    }
  }
};

test('private daily parser preserves immutable broker-day metrics without inventing average R', () => {
  const parsed = parsePrivateDailyPending(pendingPayload);
  assert.equal(parsed.available, true);
  assert.equal(parsed.report?.pnl.netTradingPnl, 3);
  assert.equal(parsed.report?.metrics.averageR, null);
  assert.equal(parsed.report?.nonTradingCashFlow.excludedFromPnl, true);
  assert.equal(parsed.delivery?.destination, 'telegram_admin_private');
  assert.match(buildPrivateDailyCaption(parsed.report!), /میانگین R: N\/A/);
  assert.match(buildPrivateDailyCaption(parsed.report!), /Mongo\/Paper/);
  assert.match(buildPrivateDailyCaption(parsed.report!), /کل حساب MT5 در روز بروکر/);
  assert.match(buildPrivateDailyCaption(parsed.report!), /اسنپ‌شات فعلی، نه مانده پایان آن روز/);
  assert.match(buildPrivateDailyCaption(parsed.report!), /فعالیت دستی\/خارجی/);
});

test('parser accepts the literal payload emitted by the MT5 daily-account fixture', () => {
  const parsed = parsePrivateDailyPending({
    contractVersion: 'telegram-private-daily-pnl-v1',
    generatedAt: '2026-08-11T03:33:00.000Z',
    available: true,
    reason: null,
    reportId: 'c'.repeat(64),
    report: literalEnginePayload,
    delivery: {
      destination: 'telegram_admin_private',
      delivered: false,
      deliveredAt: null,
      messageId: null
    }
  });
  assert.equal(parsed.report?.accountDay.durationHours, 23);
  assert.deepEqual(parsed.report?.metrics.initialRiskCoverage, {
    coveredClosedPositions: 0,
    totalClosedPositions: 2,
    ratio: 0
  });
  assert.deepEqual(parsed.report?.attribution.map((row) => row.owner), [
    'managed_application',
    'managed_unified_candidate',
    'manual_or_external'
  ]);
});

test('private daily parser accepts the Unified learning-canary attribution emitted by MT5', () => {
  const canaryReport = {
    ...pendingPayload.report,
    metrics: {
      ...pendingPayload.report.metrics,
      best: { ...pendingPayload.report.metrics.best!, attribution: 'managed_unified_learning_canary' },
      worst: { ...pendingPayload.report.metrics.worst!, attribution: 'managed_unified_learning_canary' }
    },
    closedPositionSeries: pendingPayload.report.closedPositionSeries.map((item) => ({
      ...item,
      attribution: 'managed_unified_learning_canary'
    })),
    attribution: [{ owner: 'managed_unified_learning_canary', netTradingPnl: 3, dealCount: 4 }]
  };
  const parsed = parsePrivateDailyPending({ ...pendingPayload, report: canaryReport });
  assert.deepEqual(parsed.report?.attribution, [
    { owner: 'managed_unified_learning_canary', netTradingPnl: 3, dealCount: 4 }
  ]);
  assert.equal(parsed.report?.metrics.best?.attribution, 'managed_unified_learning_canary');
  assert.match(buildPrivateDailyCaption(parsed.report!), /Learning canary/);
});

test('private daily chart uses only the supplied cumulative MT5 curve and escapes labels', () => {
  const report = parsePrivateDailyPending(pendingPayload).report!;
  const svg = buildPrivateDailySvg(report);
  assert.match(svg, /FULL MT5 ACCOUNT · BROKER-DAY REALIZED P&amp;L/);
  assert.match(svg, /IMMUTABLE MT5 DEAL HISTORY/);
  assert.doesNotMatch(svg, /<script|<image/i);
  assert.doesNotMatch(svg, /XAU<&USD/);
});

test('private daily caption warns when immutable clocks or position histories are incomplete', () => {
  const report = parsePrivateDailyPending(pendingPayload).report!;
  const caption = buildPrivateDailyCaption({
    ...report,
    integrity: {
      ...report.integrity,
      queriedDealsMissingClock: 1,
      positionHistoryUnavailableCount: 2
    }
  });
  assert.match(caption, /Deal بدون ساعت immutable بود؛ انتساب روز ممکن است ناقص باشد/);
  assert.match(caption, /برد\/باخت\/بهترین\/بدترین\/attribution ممکن است ناقص باشد/);
  assert.match(caption, /net deal-day جداست/);
});

test('private daily parser fails closed on count drift, unsafe identity, or Mongo reconstruction', () => {
  assert.throws(() => parsePrivateDailyPending({
    ...pendingPayload,
    report: {
      ...pendingPayload.report,
      metrics: { ...pendingPayload.report.metrics, wins: 2 }
    }
  }), /CONTRACT_INVALID/);
  assert.throws(() => parsePrivateDailyPending({
    ...pendingPayload,
    report: {
      ...pendingPayload.report,
      integrity: { ...pendingPayload.report.integrity, noMongoTradeReconstruction: false }
    }
  }), /CONTRACT_INVALID/);
  assert.throws(() => parsePrivateDailyPending({ ...pendingPayload, reportId: '../account' }), /CONTRACT_INVALID/);
});

test('private daily parser rejects time, final-PnL, symbol, and attribution drift', () => {
  for (const report of [
    {
      ...pendingPayload.report,
      curve: [{ timestamp: '2026-08-10T10:00:00.000Z', cumulativeNetPnl: 99 }]
    },
    {
      ...pendingPayload.report,
      closedPositionSeries: [
        { ...pendingPayload.report.closedPositionSeries[0], closedAt: '2026-08-11T10:00:00.000Z' },
        pendingPayload.report.closedPositionSeries[1]
      ]
    },
    {
      ...pendingPayload.report,
      symbolBreakdown: [{ symbol: 'XAUUSD', netTradingPnl: 99, dealCount: 2, entryVolume: .02, exitVolume: .02 }]
    },
    {
      ...pendingPayload.report,
      attribution: [{ owner: 'unattributed', netTradingPnl: 99, dealCount: 4 }]
    }
  ]) {
    assert.throws(() => parsePrivateDailyPending({ ...pendingPayload, report }), /CONTRACT_INVALID/);
  }
});

test('private daily report renders to an in-memory PNG only when real curve data exists', async () => {
  const rendered = await renderPrivateDailyPng(parsePrivateDailyPending(pendingPayload).report!);
  assert.deepEqual([...rendered.png.subarray(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);
  assert.ok(rendered.png.length > 5_000);
  assert.equal(rendered.filename, 'private-daily-pnl-2026-08-10.png');
});

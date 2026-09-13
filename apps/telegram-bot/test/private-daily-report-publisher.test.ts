import test from 'node:test';
import assert from 'node:assert/strict';
import {
  PrivateDailyReportPublisher,
  parsePrivateDailyReportConfig,
  type PrivateDailyPhotoRequest,
  type PrivateDailyTextRequest
} from '../src/private-daily-report-publisher';

function payload(options: { delivered?: boolean; empty?: boolean } = {}) {
  const empty = options.empty === true;
  return {
    contractVersion: 'telegram-private-daily-pnl-v1',
    generatedAt: '2026-08-10T21:06:00.000Z',
    available: true,
    reason: null,
    reportId: 'b'.repeat(64),
    delivery: {
      destination: 'telegram_admin_private',
      delivered: options.delivered === true,
      deliveredAt: options.delivered ? '2026-08-10T21:07:00.000Z' : null,
      messageId: options.delivered ? 700 : null
    },
    report: {
      schemaVersion: 'mt5-account-daily-pnl-v1',
      available: true,
      source: 'mt5_immutable_deal_history',
      generatedAt: '2026-08-10T21:06:00.000Z',
      account: { accountKey: 'b1c2d3e4f5061728394a5b6c', currency: 'USD', tradeMode: 'demo' },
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
      pnl: {
        grossProfit: empty ? 0 : 6,
        commission: empty ? 0 : -1,
        swap: 0,
        fee: 0,
        netTradingPnl: empty ? 0 : 5
      },
      metrics: {
        closedPositions: empty ? 0 : 1,
        wins: empty ? 0 : 1,
        losses: 0,
        breakeven: 0,
        winRate: empty ? null : 1,
        profitFactor: null,
        totalVolume: empty ? 0 : .01,
        best: empty ? null : { symbol: 'EURUSD', closedAt: '2026-08-10T10:00:00.000Z', netPnl: 5, volume: .01, attribution: 'managed_unified_candidate' },
        worst: empty ? null : { symbol: 'EURUSD', closedAt: '2026-08-10T10:00:00.000Z', netPnl: 5, volume: .01, attribution: 'managed_unified_candidate' },
        averageR: null,
        initialRiskCoverage: {
          coveredClosedPositions: 0,
          totalClosedPositions: empty ? 0 : 1,
          ratio: 0
        }
      },
      activity: {
        dealCount: empty ? 0 : 2,
        entryDealCount: empty ? 0 : 1,
        exitDealCount: empty ? 0 : 1,
        affectedPositions: empty ? 0 : 1,
        entryVolume: empty ? 0 : .01,
        exitVolume: empty ? 0 : .01
      },
      curve: empty ? [] : [
        { timestamp: '2026-08-10T09:00:00.000Z', cumulativeNetPnl: -1 },
        { timestamp: '2026-08-10T10:00:00.000Z', cumulativeNetPnl: 5 }
      ],
      closedPositionSeries: empty ? [] : [{ symbol: 'EURUSD', closedAt: '2026-08-10T10:00:00.000Z', netPnl: 5, volume: .01, attribution: 'managed_unified_candidate' }],
      symbolBreakdown: empty ? [] : [{ symbol: 'EURUSD', netTradingPnl: 5, dealCount: 2, entryVolume: .01, exitVolume: .01 }],
      attribution: empty ? [] : [{ owner: 'managed_unified_candidate', netTradingPnl: 5, dealCount: 2 }],
      nonTradingCashFlow: { dealCount: 0, netAmount: 0, excludedFromPnl: true },
      accountSnapshot: { balance: 10_005, equity: 10_005, floatingPnl: 0, observedAt: '2026-08-10T21:06:00.000Z', scope: 'current_snapshot_not_account_day_close' },
      integrity: {
        immutableMt5DealHistory: true,
        accountWideIncludesManualTrades: true,
        entryAndExitCostsIncludedWhenPosted: true,
        nonTradingCashFlowExcluded: true,
        noMongoTradeReconstruction: true,
        ticketsAndLoginExcluded: true,
        curveSourcePointCount: empty ? 0 : 2,
        curvePointCount: empty ? 0 : 2,
        curveTruncated: false,
        closedPositionSourceCount: empty ? 0 : 1,
        closedPositionPointCount: empty ? 0 : 1,
        closedPositionTruncated: false,
        positionHistoryUnavailableCount: 0,
        queriedDealsMissingClock: 0,
        averageRUnavailableWithoutImmutableInitialRisk: true
      }
    }
  };
}

function config() {
  return parsePrivateDailyReportConfig({
    TELEGRAM_DAILY_REPORT_ENABLED: 'true',
    TELEGRAM_ADMIN_CHAT_ID: '405347287'
  });
}

test('private daily config requires an explicit switch and a private admin id', () => {
  assert.deepEqual(config(), {
    enabled: true,
    adminChatId: '405347287',
    pollIntervalMs: 900_000,
    brokerMidnightGraceMs: 300_000
  });
  assert.equal(parsePrivateDailyReportConfig({
    TELEGRAM_ADMIN_CHAT_ID: '405347287'
  }).enabled, false);
  assert.equal(parsePrivateDailyReportConfig({
    TELEGRAM_DAILY_REPORT_ENABLED: 'true',
    TELEGRAM_ADMIN_CHAT_ID: '-1001234567890'
  }).enabled, false);
});

test('publisher sends the real PNG only to admin and acknowledges after send', async () => {
  const photos: PrivateDailyPhotoRequest[] = [];
  const order: string[] = [];
  const publisher = new PrivateDailyReportPublisher(config(), {
    now: () => new Date('2026-08-10T21:06:00.000Z'),
    loadPending: async (path) => {
      assert.equal(path, '/reports/private-daily-pnl/pending');
      return payload();
    },
    render: async (report) => ({
      filename: `daily-${report.accountDay.key}.png`,
      caption: 'private report',
      png: Buffer.from('real-png')
    }),
    sendPhoto: async (request) => {
      photos.push(request);
      order.push('send');
      return { message_id: 901 };
    },
    sendText: async () => {
      throw new Error('text must not be used when a real curve exists');
    },
    acknowledge: async (path, body) => {
      order.push('ack');
      assert.equal(path, `/reports/private-daily-pnl/${'b'.repeat(64)}/delivered`);
      assert.deepEqual(body, { messageId: 901 });
      return { updated: true, idempotent: false };
    }
  });

  assert.deepEqual(await publisher.poll(), {
    status: 'sent',
    reportId: 'b'.repeat(64),
    messageId: 901
  });
  assert.deepEqual(order, ['send', 'ack']);
  assert.equal(photos[0]?.adminChatId, '405347287');
  assert.equal('channelId' in (photos[0] ?? {}), false);
});

test('publisher waits for broker-midnight grace and never acknowledges early', async () => {
  let touched = false;
  const publisher = new PrivateDailyReportPublisher(config(), {
    now: () => new Date('2026-08-10T21:04:59.000Z'),
    loadPending: async () => payload(),
    sendPhoto: async () => {
      touched = true;
      return { message_id: 1 };
    },
    sendText: async () => {
      touched = true;
      return { message_id: 1 };
    },
    acknowledge: async () => {
      touched = true;
      return { updated: true };
    }
  });
  assert.equal((await publisher.poll()).status, 'not_due');
  assert.equal(touched, false);
});

test('a complete broker day with no closed positions is sent as private text', async () => {
  const texts: PrivateDailyTextRequest[] = [];
  const publisher = new PrivateDailyReportPublisher(config(), {
    now: () => new Date('2026-08-10T21:06:00.000Z'),
    loadPending: async () => payload({ empty: true }),
    sendPhoto: async () => {
      throw new Error('no fake chart may be generated');
    },
    sendText: async (request) => {
      texts.push(request);
      return { message_id: 902 };
    },
    acknowledge: async () => ({ updated: true })
  });
  assert.equal((await publisher.poll()).status, 'sent');
  assert.equal(texts[0]?.adminChatId, '405347287');
  assert.match(texts[0]?.text ?? '', /بسته‌شده: 0/);
});

test('unavailable, already-delivered, malformed, and failed sends never acknowledge', async () => {
  for (const scenario of ['unavailable', 'delivered', 'malformed', 'send-failed'] as const) {
    let acknowledgements = 0;
    const publisher = new PrivateDailyReportPublisher(config(), {
      now: () => new Date('2026-08-10T21:06:00.000Z'),
      loadPending: async () => scenario === 'unavailable'
        ? {
            contractVersion: 'telegram-private-daily-pnl-v1',
            generatedAt: '2026-08-10T21:06:00.000Z',
            available: false,
            reason: 'MT5_UNAVAILABLE'
          }
        : scenario === 'malformed'
          ? { contractVersion: 'wrong' }
          : payload({ delivered: scenario === 'delivered' }),
      render: async () => ({ filename: 'report.png', caption: 'report', png: Buffer.from('png') }),
      sendPhoto: async () => {
        if (scenario === 'send-failed') throw new Error('TELEGRAM_DOWN');
        return { message_id: 1 };
      },
      sendText: async () => ({ message_id: 1 }),
      acknowledge: async () => {
        acknowledgements += 1;
        return { updated: true };
      }
    });
    const result = await publisher.poll();
    assert.equal(acknowledgements, 0);
    assert.equal(
      result.status,
      scenario === 'unavailable'
        ? 'unavailable'
        : scenario === 'delivered'
          ? 'already_delivered'
          : 'failed'
    );
  }
});

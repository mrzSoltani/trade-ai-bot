import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ExecutionService,
  tradeChannelCandidateFetchLimit
} from '../src/execution/execution.module';
import { TRADE_CHANNEL_CONTRACT_VERSION } from '../src/execution/trade-channel-events';

type Row = Record<string, any>;

function limitedQuery(rows: Row[], onLimit?: (value: number) => void): Record<string, any> {
  let maximum = rows.length;
  const query: Record<string, any> = {
    sort: () => query,
    limit: (value: number) => {
      maximum = value;
      onLimit?.(value);
      return query;
    },
    lean: async () => rows.slice(0, maximum)
  };
  return query;
}

test('trade-channel candidate overscan is bounded for every public batch size', () => {
  assert.equal(tradeChannelCandidateFetchLimit(Number.NaN), 12);
  assert.equal(tradeChannelCandidateFetchLimit(1), 12);
  assert.equal(tradeChannelCandidateFetchLimit(5), 28);
  assert.equal(tradeChannelCandidateFetchLimit(20), 88);
  assert.ok(tradeChannelCandidateFetchLimit(20) <= 100);
});

test('orphaned oldest positions cannot starve a valid later channel event', async () => {
  const openedAt = new Date('2026-08-13T10:00:30.000Z');
  const technical = {
    version: 'entry-technical-snapshot-v1',
    basis: 'entry_time_only',
    status: 'available',
    provenance: 'decision_snapshot_plus_pre_entry_closed_candles',
    asOf: openedAt.toISOString(),
    trend: 'aligned',
    momentum: 'aligned',
    volatility: 'normal',
    support: 1.099,
    resistance: 1.101,
    session: 'london',
    confluence: 'aligned',
    confluenceScore: .2,
    evidenceCount: 6,
    candleCount: 20
  };
  const poison = Array.from({ length: 5 }, (_, index) => ({
    positionId: `mt5_pos_poison_${index}`,
    orderId: `mt5_order_missing_${index}`,
    source: 'demo',
    strategy: 'unified_learning_canary',
    tradeChannelPublicationEligible: true,
    tradeChannelPublicationVersion: TRADE_CHANNEL_CONTRACT_VERSION,
    openedAt: new Date(openedAt.getTime() - (10 - index) * 60_000)
  }));
  const validPosition = {
    positionId: 'mt5_pos_valid_123',
    orderId: 'mt5_order_valid_123',
    signalId: 'signal-valid',
    source: 'demo',
    strategy: 'unified_learning_canary',
    direction: 'buy',
    symbol: 'EURUSD',
    brokerSymbol: 'EURUSD',
    brokerPositionTicket: 123,
    lot: .1,
    entryPrice: 1.1,
    initialStopLoss: 1.09,
    brokerStopLoss: 1.09,
    takeProfit: 1.12,
    openedAt,
    status: 'open',
    auditLineage: {},
    tradeChannelEntryTechnicalAnalysis: technical,
    tradeChannelPublicationEligible: true,
    tradeChannelPublicationVersion: TRADE_CHANNEL_CONTRACT_VERSION
  };
  const validOrder = {
    orderId: validPosition.orderId,
    source: 'demo',
    status: 'filled',
    direction: 'buy',
    modelVersion: 'bundle-v1',
    mt5Response: {
      position_snapshot: { time_msc: openedAt.getTime() }
    }
  };
  let positionFetchLimit = 0;
  const positions = {
    find: () => limitedQuery([...poison, validPosition], (value) => {
      positionFetchLimit = value;
    }),
    updateOne: async () => ({ modifiedCount: 0 }),
    findOne: () => ({ lean: async () => null })
  };
  const trades = { find: () => limitedQuery([]) };
  const orders = { find: () => ({ lean: async () => [validOrder] }) };
  const candles = [
    { timestamp: new Date('2026-08-13T09:58:00.000Z'), open: 1.099, high: 1.101, low: 1.098, close: 1.1, tickVolume: 10 },
    { timestamp: new Date('2026-08-13T09:59:00.000Z'), open: 1.1, high: 1.102, low: 1.099, close: 1.101, tickVolume: 12 }
  ];
  const marketCandles = { find: () => limitedQuery(candles) };
  const service = new ExecutionService(
    {} as never,
    orders as never,
    positions as never,
    trades as never,
    {} as never,
    {} as never,
    marketCandles as never,
    {} as never,
    {} as never
  );

  const result = await service.pendingTradeChannelEvents(1, 1_440, 'demo');
  const events = result.events as Row[];

  assert.equal(positionFetchLimit, 12);
  assert.equal(events.length, 1);
  assert.equal(events[0]?.id, validPosition.positionId);
  assert.equal(events[0]?.strategy, 'unified_learning_canary');
  assert.equal(events[0]?.technicalAnalysis.version, 'entry-technical-snapshot-v1');
});

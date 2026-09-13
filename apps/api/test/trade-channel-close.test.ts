import test from 'node:test';
import assert from 'node:assert/strict';
import { ExecutionService } from '../src/execution/execution.module';
import { mergeBrokerPathExtrema } from '../src/execution/broker-position-atomic-state';
import { TRADE_CHANNEL_CONTRACT_VERSION } from '../src/execution/trade-channel-events';

function closeLifecycleHarness(
  beforeCloseClaim?: (position: Record<string, any>) => void
): {
  service: ExecutionService;
  positionWrites: Record<string, any>[];
  tradeWrites: Record<string, any>[];
} {
  const positionWrites: Record<string, any>[] = [];
  const tradeWrites: Record<string, any>[] = [];
  const brokerMinimumDistanceLineage = {
    contractVersion: 'broker-minimum-distance-lineage-v1',
    brokerSymbol: 'EURUSD',
    stopsLevel: 10,
    point: .00001,
    brokerMinimumDistancePrice: .0001,
    observedAt: '2026-08-09T09:59:59.000Z',
    metadataVersion: 'mt5-symbol-info-runtime-v1',
    provenance: 'MetaTrader5.symbol_info.trade_stops_level_x_point'
  };
  const position = {
    positionId: 'mt5_pos_123',
    orderId: 'mt5_order_signal-123',
    executionId: 'exec_v1_0123456789abcdef0123456789abcdef',
    signalId: 'signal-123',
    brokerPositionTicket: 123,
    symbol: 'EURUSD',
    brokerSymbol: 'EURUSD',
    strategy: 'standard',
    direction: 'buy',
    lot: 0.1,
    entryPrice: 1.1,
    initialStopLoss: 1.09,
    takeProfit: 1.12,
    openedAt: new Date('2026-08-09T10:00:00.000Z'),
    status: 'open',
    source: 'live',
    initialRisk: 10,
    auditLineage: { brokerMinimumDistanceLineage },
    tradeChannelPublicationEligible: true,
    tradeChannelPublicationVersion: TRADE_CHANNEL_CONTRACT_VERSION
  };
  const positions = {
    findOne: () => ({ lean: async () => ({ ...position }) }),
    findOneAndUpdate: async (
      _filter: unknown,
      update: Record<string, any>[]
    ) => {
      beforeCloseClaim?.(position);
      const set = update[0]?.$set ?? {};
      const candidateR = Number(set.currentR?.$literal ?? 0);
      const closedAt = set.closedAt?.$literal as Date;
      const realizedPnl = Number(set.pnl?.$literal ?? 0);
      const applied = Object.fromEntries(Object.entries(set).flatMap(([field, expression]) => {
        const literal = (expression as Record<string, any>)?.$literal;
        return literal === undefined ? [] : [[field, literal]];
      }));
      Object.assign(position, applied, mergeBrokerPathExtrema(position, {
        currentR: candidateR,
        pnl: realizedPnl,
        observedAt: closedAt,
        forceCurrent: true
      }));
      positionWrites.push({ $set: { ...position } });
      return { ...position };
    }
  };
  const orders = {
    findOne: () => ({
      lean: async () => ({
        orderId: position.orderId,
        source: 'live',
        status: 'filled',
        direction: 'buy',
        stopLoss: 1.09,
        takeProfit: 1.12,
        modelVersion: 'model-v1',
        mt5Response: {
          position_snapshot: {
            time_msc: Date.parse('2026-08-09T10:00:00.000Z')
          }
        }
      })
    })
  };
  const trades = {
    updateOne: async (_filter: unknown, update: Record<string, any>) => {
      tradeWrites.push(update);
      return { modifiedCount: 1 };
    }
  };
  const exitLearningObservations = {
    find: () => ({ sort: () => ({ lean: async () => [] }) })
  };
  const service = new ExecutionService(
    {} as never,
    orders as never,
    positions as never,
    trades as never,
    {} as never,
    exitLearningObservations as never,
    {} as never,
    {} as never,
    {} as never
  );
  return { service, positionWrites, tradeWrites };
}

test('broker close with immature realized history is deferred without mutating lifecycle rows', async () => {
  let positionMutations = 0;
  let tradeMutations = 0;
  let orderReads = 0;
  const positions = {
    findOne: () => ({
      lean: async () => ({
        positionId: 'mt5_pos_123',
        brokerPositionTicket: 123,
        status: 'open',
        unrealizedPnl: 2.5,
        lastPrice: 1.105
      })
    }),
    updateOne: async () => {
      positionMutations += 1;
      return { modifiedCount: 1 };
    }
  };
  const orders = {
    findOne: () => {
      orderReads += 1;
      return { lean: async () => null };
    }
  };
  const trades = {
    updateOne: async () => {
      tradeMutations += 1;
      return { modifiedCount: 1 };
    }
  };
  const service = new ExecutionService(
    {} as never,
    orders as never,
    positions as never,
    trades as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never
  );

  const result = await service.recordClose({
    positionTicket: 123,
    status: 'closed',
    reason: 'broker_close',
    response: {
      mt5_response: {
        price: 1.105,
        realized_pnl: 0,
        realized_pnl_history_available: false
      }
    }
  });

  assert.deepEqual(result, {
    recorded: false,
    deferred: true,
    reason: 'BROKER_OUTCOME_NOT_MATURE',
    positionId: 'mt5_pos_123'
  });
  assert.equal(orderReads, 0);
  assert.equal(positionMutations, 0);
  assert.equal(tradeMutations, 0);
});

test('broker close persists the exact immutable exit-deal clock and provenance', async () => {
  const { service, positionWrites, tradeWrites } = closeLifecycleHarness();
  const exactClosedAt = Date.parse('2026-08-09T10:05:00.123Z');
  const result = await service.recordClose({
    positionTicket: 123,
    status: 'closed',
    response: {
      mt5_response: {
        price: 1.105,
        realized_pnl: 5,
        realized_pnl_history_available: true,
        exit_time_msc: exactClosedAt,
        exit_time: Math.floor(exactClosedAt / 1_000)
      }
    }
  });

  assert.equal(result.recorded, true);
  assert.equal(result.closedAt, '2026-08-09T10:05:00.123Z');
  assert.equal(result.closedAtProvenance, 'mt5_exit_deal_time_msc');
  assert.equal(positionWrites[0]?.$set.closedAt.toISOString(), '2026-08-09T10:05:00.123Z');
  assert.equal(positionWrites[0]?.$set.closedAtProvenance, 'mt5_exit_deal_time_msc');
  assert.equal(tradeWrites[0]?.$set.closedAt.toISOString(), '2026-08-09T10:05:00.123Z');
  assert.equal(tradeWrites[0]?.$set.closedAtProvenance, 'mt5_exit_deal_time_msc');
  assert.equal(tradeWrites[0]?.$set.brokerSymbol, 'EURUSD');
  assert.equal(tradeWrites[0]?.$set.barsHeld, 0);
  assert.equal(tradeWrites[0]?.$set.peakUnrealizedPnl, 5);
  assert.equal(tradeWrites[0]?.$set.troughUnrealizedPnl, 0);
  assert.equal(tradeWrites[0]?.$set.maxFavorableAt.toISOString(), '2026-08-09T10:05:00.123Z');
  assert.deepEqual(
    tradeWrites[0]?.$set.auditLineage.brokerMinimumDistanceLineage,
    {
      contractVersion: 'broker-minimum-distance-lineage-v1',
      brokerSymbol: 'EURUSD',
      stopsLevel: 10,
      point: .00001,
      brokerMinimumDistancePrice: .0001,
      observedAt: '2026-08-09T09:59:59.000Z',
      metadataVersion: 'mt5-symbol-info-runtime-v1',
      provenance: 'MetaTrader5.symbol_info.trade_stops_level_x_point'
    }
  );
});

test('broker close copies extrema committed by a concurrent final mark into Trade', async () => {
  const favorableAt = new Date('2026-08-09T10:04:30.000Z');
  const adverseAt = new Date('2026-08-09T10:02:00.000Z');
  const { service, tradeWrites } = closeLifecycleHarness((position) => {
    Object.assign(position, {
      currentR: .2,
      maxFavorableR: 1.4,
      maxAdverseR: -.6,
      maxFavorableAt: favorableAt,
      maxAdverseAt: adverseAt,
      peakUnrealizedPnl: 14,
      troughUnrealizedPnl: -6,
      givebackR: 1.2,
      barsHeld: 7,
      lastBrokerMarkAt: favorableAt,
      lastExitRecommendationAt: favorableAt
    });
  });
  const closedAt = Date.parse('2026-08-09T10:05:00.123Z');

  const result = await service.recordClose({
    positionTicket: 123,
    status: 'closed',
    response: {
      mt5_response: {
        price: 1.102,
        realized_pnl: 2,
        realized_pnl_history_available: true,
        exit_time_msc: closedAt
      }
    }
  });

  assert.equal(result.recorded, true);
  assert.equal(tradeWrites[0]?.$set.maxFavorableR, 1.4);
  assert.equal(tradeWrites[0]?.$set.maxAdverseR, -.6);
  assert.equal(tradeWrites[0]?.$set.peakUnrealizedPnl, 14);
  assert.equal(tradeWrites[0]?.$set.troughUnrealizedPnl, -6);
  assert.equal(tradeWrites[0]?.$set.peakToExitGivebackR, 1.2);
  assert.equal(tradeWrites[0]?.$set.barsHeld, 7);
  assert.equal(tradeWrites[0]?.$set.maxFavorableAt.getTime(), favorableAt.getTime());
  assert.equal(tradeWrites[0]?.$set.maxAdverseAt.getTime(), adverseAt.getTime());
});

test('verified history without a broker clock uses a provenance-marked receipt fallback', async () => {
  const { service, positionWrites, tradeWrites } = closeLifecycleHarness();
  const before = Date.now();
  const result = await service.recordClose({
    positionTicket: 123,
    status: 'closed',
    response: {
      mt5_response: {
        price: 1.105,
        realized_pnl: 5,
        realized_pnl_history_available: true
      }
    }
  });
  const after = Date.now();

  assert.equal(result.recorded, true);
  assert.equal(result.closedAtProvenance, 'api_receipt_after_verified_history_clock_missing');
  const persisted = positionWrites[0]?.$set.closedAt as Date;
  assert.ok(persisted.getTime() >= before && persisted.getTime() <= after);
  assert.equal(positionWrites[0]?.$set.closedAtProvenance, 'api_receipt_after_verified_history_clock_missing');
  assert.equal(tradeWrites[0]?.$set.closedAt.getTime(), persisted.getTime());
});

test('malformed broker exit clock defers before lifecycle mutation', async () => {
  const { service, positionWrites, tradeWrites } = closeLifecycleHarness();
  const result = await service.recordClose({
    positionTicket: 123,
    status: 'closed',
    response: {
      mt5_response: {
        price: 1.105,
        realized_pnl: 5,
        realized_pnl_history_available: true,
        exit_time_msc: 'not-an-epoch'
      }
    }
  });

  assert.equal(result.recorded, false);
  assert.equal(result.deferred, true);
  assert.equal(result.reason, 'BROKER_EXIT_TIME_INVALID');
  assert.equal(positionWrites.length, 0);
  assert.equal(tradeWrites.length, 0);
});

test('broker close persists a fail-closed public reason from immutable deal codes', async () => {
  const { service, tradeWrites } = closeLifecycleHarness();
  await service.recordClose({
    positionTicket: 123,
    status: 'closed',
    reason: 'untrusted_public_text_must_not_escape',
    response: {
      mt5_response: {
        price: 1.12,
        realized_pnl: 20,
        realized_pnl_history_available: true,
        exit_deal_count: 1,
        exit_reason_codes: [5],
        last_exit_reason_code: 5
      }
    }
  });

  assert.equal(tradeWrites[0]?.$set.exitReasonCategory, 'full_take_profit');
  assert.deepEqual(tradeWrites[0]?.$set.exitReasonEvidence.reasonCodes, [5]);
  assert.equal(tradeWrites[0]?.$set.reason, 'untrusted_public_text_must_not_escape');
});

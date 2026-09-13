import test from 'node:test';
import assert from 'node:assert/strict';
import { ExecutionService } from '../src/execution/execution.module';
import { TRADE_CHANNEL_CONTRACT_VERSION } from '../src/execution/trade-channel-events';

const decisionKey = 'unified:decision:canary-entry';
const bundleId = 'bundle-canary-v1';
const sourceModelVersionsHash = 'a'.repeat(64);
const featureVectorHash = 'b'.repeat(64);
const brokerMinimumDistanceLineage = {
  contractVersion: 'broker-minimum-distance-lineage-v1',
  brokerSymbol: 'EURUSD',
  stopsLevel: 10,
  point: .00001,
  brokerMinimumDistancePrice: .0001,
  observedAt: '2026-08-13T10:00:29.000Z',
  metadataVersion: 'mt5-symbol-info-runtime-v1',
  provenance: 'MetaTrader5.symbol_info.trade_stops_level_x_point'
};

const signal = {
  signalId: 'signal-canary',
  decisionKey,
  symbol: 'EURUSD',
  timeframe: 'M1',
  timestamp: new Date('2026-08-13T10:00:00.000Z'),
  confidence: .6,
  auditLineage: {
    decisionKey,
    trainingSymbol: 'EURUSD',
    coordinatorBundleId: bundleId,
    sourceModelVersionsHash,
    featureVectorHash,
    explorationOnly: true,
    modelPromotionEligible: false,
    factorSnapshot: {
      schemaVersion: 'trade-factor-snapshot-v4',
      direction: 'buy',
      factors: { trendSupport: .4, momentumSupport: .2 },
      context: { session: 'london' }
    }
  }
};

const baseDto = {
  signalId: signal.signalId,
  symbol: 'EURUSD',
  direction: 'buy' as const,
  accountMode: 'demo' as const,
  modelVersion: bundleId,
  modelStatus: 'rejected_learning_canary' as const,
  strategy: 'unified_learning_canary' as const,
  trainingSymbol: 'EURUSD',
  coordinatorBundleId: bundleId,
  sourceModelVersions: { unified5m: 'model-5m' },
  sourceModelVersionsHash,
  decisionKey,
  featureVectorHash,
  stateVersion: 'unified-market-v7' as const,
  featureCount: 242,
  trainingScopeContract: 'single-symbol-supervised-v1' as const,
  experienceUse: 'explicit_tagged_experience_only' as const,
  executionId: `exec_v1_${'c'.repeat(32)}`,
  brokerMinimumDistanceLineage,
  plan: {
    broker_symbol: 'EURUSD',
    lot: .1,
    entry_price: 1.1,
    stop_loss: 1.09,
    take_profit: 1.12
  }
};

function harness(options: {
  concurrentCasWinner?: Record<string, unknown>;
} = {}): {
  service: ExecutionService;
  orderWrites: Array<Record<string, any>>;
  positionWrites: Array<Record<string, any>>;
  riskWrites: Array<Record<string, any>>;
  signalWrites: Array<{ filter: Record<string, any>; update: Record<string, any> }>;
} {
  const orderWrites: Array<Record<string, any>> = [];
  const positionWrites: Array<Record<string, any>> = [];
  const riskWrites: Array<Record<string, any>> = [];
  const signalWrites: Array<{ filter: Record<string, any>; update: Record<string, any> }> = [];
  const currentSignal: Record<string, any> = {
    ...signal,
    auditLineage: { ...signal.auditLineage }
  };
  const signals = {
    findOne: () => ({ lean: async () => currentSignal }),
    findOneAndUpdate: (
      filter: Record<string, any>,
      update: Record<string, any>
    ) => ({
      lean: async () => {
        signalWrites.push({ filter, update });
        if (options.concurrentCasWinner) {
          currentSignal.auditLineage.brokerMinimumDistanceLineage =
            options.concurrentCasWinner;
          return null;
        }
        if (currentSignal.auditLineage.brokerMinimumDistanceLineage !== undefined) {
          return null;
        }
        currentSignal.auditLineage.brokerMinimumDistanceLineage =
          update.$set['auditLineage.brokerMinimumDistanceLineage'];
        return currentSignal;
      }
    }),
    updateOne: async (filter: Record<string, any>, update: Record<string, any>) => {
      signalWrites.push({ filter, update });
      return { modifiedCount: 1 };
    }
  };
  const orders = {
    findOne: () => ({ lean: async () => null }),
    updateOne: async (_filter: unknown, update: Record<string, any>) => {
      orderWrites.push(update);
      return { modifiedCount: 1 };
    }
  };
  const positions = {
    updateOne: async (_filter: unknown, update: Record<string, any>) => {
      positionWrites.push(update);
      return { modifiedCount: 1 };
    }
  };
  const riskEvents = {
    updateOne: async (_filter: unknown, update: Record<string, any>) => {
      riskWrites.push(update);
      return { modifiedCount: 1 };
    }
  };
  const emptyQuery: Record<string, any> = {};
  emptyQuery.sort = () => emptyQuery;
  emptyQuery.limit = () => emptyQuery;
  emptyQuery.lean = async () => [];
  const marketCandles = { find: () => emptyQuery };
  const demoExperiences = { markExecution: async () => ({ recorded: true }) };
  return {
    service: new ExecutionService(
      signals as never,
      orders as never,
      positions as never,
      {} as never,
      riskEvents as never,
      {} as never,
      marketCandles as never,
      demoExperiences as never,
      {} as never
    ),
    orderWrites,
    positionWrites,
    riskWrites,
    signalWrites
  };
}

test('a broker-filled learning canary is explicitly eligible for future-only channel publication', async () => {
  const { service, orderWrites, positionWrites, signalWrites } = harness();
  const openedAt = Date.parse('2026-08-13T10:00:30.000Z');
  const result = await service.record({
    ...baseDto,
    status: 'filled',
    response: {
      mt5_response: {
        volume: .1,
        position_snapshot: {
          ticket: 123,
          price_open: 1.1,
          sl: 1.09,
          tp: 1.12,
          time_msc: openedAt
        },
        request: { symbol: 'EURUSD', sl: 1.09, tp: 1.12 }
      }
    }
  });

  assert.deepEqual(result, {
    recorded: true,
    orderId: `mt5_order_${signal.signalId}`,
    status: 'filled'
  });
  assert.equal(positionWrites.length, 1);
  assert.equal(positionWrites[0]?.$setOnInsert.tradeChannelPublicationEligible, true);
  assert.equal(
    positionWrites[0]?.$setOnInsert.tradeChannelPublicationVersion,
    TRADE_CHANNEL_CONTRACT_VERSION
  );
  assert.equal(
    positionWrites[0]?.$setOnInsert.tradeChannelEntryTechnicalAnalysis.asOf,
    new Date(openedAt).toISOString()
  );
  assert.deepEqual(
    orderWrites[0]?.$set.auditLineage.brokerMinimumDistanceLineage,
    brokerMinimumDistanceLineage
  );
  assert.deepEqual(
    positionWrites[0]?.$set.auditLineage.brokerMinimumDistanceLineage,
    brokerMinimumDistanceLineage
  );
  const immutableSignalWrite = signalWrites.find((write) =>
    write.filter['auditLineage.brokerMinimumDistanceLineage']?.$exists === false
  );
  assert.deepEqual(
    immutableSignalWrite?.update.$set['auditLineage.brokerMinimumDistanceLineage'],
    brokerMinimumDistanceLineage
  );
});

test('a non-filled learning canary cannot create a channel-eligible position', async () => {
  const { service, orderWrites, positionWrites, riskWrites } = harness();
  const result = await service.record({
    ...baseDto,
    status: 'rejected',
    blockReasons: ['BROKER_REJECTED'],
    response: { block_reasons: ['BROKER_REJECTED'] }
  });

  assert.equal(result.recorded, true);
  assert.equal(result.status, 'rejected');
  assert.equal(orderWrites[0]?.$set.status, 'rejected');
  assert.equal(positionWrites.length, 0);
  assert.equal(riskWrites.length, 1);
});

test('future or cross-broker metadata fails closed without blocking execution persistence', async () => {
  const { service, orderWrites, signalWrites } = harness();
  const result = await service.record({
    ...baseDto,
    brokerMinimumDistanceLineage: {
      ...brokerMinimumDistanceLineage,
      brokerSymbol: 'EURUSD.bad',
      observedAt: '2026-08-13T10:00:31.000Z'
    },
    status: 'filled',
    response: {
      mt5_response: {
        volume: .1,
        position_snapshot: {
          ticket: 123,
          price_open: 1.1,
          sl: 1.09,
          tp: 1.12,
          time_msc: Date.parse('2026-08-13T10:00:30.000Z')
        },
        request: { symbol: 'EURUSD', sl: 1.09, tp: 1.12 }
      }
    }
  });
  assert.equal(result.recorded, true);
  assert.equal(
    orderWrites[0]?.$set.auditLineage.brokerMinimumDistanceLineage,
    undefined
  );
  assert.equal(signalWrites.some((write) =>
    write.filter['auditLineage.brokerMinimumDistanceLineage']?.$exists === false
  ), false);
});

test('a blocked attempt stays Order-only and a later filled plan freezes its own newer metadata', async () => {
  const { service, orderWrites, positionWrites, signalWrites } = harness();
  const blockedLineage = {
    ...brokerMinimumDistanceLineage,
    stopsLevel: 10,
    brokerMinimumDistancePrice: .0001,
    observedAt: '2026-08-13T10:00:10.000Z'
  };
  const filledLineage = {
    ...brokerMinimumDistanceLineage,
    stopsLevel: 20,
    brokerMinimumDistancePrice: .0002,
    observedAt: '2026-08-13T10:00:29.000Z'
  };
  await service.record({
    ...baseDto,
    brokerMinimumDistanceLineage: blockedLineage,
    status: 'rejected',
    blockReasons: ['ORDER_CHECK_REJECTED']
  });
  assert.deepEqual(
    orderWrites[0]?.$set.auditLineage.brokerMinimumDistanceLineage,
    blockedLineage
  );
  assert.equal(positionWrites.length, 0);
  assert.equal(signalWrites.some((write) =>
    write.filter['auditLineage.brokerMinimumDistanceLineage']?.$exists === false
  ), false);

  await service.record({
    ...baseDto,
    brokerMinimumDistanceLineage: filledLineage,
    status: 'filled',
    response: {
      mt5_response: {
        volume: .1,
        position_snapshot: {
          ticket: 123,
          price_open: 1.1,
          sl: 1.09,
          tp: 1.12,
          time_msc: Date.parse('2026-08-13T10:00:30.000Z')
        },
        request: { symbol: 'EURUSD', sl: 1.09, tp: 1.12 }
      }
    }
  });
  assert.deepEqual(
    orderWrites[1]?.$set.auditLineage.brokerMinimumDistanceLineage,
    filledLineage
  );
  assert.deepEqual(
    positionWrites[0]?.$set.auditLineage.brokerMinimumDistanceLineage,
    filledLineage
  );
});

test('a concurrent CAS loser re-reads and propagates only the winning Signal lineage', async () => {
  const winningLineage = {
    ...brokerMinimumDistanceLineage,
    stopsLevel: 30,
    brokerMinimumDistancePrice: .0003,
    observedAt: '2026-08-13T10:00:28.000Z'
  };
  const { service, orderWrites, positionWrites } = harness({
    concurrentCasWinner: winningLineage
  });
  await service.record({
    ...baseDto,
    status: 'filled',
    response: {
      mt5_response: {
        volume: .1,
        position_snapshot: {
          ticket: 123,
          price_open: 1.1,
          sl: 1.09,
          tp: 1.12,
          time_msc: Date.parse('2026-08-13T10:00:30.000Z')
        },
        request: { symbol: 'EURUSD', sl: 1.09, tp: 1.12 }
      }
    }
  });
  assert.deepEqual(
    orderWrites[0]?.$set.auditLineage.brokerMinimumDistanceLineage,
    winningLineage
  );
  assert.deepEqual(
    positionWrites[0]?.$set.auditLineage.brokerMinimumDistanceLineage,
    winningLineage
  );
  assert.notDeepEqual(
    positionWrites[0]?.$set.auditLineage.brokerMinimumDistanceLineage,
    brokerMinimumDistanceLineage
  );
});

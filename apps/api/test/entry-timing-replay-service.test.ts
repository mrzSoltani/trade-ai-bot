import 'reflect-metadata';
import assert from 'node:assert/strict';
import test from 'node:test';
import { DemoExperienceService } from '../src/experiences/demo-experience.module';

const MINUTE = 60_000;
const openedAt = Date.parse('2026-08-12T10:00:15.000Z');

const marketCandles = Array.from({ length: 90 }, (_, index) => {
  const timestamp = openedAt - 25 * MINUTE - 15_000 + index * MINUTE;
  return {
    timestamp: new Date(timestamp), eventTime: new Date(timestamp),
    availableTime: new Date(timestamp + MINUTE),
    processingTime: new Date(timestamp + MINUTE),
    open: 100, high: 100.2, low: 99.8, close: 100, spread: 10,
    isClosed: true, schemaVersion: 'market-observation-v2', source: 'MT5'
  };
});

test('entry replay endpoint service joins only mature exact canary lineage with bounded PIT candles', async () => {
  const experienceLimits: number[] = [];
  const experienceQueries: Record<string, any>[] = [];
  let candleQuery: Record<string, any> | undefined;
  let candleFindCalls = 0;
  let tickQuery: Record<string, any> | undefined;
  let tickFindCalls = 0;
  const experiences = {
    find: (query: Record<string, any>) => {
      experienceQueries.push(query);
      return {
        sort: () => ({
          limit: (limit: number) => {
            experienceLimits.push(limit);
            return {
              select: () => ({ lean: async () => [{
                experienceId: 'demo_exp_replay-service', signalId: 'replay-service',
                symbol: 'XAUUSD', trainingSymbol: 'XAUUSD',
                timestamp: new Date(openedAt - 15_000),
                decisionTimestamp: new Date(openedAt - 5_000),
                maturedAt: new Date(openedAt + 5 * MINUTE)
              }, {
                experienceId: 'demo_exp_replay-service-2', signalId: 'replay-service-2',
                symbol: 'XAUUSD', trainingSymbol: 'XAUUSD',
                timestamp: new Date(openedAt + 2 * MINUTE - 15_000),
                decisionTimestamp: new Date(openedAt + 2 * MINUTE - 5_000),
                maturedAt: new Date(openedAt + 7 * MINUTE)
              }] })
            };
          }
        })
      };
    }
  };
  const trades = {
    find: () => ({
      select: () => ({ lean: async () => [{
        signalId: 'replay-service', symbol: 'XAUUSD', brokerSymbol: 'XAUUSD.raw', direction: 'buy',
        entryPrice: 100, stopLoss: 99, takeProfit: 102, exitPrice: 99,
        pnl: -1, rMultiple: -1, result: 'loss',
        openedAt: new Date(openedAt), closedAt: new Date(openedAt + 5 * MINUTE),
        exitReasonCategory: 'initial_stop_loss',
        exitReasonEvidence: {
          schemaVersion: 'mt5-public-exit-reason-v1', source: 'mt5_immutable_exit_deal_history',
          reasonCodes: [4], lastReasonCode: 4, initialStopLoss: 99, finalStopLoss: 99
        },
        auditLineage: { factorSnapshot: { factors: { liquidityCostR: .04 } } }
      }, {
        signalId: 'replay-service-2', symbol: 'XAUUSD', brokerSymbol: 'XAUUSD.raw', direction: 'buy',
        entryPrice: 100, stopLoss: 99, takeProfit: 102, exitPrice: 99,
        pnl: -1, rMultiple: -1, result: 'loss',
        openedAt: new Date(openedAt + 2 * MINUTE), closedAt: new Date(openedAt + 7 * MINUTE),
        exitReasonCategory: 'initial_stop_loss',
        exitReasonEvidence: {
          schemaVersion: 'mt5-public-exit-reason-v1', source: 'mt5_immutable_exit_deal_history',
          reasonCodes: [4], lastReasonCode: 4, initialStopLoss: 99, finalStopLoss: 99
        },
        auditLineage: { factorSnapshot: { factors: { liquidityCostR: .04 } } }
      }] })
    })
  };
  const candles = {
    find: (query: Record<string, any>) => {
      candleFindCalls += 1;
      candleQuery = query;
      return { sort: () => ({ select: () => ({ lean: async () => marketCandles }) }) };
    }
  };
  const ticks = {
    find: (query: Record<string, any>) => {
      tickFindCalls += 1;
      tickQuery = query;
      return {
        sort: () => ({
          limit: () => ({ select: () => ({ lean: async () => [] }) })
        })
      };
    }
  };
  const service = new DemoExperienceService(
    experiences as never,
    trades as never,
    candles as never,
    ticks as never
  );

  const result = await service.learningCanaryEntryReplay(5_000) as Record<string, any>;

  assert.equal(result.contractVersion, 'canary-entry-timing-replay-v1');
  assert.equal(result.researchOnly, true);
  assert.equal(result.executionAuthority, false);
  assert.equal(result.promotionEligible, false);
  assert.equal(result.count, 2);
  const firstReplay = result.replays.find((row: Record<string, unknown>) =>
    row.signalId === 'replay-service'
  );
  assert.equal(firstReplay.trainingSymbol, 'XAUUSD');
  assert.equal(firstReplay.stateTimestamp, '2026-08-12T10:00:00.000Z');
  assert.equal(firstReplay.decisionTimestamp, '2026-08-12T10:00:10.000Z');
  assert.equal(firstReplay.costStatus, 'known_bounded_entry_factor');
  assert.equal(candleFindCalls, 1, 'same-symbol same-UTC-day replays share one bounded candle query');
  assert.equal(tickFindCalls, 1, 'same-scope replay intervals are batched instead of queried per trade');
  assert.equal(tickQuery?.symbol, 'XAUUSD');
  assert.equal(tickQuery?.brokerSymbol, 'XAUUSD.raw');
  assert.ok(Array.isArray(tickQuery?.$or));
  assert.ok(tickQuery.$or.length <= 64);
  assert.deepEqual(experienceLimits, [400, 400, 400, 400, 400]);
  assert.equal(experienceQueries.length, 5);
  assert.ok(experienceQueries.every((query) => query.strategy === 'unified_learning_canary'));
  assert.ok(experienceQueries.every((query) => query.featureCount === 242));
  assert.equal(result.coverage.requestedTotal, 2_000);
  assert.equal(result.coverage.bySymbol.XAUUSD.returned, 2);
  assert.equal(result.coverage.globalNewestOnly, false);
  assert.equal(candleQuery?.symbol, 'XAUUSD');
  assert.equal(candleQuery?.timeframe, 'M1');
  assert.equal(candleQuery?.isClosed, true);
  assert.equal(candleQuery?.source, 'MT5');
  assert.ok(candleQuery?.timestamp.$gte instanceof Date);
  assert.ok(candleQuery?.timestamp.$lte instanceof Date);
  assert.equal(
    candleQuery?.timestamp.$gte.toISOString(),
    '2026-08-11T00:00:00.000Z',
    'the endpoint must include the complete previous UTC day for PIT liquidity levels'
  );
});

test('entry replay fails closed to an empty research envelope when optional ledgers are absent', async () => {
  const experiences = { find: () => { throw new Error('must not query'); } };
  const service = new DemoExperienceService(experiences as never);
  const result = await service.learningCanaryEntryReplay(10) as Record<string, any>;
  assert.equal(result.count, 0);
  assert.deepEqual(result.replays, []);
  assert.equal(result.executionAuthority, false);
});

test('entry replay rejects a trade opened before the stored decision clock', async () => {
  const experiences = {
    find: (query: Record<string, any>) => ({
      sort: () => ({
        limit: () => ({
          select: () => ({
            lean: async () => query.symbol === 'XAUUSD' ? [{
              experienceId: 'demo_exp_clock-inversion', signalId: 'clock-inversion',
              symbol: 'XAUUSD', trainingSymbol: 'XAUUSD',
              timestamp: new Date('2026-08-12T10:00:00.000Z'),
              decisionTimestamp: new Date('2026-08-12T10:00:20.000Z'),
              maturedAt: new Date('2026-08-12T10:10:00.000Z')
            }] : []
          })
        })
      })
    })
  };
  const trades = {
    find: () => ({
      select: () => ({ lean: async () => [{
        signalId: 'clock-inversion', symbol: 'XAUUSD', brokerSymbol: 'XAUUSD.raw',
        direction: 'buy', entryPrice: 100, stopLoss: 99, takeProfit: 102,
        openedAt: new Date('2026-08-12T10:00:15.000Z'),
        closedAt: new Date('2026-08-12T10:05:00.000Z'),
        result: 'loss', source: 'demo', strategy: 'unified_learning_canary'
      }] })
    })
  };
  const candles = { find: () => { throw new Error('causally rejected row must not query candles'); } };
  const service = new DemoExperienceService(
    experiences as never, trades as never, candles as never
  );

  const result = await service.learningCanaryEntryReplay(10) as Record<string, any>;
  assert.equal(result.count, 0);
  assert.equal(result.causalJoinCoverage.eligible, 0);
  assert.equal(result.causalJoinCoverage.excluded, 1);
  assert.equal(result.causalJoinCoverage.exclusions.TRADE_OPEN_PRECEDES_DECISION, 1);
});

test('immutable pre-order Signal clock repairs legacy post-order experience timing', async () => {
  const decisionKey = 'decision_clock-fallback';
  const experienceRow = {
    experienceId: 'demo_exp_clock-fallback', signalId: 'clock-fallback',
    decisionKey, symbol: 'XAUUSD', trainingSymbol: 'XAUUSD',
    timestamp: new Date('2026-08-12T10:00:00.000Z'),
    decisionTimestamp: new Date('2026-08-12T10:00:20.000Z'),
    maturedAt: new Date('2026-08-12T10:10:00.000Z')
  };
  const experiences = {
    find: (query: Record<string, any>) => ({
      sort: () => ({
        limit: () => {
          const lean = async () => query.symbol === 'XAUUSD' ? [experienceRow] : [];
          return { lean, select: () => ({ lean }) };
        }
      })
    })
  };
  const tradeRow = {
    signalId: 'clock-fallback', positionId: 'position-clock-fallback', symbol: 'XAUUSD',
    direction: 'buy', entryPrice: 100, stopLoss: 99, takeProfit: 102,
    exitPrice: 99, pnl: -1, rMultiple: -1, result: 'loss',
    openedAt: new Date('2026-08-12T10:00:15.000Z'),
    closedAt: new Date('2026-08-12T10:05:00.000Z'),
    exitReasonCategory: 'initial_stop_loss',
    exitReasonEvidence: {
      schemaVersion: 'mt5-public-exit-reason-v1', source: 'mt5_immutable_exit_deal_history',
      reasonCodes: [4], lastReasonCode: 4, initialStopLoss: 99, finalStopLoss: 99
    },
    auditLineage: { factorSnapshot: { factors: { liquidityCostR: .04 } } }
  };
  let tradeProjection: Record<string, unknown> | null = null;
  const trades = {
    find: () => ({
      select: (projection: Record<string, unknown>) => {
        tradeProjection = projection;
        return { lean: async () => [tradeRow] };
      }
    })
  };
  const candles = {
    find: () => ({
      sort: () => ({ select: () => ({ lean: async () => marketCandles }) })
    })
  };
  const signals = {
    find: () => ({
      select: () => ({ lean: async () => [{
        signalId: 'clock-fallback', decisionKey, symbol: 'XAUUSD',
        createdAt: new Date('2026-08-12T10:00:10.000Z'),
        auditLineage: { lane: 'unified_learning_canary' }
      }] })
    })
  };
  const positions = {
    find: () => ({
      select: () => ({ lean: async () => [{
        positionId: 'position-clock-fallback', signalId: 'clock-fallback',
        symbol: 'XAUUSD', brokerSymbol: 'XAUUSD.raw', auditLineage: {}
      }] })
    })
  };
  const service = new DemoExperienceService(
    experiences as never,
    trades as never,
    candles as never,
    undefined,
    signals as never,
    positions as never
  );

  const feed = await service.learningCanaryFeed(10) as Record<string, any>;
  const experience = feed.experiences[0];
  assert.equal(experience.decisionTimestamp, '2026-08-12T10:00:10.000Z');
  assert.equal(experience.recordedDecisionTimestamp, '2026-08-12T10:00:20.000Z');
  assert.equal(experience.decisionClockSource, 'signal_created_at_fallback_v1');

  const replay = await service.learningCanaryEntryReplay(10) as Record<string, any>;
  assert.equal(replay.count, 1);
  assert.equal(replay.replays[0].decisionTimestamp, '2026-08-12T10:00:10.000Z');
  assert.equal(replay.replays[0].recordedDecisionTimestamp, '2026-08-12T10:00:20.000Z');
  assert.equal(replay.replays[0].decisionClockSource, 'signal_created_at_fallback_v1');
  assert.equal(tradeProjection?.positionId, 1);
  assert.equal(replay.replays[0].tickReplayEvidence.brokerSymbol, 'XAUUSD.raw');
  assert.equal(
    replay.replays[0].tickReplayEvidence.queryBlockers.includes('BROKER_SYMBOL_UNAVAILABLE'),
    false
  );
  assert.equal(replay.causalJoinCoverage.excluded, 0);
});

test('Learning Canary feed keeps stored state and decision clocks distinct with per-symbol coverage', async () => {
  const featureNames = Array.from({ length: 242 }, (_, index) => `feature_${index}`);
  const features = Array.from({ length: 242 }, (_, index) => index / 242);
  const experiences = {
    find: (query: Record<string, any>) => ({
      sort: () => ({
        limit: () => ({
          lean: async () => [{
            experienceId: `demo_exp_${query.symbol}`,
            signalId: `signal_${query.symbol}`,
            decisionKey: `decision_${query.symbol}`,
            symbol: query.symbol,
            trainingSymbol: query.symbol,
            coordinatorBundleId: 'bundle-v1',
            sourceModelVersionsHash: 'a'.repeat(64),
            featureVectorHash: 'b'.repeat(64),
            stateVersion: 'unified-market-v7',
            featureCount: 242,
            trainingScopeContract: 'single-symbol-supervised-v1',
            featureNames,
            features,
            executedAction: 1,
            labelDirection: 1,
            timestamp: new Date('2026-08-12T10:00:00.000Z'),
            decisionTimestamp: new Date('2026-08-12T10:00:05.000Z'),
            closedAt: new Date('2026-08-12T10:10:00.000Z'),
            maturedAt: new Date('2026-08-12T10:10:01.000Z')
          }]
        })
      })
    })
  };
  const service = new DemoExperienceService(experiences as never);
  const result = await service.learningCanaryFeed(10) as Record<string, any>;
  const gold = result.experiences.find((row: Record<string, unknown>) => row.symbol === 'XAUUSD');

  assert.equal(result.count, 5);
  assert.equal(result.coverage.requestedTotal, 10);
  assert.equal(result.coverage.globalNewestOnly, false);
  assert.deepEqual(result.coverage.bySymbol.XAUUSD, { requested: 2, returned: 1 });
  assert.equal(gold.timestamp, '2026-08-12T10:00:00.000Z');
  assert.equal(gold.stateTimestamp, '2026-08-12T10:00:00.000Z');
  assert.equal(gold.decisionTimestamp, '2026-08-12T10:00:05.000Z');
  assert.notEqual(gold.stateTimestamp, gold.decisionTimestamp);
});

test('a dense tick batch fails only its affected rows while later bounded batches still run', async () => {
  const rowCount = 50;
  const experienceRows = Array.from({ length: rowCount }, (_, index) => {
    const open = openedAt + index * 3 * MINUTE;
    return {
      experienceId: `demo_exp_dense-${index}`,
      signalId: `dense-${index}`,
      symbol: 'XAUUSD', trainingSymbol: 'XAUUSD',
      timestamp: new Date(open - 15_000),
      decisionTimestamp: new Date(open - 5_000),
      maturedAt: new Date(open + 6 * MINUTE)
    };
  });
  const experiences = {
    find: (query: Record<string, any>) => ({
      sort: () => ({
        limit: () => ({
          select: () => ({ lean: async () => query.symbol === 'XAUUSD' ? experienceRows : [] })
        })
      })
    })
  };
  const tradeRows = Array.from({ length: rowCount }, (_, index) => {
    const open = openedAt + index * 3 * MINUTE;
    return {
      signalId: `dense-${index}`, symbol: 'XAUUSD', brokerSymbol: 'XAUUSD.raw',
      direction: 'buy', entryPrice: 100, stopLoss: 99, takeProfit: 102,
      exitPrice: 99, pnl: -1, rMultiple: -1, result: 'loss',
      openedAt: new Date(open), closedAt: new Date(open + 5 * MINUTE),
      exitReasonCategory: 'initial_stop_loss',
      exitReasonEvidence: {
        schemaVersion: 'mt5-public-exit-reason-v1', source: 'mt5_immutable_exit_deal_history',
        reasonCodes: [4], lastReasonCode: 4, initialStopLoss: 99, finalStopLoss: 99
      },
      auditLineage: { factorSnapshot: { factors: { liquidityCostR: .04 } } }
    };
  });
  const trades = {
    find: () => ({ select: () => ({ lean: async () => tradeRows }) })
  };
  const denseCandles = Array.from({ length: 260 }, (_, index) => {
    const at = openedAt - 25 * MINUTE - 15_000 + index * MINUTE;
    return {
      timestamp: new Date(at), eventTime: new Date(at),
      availableTime: new Date(at + MINUTE), processingTime: new Date(at + MINUTE),
      open: 100, high: 100.2, low: 99.8, close: 100, spread: 10,
      isClosed: true, schemaVersion: 'market-observation-v2', source: 'MT5'
    };
  });
  const candles = {
    find: () => ({
      sort: () => ({ select: () => ({ lean: async () => denseCandles }) })
    })
  };
  let tickCalls = 0;
  const overflowTick = {
    tickKey: 'a'.repeat(64), symbol: 'XAUUSD', brokerSymbol: 'XAUUSD.raw',
    eventTime: new Date(openedAt), bid: 100, ask: 100.1
  };
  const ticks = {
    find: () => ({
      sort: () => ({
        limit: () => ({
          select: () => ({
            lean: async () => {
              tickCalls += 1;
              return tickCalls === 1 ? Array(20_001).fill(overflowTick) : [];
            }
          })
        })
      })
    })
  };
  const service = new DemoExperienceService(
    experiences as never, trades as never, candles as never, ticks as never
  );
  const result = await service.learningCanaryEntryReplay(250) as Record<string, any>;
  const early = result.replays.find((row: Record<string, unknown>) => row.signalId === 'dense-0');
  const late = result.replays.find((row: Record<string, unknown>) => row.signalId === 'dense-49');

  assert.ok(tickCalls >= 3, 'later bounded batches must execute after one dense overflow');
  assert.equal(result.tickQueryCoverage.overflowedBatches, 1);
  assert.equal(result.tickQueryCoverage.oneBatchOverflowStopsLaterBatches, false);
  assert.ok(early.tickReplayEvidence.queryBlockers.includes('TICK_BATCH_RESULT_GUARD_EXCEEDED'));
  assert.equal(late.tickReplayEvidence.queryBlockers.includes('TICK_BATCH_RESULT_GUARD_EXCEEDED'), false);
});

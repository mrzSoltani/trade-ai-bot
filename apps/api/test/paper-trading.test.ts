import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ExitLearningObservationSchema,
  OrderSchema,
  PositionSchema,
  TradeSchema
} from '../src/database/schemas';
import {
  PaperTradingService,
  balancedLatestExitLearningRecords,
  candidatePaperApiEnvironmentReasons,
  candidatePaperRiskLimits,
  paperExitLearningState,
  paperExitProtectionGeometry,
  paperExitDecision,
  paperRiskSnapshot,
  type OpenPaperPositionDto
} from '../src/paper/paper-trading.module';

test('exit-learning window keeps recent data and caps long positions deterministically', () => {
  const records = [
    ...Array.from({ length: 10 }, (_, index) => ({
      observationKey: `old-long-${index}`,
      positionId: 'old-long',
      observedAt: new Date(`2026-01-01T00:${String(index).padStart(2, '0')}:00.000Z`),
      maturedAt: new Date('2026-01-01T01:00:00.000Z')
    })),
    ...Array.from({ length: 10 }, (_, index) => ({
      observationKey: `new-long-${index}`,
      positionId: 'new-long',
      observedAt: new Date(`2026-01-02T00:${String(index).padStart(2, '0')}:00.000Z`),
      maturedAt: new Date('2026-01-02T01:00:00.000Z')
    })),
    {
      observationKey: 'new-short-0',
      positionId: 'new-short',
      observedAt: new Date('2026-01-03T00:00:00.000Z'),
      maturedAt: new Date('2026-01-03T01:00:00.000Z')
    }
  ];
  const selected = balancedLatestExitLearningRecords(records, 7, 3);
  assert.equal(
    Math.max(
      ...['old-long', 'new-long'].map((positionId) =>
        selected.filter((record) => record.positionId === positionId).length
      )
    ),
    3
  );
  assert.ok(selected.some((record) => record.observationKey === 'old-long-0'));
  assert.ok(selected.some((record) => record.observationKey === 'old-long-9'));
  assert.equal(selected.at(-1)?.observationKey, 'new-short-0');
  assert.deepEqual(
    balancedLatestExitLearningRecords(records, 7, 3)
      .map((record) => record.observationKey),
    selected.map((record) => record.observationKey)
  );
});

test('complete-path exit replay drops an oldest episode instead of slicing it', () => {
  const records = [
    ...Array.from({ length: 4 }, (_, index) => ({
      observationKey: `old-${index}`,
      positionId: 'old',
      observedAt: new Date(`2026-01-01T00:0${index}:00.000Z`),
      maturedAt: new Date('2026-01-01T01:00:00.000Z')
    })),
    ...Array.from({ length: 4 }, (_, index) => ({
      observationKey: `new-${index}`,
      positionId: 'new',
      observedAt: new Date(`2026-01-02T00:0${index}:00.000Z`),
      maturedAt: new Date('2026-01-02T01:00:00.000Z')
    }))
  ];
  const selected = balancedLatestExitLearningRecords(records, 6, 60, true);
  assert.deepEqual(
    [...new Set(selected.map((record) => record.positionId))],
    ['new']
  );
  assert.equal(selected.length, 4);
});

const query = <T>(value: T): any => {
  const result: any = {
    lean: async () => value,
    sort: () => result,
    limit: () => result
  };
  return result;
};

const runtimeValues = {
  accountRiskPerTrade: .01,
  minTradeConfidence: .7,
  maxOpenPositions: 4,
  maxTradesPerDay: 100,
  maxConsecutiveLosses: 10,
  maxDailyDrawdown: .5,
  maxTotalDrawdown: .8
};

const config = {
  get: (key: string): unknown => ({
    PAPER_TRADING_ENABLED: true,
    BACKTEST_INITIAL_BALANCE: 10_000,
    PAPER_STOP_ATR_MULTIPLIER: .75,
    PAPER_TARGET_ATR_MULTIPLIER: 1.5,
    MINIMUM_EFFECTIVE_RISK_REWARD: 2,
    PAPER_MAX_HOLD_MINUTES: 30,
    MAX_SPREAD_EURUSD_POINTS: 25,
    NEWS_BLACKOUT_BEFORE_MINUTES: 15,
    NEWS_BLACKOUT_AFTER_MINUTES: 15
  } as Record<string, unknown>)[key]
};

test('exit learner requires one exact training symbol before database sampling', async () => {
  let observedFilter: Record<string, unknown> | null = null;
  const exitLearningObservations = {
    find: (filter: Record<string, unknown>) => {
      observedFilter = filter;
      return query([]);
    }
  };
  const service = new PaperTradingService(
    {} as any,
    {} as any,
    {} as any,
    {} as any,
    {} as any,
    {} as any,
    {} as any,
    config as any,
    { values: () => runtimeValues } as any,
    exitLearningObservations as any
  );

  const missing = await service.exitLearningDataset(1_000);
  assert.equal(missing.ready, false);
  assert.equal(missing.trainingSymbol, null);
  assert.deepEqual(missing.reasons, ['EXIT_POLICY_TRAINING_SYMBOL_REQUIRED']);
  assert.equal(observedFilter, null);

  const result = await service.exitLearningDataset(1_000, 'xauusd');
  assert.equal(result.trainingSymbol, 'XAUUSD');
  assert.equal(result.trainingScopeContractVersion, 'single-symbol-exit-policy-v1');
  assert.deepEqual((observedFilter as Record<string, unknown>).symbol, 'XAUUSD');
  assert.deepEqual(result.rows, []);
});

const dto: OpenPaperPositionDto = {
  decisionKey: 'unified:unified-market-v4:bundle-1:EURUSD:2026-07-22T12:00:00.000Z',
  signalId: 'signal-1',
  symbol: 'EURUSD',
  direction: 'buy',
  timestamp: '2026-07-22T12:00:00.000Z',
  price: 1.1,
  atr: .001,
  spreadPoints: 10,
  confidence: .82,
  modelVersions: {}
};

test('paper schemas enforce unique decision and close keys only for paper records', () => {
  const hasPartialUnique = (indexes: ReturnType<typeof PositionSchema.indexes>, field: string): boolean => indexes.some(([keys, options]) =>
    keys.source === 1
    && keys[field] === 1
    && options.unique === true
    && Boolean(options.partialFilterExpression)
  );
  assert.equal(hasPartialUnique(OrderSchema.indexes(), 'paperDecisionKey'), true);
  assert.equal(hasPartialUnique(PositionSchema.indexes(), 'paperDecisionKey'), true);
  assert.equal(hasPartialUnique(TradeSchema.indexes(), 'paperDecisionKey'), true);
  assert.equal(hasPartialUnique(TradeSchema.indexes(), 'positionId'), true);
  assert.ok(PositionSchema.path('lastMarkedCandleTime'));
  assert.ok(PositionSchema.path('requestedRiskBudget'));
  assert.ok(PositionSchema.path('maxFavorableR'));
  assert.ok(PositionSchema.path('maxFavorableAt'));
  assert.ok(PositionSchema.path('maxAdverseAt'));
  assert.ok(PositionSchema.path('grossUnrealizedPnl'));
  assert.ok(PositionSchema.path('estimatedExitTransactionCosts'));
  assert.ok(TradeSchema.path('peakToExitGivebackR'));
  assert.ok(TradeSchema.path('peakUnrealizedPnl'));
  assert.ok(TradeSchema.path('troughUnrealizedPnl'));
  assert.ok(TradeSchema.path('maxFavorableAt'));
  assert.ok(TradeSchema.path('maxAdverseAt'));
  assert.ok(ExitLearningObservationSchema.path('hypotheticalExitR'));
  assert.ok(ExitLearningObservationSchema.path('swapPnl'));
  assert.ok(ExitLearningObservationSchema.path('currentStateAvailable'));
  assert.ok(ExitLearningObservationSchema.path('currentFeatureNames'));
  assert.ok(ExitLearningObservationSchema.path('currentFeatures'));
  assert.ok(ExitLearningObservationSchema.path('currentFeatureVectorHash'));
  assert.ok(ExitLearningObservationSchema.path('currentStateExecutionAuthority'));
  assert.ok(ExitLearningObservationSchema.path('tickDynamicsAvailable'));
  assert.ok(ExitLearningObservationSchema.path('tickSignedMoveImbalance'));
  assert.ok(ExitLearningObservationSchema.path('tickMidRealizedVolatility'));
});

test('paper exit uses the adverse candle open after a gap through stop', () => {
  const expiresAt = new Date('2026-07-22T12:30:00.000Z');
  const buy = paperExitDecision(
    { direction: 'buy', stopLoss: 99, takeProfit: 102, expiresAt },
    { open: 96, high: 97, low: 95, close: 96 },
    new Date('2026-07-22T12:01:00.000Z')
  );
  const sell = paperExitDecision(
    { direction: 'sell', stopLoss: 101, takeProfit: 98, expiresAt },
    { open: 104, high: 105, low: 103, close: 104 },
    new Date('2026-07-22T12:01:00.000Z')
  );
  assert.deepEqual(buy, { reason: 'stop_loss', rawExit: 96 });
  assert.deepEqual(sell, { reason: 'stop_loss', rawExit: 104 });
});

test('paper exit treats an ambiguous OHLC candle as a stop, not a target', () => {
  const exit = paperExitDecision(
    { direction: 'buy', stopLoss: 99, takeProfit: 102, expiresAt: new Date('2026-07-22T12:30:00.000Z') },
    { open: 100, high: 103, low: 98, close: 101 },
    new Date('2026-07-22T12:01:00.000Z')
  );
  assert.deepEqual(exit, { reason: 'stop_loss', rawExit: 99 });
});

test('paper exit converts midpoint OHLC to executable bid/ask before barriers', () => {
  const position = {
    direction: 'buy',
    stopLoss: 99.5,
    takeProfit: 101.5,
    expiresAt: new Date('2026-07-22T12:30:00.000Z')
  };
  // With a 0.2 price spread, the bid high is 101.5 and therefore hits the
  // target.  Comparing the midpoint high directly would miss it.
  const target = paperExitDecision(
    position,
    { open: 100, high: 101.6, low: 100, close: 101 },
    new Date('2026-07-22T12:01:00.000Z'),
    0.2
  );
  assert.deepEqual(target, { reason: 'take_profit', rawExit: 101.5 });

  const stopped = paperExitDecision(
    { ...position, takeProfit: 110 },
    { open: 100, high: 100.5, low: 99.6, close: 100 },
    new Date('2026-07-22T12:01:00.000Z'),
    0.2
  );
  assert.deepEqual(stopped, { reason: 'stop_loss', rawExit: 99.5 });
});

test('time exit returns an executable quote so close does not charge spread twice', () => {
  const exit = paperExitDecision(
    {
      direction: 'buy',
      stopLoss: 90,
      takeProfit: 110,
      expiresAt: new Date('2026-07-22T12:01:00.000Z')
    },
    { open: 100, high: 101, low: 99, close: 100.5 },
    new Date('2026-07-22T12:01:00.000Z'),
    .2
  );
  assert.deepEqual(exit, { reason: 'time_exit', rawExit: 100.4 });
});

test('exit learning requires multi-bar weakness before protecting profit', () => {
  const base = {
    symbol: 'XAUUSD',
    direction: 'buy',
    lot: 1,
    entryPrice: 100,
    stopLoss: 99,
    initialRisk: 100,
    maxFavorableR: 1.2,
    maxAdverseR: 0,
    lastExecutableClose: 100.9,
    consecutiveWeakBars: 0,
    momentumEwmaR: .1
  };
  const first = paperExitLearningState(
    base,
    { open: 100.9, high: 101, low: 100.55, close: 100.6 },
    0
  );
  assert.equal(first.consecutiveWeakBars, 1);
  assert.equal(first.recommendation, 'hold');

  const second = paperExitLearningState(
    {
      ...base,
      lastExecutableClose: first.executableClose,
      consecutiveWeakBars: first.consecutiveWeakBars,
      momentumEwmaR: first.momentumEwmaR
    },
    { open: 100.6, high: 100.7, low: 100.35, close: 100.5 },
    0
  );
  assert.equal(second.consecutiveWeakBars, 2);
  assert.equal(second.recommendation, 'protect_profit_exit');
  assert.ok(second.givebackR >= .4);
  assert.ok(second.currentR > 0);
});

test('exit learning is directionally symmetric for a profitable short', () => {
  const state = paperExitLearningState(
    {
      symbol: 'XAUUSD',
      direction: 'sell',
      lot: 1,
      entryPrice: 100,
      stopLoss: 101,
      initialRisk: 100,
      maxFavorableR: 1.2,
      maxAdverseR: 0,
      lastExecutableClose: 99.35,
      consecutiveWeakBars: 1,
      momentumEwmaR: -.1
    },
    { open: 99.35, high: 99.65, low: 99.3, close: 99.55 },
    0
  );
  assert.equal(state.consecutiveWeakBars, 2);
  assert.equal(state.recommendation, 'protect_profit_exit');
  assert.ok(Math.abs(state.currentR - .45) < 1e-12);
});

test('exit learning never protects a losing trade merely because momentum is weak', () => {
  const state = paperExitLearningState(
    {
      symbol: 'XAUUSD',
      direction: 'buy',
      lot: 1,
      entryPrice: 100,
      stopLoss: 99,
      initialRisk: 100,
      maxFavorableR: 1.1,
      lastExecutableClose: 100.1,
      consecutiveWeakBars: 4,
      momentumEwmaR: -.2
    },
    { open: 100.1, high: 100.2, low: 99.7, close: 99.8 },
    0
  );
  assert.ok(state.currentR < 0);
  assert.equal(state.recommendation, 'hold');
});

test('paper trailing geometry stays normalized by immutable initial stop risk', () => {
  const geometry = paperExitProtectionGeometry(
    {
      direction: 'buy',
      entryPrice: 100,
      initialStopLoss: 99,
      // Stop has already tightened above breakeven. It must be +0.4R, not
      // collapse to +1 because the current stop was used as denominator.
      stopLoss: 100.4,
      takeProfit: 102
    },
    101
  );
  assert.equal(geometry.initialRiskPrice, 1);
  assert.ok(Math.abs(geometry.currentStopR - .4) < 1e-12);
  assert.ok(Math.abs(geometry.distanceToStopR - .6) < 1e-12);
  assert.equal(geometry.distanceToTargetR, 1);
});

test('paper risk uses peak equity, open loss and entry-time daily activity', () => {
  const snapshot = paperRiskSnapshot(
    10_000,
    [
      { openedAt: '2026-07-21T10:00:00Z', closedAt: '2026-07-21T11:00:00Z', pnl: 1_000, result: 'win' },
      { openedAt: '2026-07-22T09:00:00Z', closedAt: '2026-07-22T09:30:00Z', pnl: -200, result: 'loss' },
      { openedAt: '2026-07-22T10:00:00Z', closedAt: '2026-07-22T10:30:00Z', pnl: -100, result: 'loss' }
    ],
    [
      { openedAt: '2026-07-22T11:00:00Z', unrealizedPnl: -700 },
      { openedAt: '2026-07-21T23:00:00Z', unrealizedPnl: -100 }
    ],
    new Date('2026-07-22T12:00:00Z')
  );

  assert.equal(snapshot.peakEquity, 11_000);
  assert.equal(snapshot.currentEquity, 9_900);
  assert.equal(snapshot.dayStartEquity, 11_000);
  assert.equal(snapshot.dayPeakEquity, 11_000);
  assert.equal(snapshot.todayOpenedCount, 3);
  assert.equal(snapshot.consecutiveLosses, 2);
  assert.equal(snapshot.unrealizedPnl, -800);
  assert.ok(Math.abs(snapshot.totalDrawdown - .1) < 1e-12);
  assert.ok(Math.abs(snapshot.dailyDrawdown - .1) < 1e-12);
});

test('paper mark cannot use the entry candle or an older candle', async () => {
  const position = {
    _id: 'paper-position-entry-candle',
    positionId: 'paper-position-entry-candle',
    symbol: 'EURUSD',
    direction: 'buy',
    lot: .1,
    entryPrice: 1.1,
    stopLoss: 1.099,
    takeProfit: 1.102,
    openedAt: new Date('2026-07-22T12:00:00.000Z'),
    source: 'paper',
    status: 'open'
  };
  let closeClaims = 0;
  let updates = 0;
  const positions = {
    updateMany: async () => ({ modifiedCount: 0 }),
    find: () => query([position]),
    findOneAndUpdate: () => {
      closeClaims += 1;
      return query(position);
    },
    updateOne: async () => {
      updates += 1;
      return { modifiedCount: 1 };
    }
  };
  const service = new PaperTradingService(
    {} as any,
    {} as any,
    positions as any,
    {} as any,
    {} as any,
    {} as any,
    {} as any,
    config as any,
    {} as any
  );

  const result = await service.mark({
    symbol: 'EURUSD',
    timestamp: '2026-07-22T12:00:00.000Z',
    open: 1.1,
    high: 1.103,
    low: 1.098,
    close: 1.1,
    spreadPoints: 0
  });

  assert.deepEqual(result.closed, []);
  assert.deepEqual(result.updated, []);
  assert.deepEqual(result.ignored, ['paper-position-entry-candle']);
  assert.equal(closeClaims, 0);
  assert.equal(updates, 0);
});

test('candidate-paper configuration is demo-only and has independent bounded risk limits', () => {
  const values: Record<string, unknown> = {
    UNIFIED_CANDIDATE_PAPER_ENABLED: true,
    TRADING_MODE: 'demo',
    LIVE_TRADING_ENABLED: false,
    UNIFIED_CANDIDATE_PAPER_INITIAL_BALANCE: '25000',
    UNIFIED_CANDIDATE_PAPER_RISK_PER_TRADE: '.002',
    UNIFIED_CANDIDATE_PAPER_MAX_OPEN_POSITIONS: '12',
    UNIFIED_CANDIDATE_PAPER_MAX_TRADES_PER_DAY: '200',
    UNIFIED_CANDIDATE_PAPER_MAX_CONSECUTIVE_LOSSES: '50',
    UNIFIED_CANDIDATE_PAPER_MAX_DAILY_DRAWDOWN: '.25',
    UNIFIED_CANDIDATE_PAPER_MAX_TOTAL_DRAWDOWN: '.5',
    UNIFIED_CANDIDATE_PAPER_MAX_HOLD_MINUTES: '30'
  };
  const reader = { get: (key: string, fallback?: unknown) => values[key] ?? fallback };
  assert.deepEqual(candidatePaperApiEnvironmentReasons(reader), []);
  assert.deepEqual(candidatePaperRiskLimits(reader), {
    initialBalance: 25_000,
    riskPerTrade: .002,
    maxOpenPositions: 12,
    maxTradesPerDay: 200,
    maxConsecutiveLosses: 50,
    maxDailyDrawdown: .25,
    maxTotalDrawdown: .5,
    maxHoldMinutes: 30
  });

  values.TRADING_MODE = 'live';
  values.LIVE_TRADING_ENABLED = true;
  assert.deepEqual(candidatePaperApiEnvironmentReasons(reader), [
    'CANDIDATE_PAPER_REQUIRES_DEMO_MODE',
    'CANDIDATE_PAPER_BLOCKED_WHEN_LIVE_ENABLED'
  ]);
});

test('candidate-paper opens an isolated auditable position without MT5 permission', async () => {
  const candidateDto: OpenPaperPositionDto = {
    ...dto,
    decisionKey: 'unified:unified-market-v6:bundle-candidate:EURUSD:2026-07-22T12:01:00.000Z:candidate_paper',
    signalId: 'candidate-signal-1',
    strategy: 'unified_candidate',
    bundleId: 'bundle-candidate',
    timestamp: '2026-07-22T12:01:00.000Z',
    confidence: .22,
    directionalMass: .32,
    conditionalConfidence: .6875,
    unconditionalDirectionProbability: .22,
    confidenceBasis: 'unconditional_direction_probability'
  };
  let capturedPosition: Record<string, any> | undefined;
  let capturedOrder: Record<string, any> | undefined;
  const signals = {
    findOne: () => query({
      signalId: candidateDto.signalId,
      symbol: candidateDto.symbol,
      strategy: candidateDto.strategy,
      direction: candidateDto.direction,
      confidence: candidateDto.confidence,
      directionalMass: candidateDto.directionalMass,
      conditionalConfidence: candidateDto.conditionalConfidence,
      unconditionalDirectionProbability: candidateDto.unconditionalDirectionProbability,
      confidenceBasis: candidateDto.confidenceBasis
    })
  };
  const positions = {
    exists: async () => false,
    countDocuments: async () => 0,
    find: () => query([]),
    updateOne: async (_filter: unknown, update: Record<string, any>) => {
      capturedPosition = update.$setOnInsert;
      return { upsertedCount: 1 };
    },
    deleteOne: async () => ({ deletedCount: 1 })
  };
  const trades = {
    exists: async () => false,
    find: () => query([])
  };
  const orders = {
    updateOne: async (_filter: unknown, update: Record<string, any>) => {
      capturedOrder = update.$setOnInsert;
      return { upsertedCount: 1 };
    }
  };
  const values: Record<string, unknown> = {
    ...Object.fromEntries([
      ['PAPER_TRADING_ENABLED', true],
      ['BACKTEST_INITIAL_BALANCE', 10_000],
      ['PAPER_STOP_ATR_MULTIPLIER', .75],
      ['PAPER_TARGET_ATR_MULTIPLIER', 1.5],
      ['MINIMUM_EFFECTIVE_RISK_REWARD', 2],
      ['MAX_SPREAD_EURUSD_POINTS', 25],
      ['NEWS_BLACKOUT_BEFORE_MINUTES', 15],
      ['NEWS_BLACKOUT_AFTER_MINUTES', 15]
    ]),
    UNIFIED_CANDIDATE_PAPER_ENABLED: true,
    TRADING_MODE: 'demo',
    LIVE_TRADING_ENABLED: false,
    UNIFIED_CANDIDATE_PAPER_MIN_DIRECTIONAL_MASS: .20,
    UNIFIED_CANDIDATE_PAPER_MIN_CONDITIONAL_CONFIDENCE: .56,
    UNIFIED_CANDIDATE_PAPER_MIN_DIRECTIONAL_MARGIN: .03,
    UNIFIED_CANDIDATE_PAPER_INITIAL_BALANCE: 10_000,
    UNIFIED_CANDIDATE_PAPER_RISK_PER_TRADE: .001,
    UNIFIED_CANDIDATE_PAPER_MAX_OPEN_POSITIONS: 8,
    UNIFIED_CANDIDATE_PAPER_MAX_TRADES_PER_DAY: 200,
    UNIFIED_CANDIDATE_PAPER_MAX_CONSECUTIVE_LOSSES: 50,
    UNIFIED_CANDIDATE_PAPER_MAX_DAILY_DRAWDOWN: .25,
    UNIFIED_CANDIDATE_PAPER_MAX_TOTAL_DRAWDOWN: .5,
    UNIFIED_CANDIDATE_PAPER_MAX_HOLD_MINUTES: 30
  };
  const candidateConfig = { get: (key: string, fallback?: unknown) => values[key] ?? fallback };
  const service = new PaperTradingService(
    signals as any,
    orders as any,
    positions as any,
    trades as any,
    { create: async () => undefined } as any,
    { exists: async () => false } as any,
    { countDocuments: async () => 0 } as any,
    candidateConfig as any,
    { values: async () => runtimeValues } as any
  );

  const result = await service.open(candidateDto);
  assert.equal(result.accepted, true);
  assert.equal(result.lane, 'candidate_paper');
  assert.equal(result.riskGuardAllowed, false);
  assert.equal(result.mt5OrderAllowed, false);
  assert.equal(capturedPosition?.strategy, 'unified_candidate');
  assert.equal(capturedPosition?.auditLineage?.lane, 'candidate_paper');
  assert.equal(capturedPosition?.auditLineage?.mt5OrderAllowed, false);
  assert.equal(capturedOrder?.auditLineage?.riskGuardAllowed, false);
});

test('candidate-paper does not pyramid correlated positions on one symbol', async () => {
  const candidateDto: OpenPaperPositionDto = {
    ...dto,
    decisionKey: 'unified:unified-market-v6:bundle-candidate:EURUSD:2026-07-22T12:02:00.000Z:candidate_paper',
    signalId: 'candidate-signal-2',
    strategy: 'unified_candidate',
    bundleId: 'bundle-candidate',
    timestamp: '2026-07-22T12:02:00.000Z',
    confidence: .22,
    directionalMass: .32,
    conditionalConfidence: .6875,
    unconditionalDirectionProbability: .22,
    confidenceBasis: 'unconditional_direction_probability'
  };
  const signals = {
    findOne: () => query({
      signalId: candidateDto.signalId,
      symbol: candidateDto.symbol,
      strategy: candidateDto.strategy,
      direction: candidateDto.direction,
      confidence: candidateDto.confidence,
      directionalMass: candidateDto.directionalMass,
      conditionalConfidence: candidateDto.conditionalConfidence,
      unconditionalDirectionProbability: candidateDto.unconditionalDirectionProbability,
      confidenceBasis: candidateDto.confidenceBasis
    })
  };
  const positions = {
    exists: async (filter: Record<string, any>) =>
      filter.symbol === candidateDto.symbol && filter.status?.$in === undefined
        ? false
        : filter.symbol === candidateDto.symbol && Array.isArray(filter.status?.$in),
    countDocuments: async () => 1,
    find: () => query([])
  };
  const trades = { exists: async () => false, find: () => query([]) };
  const values: Record<string, unknown> = {
    PAPER_TRADING_ENABLED: true,
    BACKTEST_INITIAL_BALANCE: 10_000,
    MINIMUM_EFFECTIVE_RISK_REWARD: 2,
    MAX_SPREAD_EURUSD_POINTS: 25,
    NEWS_BLACKOUT_BEFORE_MINUTES: 15,
    NEWS_BLACKOUT_AFTER_MINUTES: 15,
    UNIFIED_CANDIDATE_PAPER_ENABLED: true,
    TRADING_MODE: 'demo',
    LIVE_TRADING_ENABLED: false,
    UNIFIED_CANDIDATE_PAPER_MIN_DIRECTIONAL_MASS: .20,
    UNIFIED_CANDIDATE_PAPER_MIN_CONDITIONAL_CONFIDENCE: .56,
    UNIFIED_CANDIDATE_PAPER_MIN_DIRECTIONAL_MARGIN: .03,
    UNIFIED_CANDIDATE_PAPER_MAX_OPEN_POSITIONS: 8,
    UNIFIED_CANDIDATE_PAPER_MAX_TRADES_PER_DAY: 200,
    UNIFIED_CANDIDATE_PAPER_MAX_CONSECUTIVE_LOSSES: 50,
    UNIFIED_CANDIDATE_PAPER_MAX_DAILY_DRAWDOWN: .25,
    UNIFIED_CANDIDATE_PAPER_MAX_TOTAL_DRAWDOWN: .5,
    UNIFIED_CANDIDATE_PAPER_MAX_HOLD_MINUTES: 30
  };
  const service = new PaperTradingService(
    signals as any,
    {} as any,
    positions as any,
    trades as any,
    { create: async () => undefined } as any,
    { exists: async () => false } as any,
    { countDocuments: async () => 0 } as any,
    { get: (key: string, fallback?: unknown) => values[key] ?? fallback } as any,
    { values: async () => runtimeValues } as any
  );

  const result = await service.open(candidateDto);
  assert.equal(result.accepted, false);
  assert.equal(result.blocked, true);
  assert.ok((result.reasons as string[]).includes('CANDIDATE_SYMBOL_POSITION_ALREADY_OPEN'));
});

test('concurrent paper opens atomically create one position and one order', async () => {
  let positionClaims = 0;
  let orderUpserts = 0;
  const signals = { findOne: () => query({ signalId: dto.signalId, symbol: dto.symbol, direction: dto.direction, confidence: dto.confidence }) };
  const positions = {
    exists: async () => false,
    countDocuments: async () => 0,
    find: () => query([]),
    updateOne: async () => ({ upsertedCount: positionClaims++ === 0 ? 1 : 0 }),
    deleteOne: async () => ({ deletedCount: 1 })
  };
  const orders = {
    updateOne: async () => {
      orderUpserts += 1;
      return { upsertedCount: 1 };
    }
  };
  const trades = {
    exists: async () => false,
    find: () => query([])
  };
  const service = new PaperTradingService(
    signals as any,
    orders as any,
    positions as any,
    trades as any,
    { create: async () => undefined } as any,
    { exists: async () => false } as any,
    { countDocuments: async () => 0 } as any,
    config as any,
    { values: async () => runtimeValues } as any
  );

  const results = await Promise.all([service.open(dto), service.open(dto)]);
  assert.equal(results.filter((result) => result.accepted === true).length, 1);
  assert.equal(results.filter((result) => result.idempotent === true).length, 1);
  assert.equal(positionClaims, 2);
  assert.equal(orderUpserts, 1);
});

test('concurrent marks claim closing once and upsert a single paper trade', async () => {
  const position = {
    _id: 'mongo-position-1',
    positionId: 'paper-pos-1',
    orderId: 'paper-order-1',
    signalId: 'signal-1',
    paperDecisionKey: dto.decisionKey,
    symbol: 'EURUSD',
    direction: 'buy',
    lot: .1,
    entryPrice: 1.1,
    stopLoss: 1.099,
    takeProfit: 1.102,
    openedAt: new Date('2026-07-22T12:00:00.000Z'),
    expiresAt: new Date('2026-07-22T12:30:00.000Z'),
    initialRisk: 10,
    source: 'paper',
    status: 'open'
  };
  let claimed = false;
  let tradeUpserts = 0;
  let closedUpdates = 0;
  let capturedTrade: Record<string, any> | undefined;
  const positions = {
    updateMany: async () => ({ modifiedCount: 0 }),
    find: () => query([position]),
    findOneAndUpdate: () => {
      const value = claimed ? null : { ...position, status: 'closing' };
      claimed = true;
      return query(value);
    },
    updateOne: async (_filter: unknown, update: Record<string, any>) => {
      if (update.$set?.status === 'closed') closedUpdates += 1;
      return { modifiedCount: 1 };
    }
  };
  const trades = {
    updateOne: async (_filter: unknown, update: Record<string, any>) => {
      tradeUpserts += 1;
      capturedTrade = update.$setOnInsert;
      return { upsertedCount: 1 };
    }
  };
  const service = new PaperTradingService(
    {} as any,
    { findOne: () => query({ orderId: 'paper-order-1' }) } as any,
    positions as any,
    trades as any,
    {} as any,
    {} as any,
    {} as any,
    config as any,
    {} as any
  );
  const candle = {
    symbol: 'EURUSD',
    timestamp: '2026-07-22T12:01:00.000Z',
    open: 1.097,
    high: 1.098,
    low: 1.096,
    close: 1.097,
    spreadPoints: 0
  };

  const results = await Promise.all([service.mark(candle), service.mark(candle)]);
  assert.equal(results.flatMap((result) => result.closed as string[]).length, 1);
  assert.equal(tradeUpserts, 1);
  assert.equal(closedUpdates, 1);
  assert.ok(Number(capturedTrade?.exitPrice) < candle.open);
  assert.equal(capturedTrade?.reason, 'stop_loss');
});

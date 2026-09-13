import 'reflect-metadata';
import assert from 'node:assert/strict';
import test from 'node:test';
import { model, models } from 'mongoose';
import { DemoExperienceSchema } from '../src/database/schemas';
import { buildDemoReliabilityMetrics, calculateBrokerDemoMaturity, calculateDemoMaturity, DemoExperienceService, normalizeDemoProbabilities, resolveActualCostReturn } from '../src/experiences/demo-experience.module';

test('keeps the market label separate from the executed-action reward', () => {
  const buy = calculateDemoMaturity(100, 101, 1, .002);
  const sell = calculateDemoMaturity(100, 101, -1, .002);
  const down = calculateDemoMaturity(100, 99, -1, .002);
  const flat = calculateDemoMaturity(100, 100.1, 0, .002);

  assert.ok(Math.abs(buy.marketReturn - .01) < 1e-12);
  assert.ok(Math.abs(buy.rewardReturn - .008) < 1e-12);
  assert.equal(buy.labelDirection, 1);
  assert.ok(Math.abs(sell.rewardReturn + .012) < 1e-12);
  assert.equal(sell.labelDirection, 1);
  assert.ok(Math.abs(down.rewardReturn - .008) < 1e-12);
  assert.equal(down.labelDirection, -1);
  assert.equal(flat.labelDirection, 0);
  assert.equal(flat.rewardReturn, -.002);
});

test('broker executable fills keep cost provenance without subtracting it twice', () => {
  const buy = calculateBrokerDemoMaturity(100, 101, 1, .002);
  const sell = calculateBrokerDemoMaturity(100, 99, -1, .002);

  assert.ok(Math.abs(buy.marketReturn - .01) < 1e-12);
  assert.ok(Math.abs(buy.rewardReturn - .01) < 1e-12);
  assert.equal(buy.actualCostReturn, .002);
  assert.equal(buy.totalCostReturn, .002);
  assert.equal(buy.costAppliedToRewardReturn, 0);
  assert.equal(buy.returnSemantics, 'broker_executable_fill_price_cost_embedded_v1');
  assert.equal(buy.labelDirection, 1);
  assert.ok(Math.abs(sell.rewardReturn - .01) < 1e-12);
  assert.equal(sell.labelDirection, -1);
});

test('accepts only an exact normalized three-action probability map', () => {
  assert.deepEqual(normalizeDemoProbabilities({ '-1': .1, '0': .2, '1': .7 }), { '-1': .1, '0': .2, '1': .7 });
  assert.throws(() => normalizeDemoProbabilities({ '-1': .1, '0': .2, '1': .7, debug: 0 }), /PROBABILITY_KEYS_INVALID/);
  assert.throws(() => normalizeDemoProbabilities({ '-1': .1, '0': .2, '1': .4 }), /PROBABILITY_SUM_INVALID/);
});

test('prefers broker cost returns and otherwise uses the bounded estimate', () => {
  const broker = resolveActualCostReturn({ commission_return: .0002, slippage_cost_return: .0001 }, .001);
  assert.equal(broker.source, 'broker');
  assert.ok(Math.abs(broker.value - .0003) < 1e-12);
  assert.deepEqual(resolveActualCostReturn({}, .001), { value: .001, source: 'estimated' });
  assert.deepEqual(resolveActualCostReturn({}, 0), { value: 0, source: 'zero' });
});

test('Demo reliability reports actual closed broker outcomes without overstating a small sample', () => {
  const result = buildDemoReliabilityMetrics([
    { strategy: 'unified_candidate', executionStatus: 'closed', realizedPnl: 12, rewardReturn: .001, executedAction: 1, labelDirection: 1 },
    { strategy: 'unified_candidate', executionStatus: 'closed', realizedPnl: -5, rewardReturn: -.0005, executedAction: -1, labelDirection: 1 }
  ]) as Record<string, any>;
  const unified = result.byStrategy.unified_candidate;
  assert.equal(result.scope, 'closed_mt5_demo_trades_with_experience_enrichment');
  assert.equal(unified.closedTrades, 2);
  assert.equal(unified.winRate, .5);
  assert.equal(unified.profitFactor, 2.4);
  assert.equal(unified.directionalAccuracy, .5);
  assert.equal(unified.evidenceStatus, 'insufficient');
  assert.equal(unified.conclusion, 'INSUFFICIENT_DEMO_SAMPLE');
});

test('demo experience schema rejects unknown fields and invalid feature vectors', () => {
  const DemoExperience = models.DemoExperienceContractTest
    ?? model('DemoExperienceContractTest', DemoExperienceSchema);
  const base = {
    experienceId: 'demo_exp_signal-1',
    signalId: 'signal-1',
    strategy: 'fast_scalp',
    source: 'demo',
    modelVersion: 'fast-scalp-v1',
    symbol: 'XAUUSD',
    timeframe: 'M1',
    timestamp: new Date(),
    decisionTimestamp: new Date(),
    featureNames: ['rsi_14'],
    features: [.5],
    rawPrediction: 1,
    executedAction: 1,
    probabilities: { '-1': .1, '0': .2, '1': .7 },
    confidence: .7,
    entryPrice: 2400,
    executionStatus: 'opened',
    blockReasons: [],
    maturity: 'pending',
    mature: false,
    trainingEligible: false
  };

  assert.equal(new DemoExperience(base).validateSync(), undefined);
  assert.equal(new DemoExperience({
    ...base,
    experienceId: 'demo_exp_unified-1',
    signalId: 'unified-1',
    strategy: 'unified_candidate',
    modelVersion: 'unified-candidate-bundle-1'
  }).validateSync(), undefined);
  assert.equal(new DemoExperience({
    ...base,
    experienceId: 'demo_exp_closed-semantics-1',
    signalId: 'closed-semantics-1',
    executionStatus: 'closed',
    maturity: 'mature',
    mature: true,
    exitPrice: 2401,
    marketReturn: 1 / 2400,
    rewardReturn: 1 / 2400,
    actualCostReturn: .0001,
    totalCostReturn: .0001,
    costAppliedToRewardReturn: 0,
    returnSemantics: 'broker_executable_fill_price_cost_embedded_v1',
    brokerCostProvenance: {
      contractVersion: 'demo-broker-cost-provenance-v1',
      derivation: 'persisted_at_broker_close_v1',
      priceSource: 'mt5_executable_entry_and_exit_deal_fills',
      priceEmbeddedCosts: ['spread', 'fill_slippage'],
      rewardReturnCostApplication: 'none_cost_already_embedded_in_fill_prices',
      estimatedCostReturn: .0001,
      resolvedCostReturn: .0001,
      resolvedCostReturnSource: 'estimated',
      resolvedCostReturnAppliedToReward: false,
      realizedPnlSource: 'mt5_immutable_deal_history_net_cash_pnl',
      grossRealizedPnl: null,
      netRealizedPnl: 1,
      transactionCostBreakdownCurrency: {
        commission: null, swap: null, fee: null, total: null
      }
    }
  }).validateSync(), undefined);
  assert.throws(() => new DemoExperience({ ...base, rawBrokerResponse: { token: 'secret' } }), /strict mode/i);

  const duplicateNames = new DemoExperience({ ...base, featureNames: ['rsi_14', 'rsi_14'], features: [.5, .6] }).validateSync();
  assert.match(String(duplicateNames?.errors.featureNames?.message), /FEATURE_NAMES_INVALID/);

  const oversized = new DemoExperience({
    ...base,
    featureNames: Array.from({ length: 513 }, (_, index) => `f_${index}`),
    features: Array.from({ length: 513 }, () => .5)
  }).validateSync();
  assert.match(String(oversized?.errors.features?.message), /FEATURE_VECTOR_INVALID/);
});

test('late feature enrichment cannot roll a closed broker lifecycle backward', async () => {
  let written: Record<string, any> | undefined;
  const experiences = {
    findOne: () => ({
      select: () => ({
        lean: async () => ({
          strategy: 'fast_scalp', source: 'demo', symbol: 'XAUUSD', modelVersion: 'fast-scalp-v1',
          executionStatus: 'closed', executedAction: -1, entryPrice: 100, exitPrice: 99, actualCostSource: 'zero'
        })
      })
    }),
    updateOne: async (_filter: unknown, update: Record<string, any>) => { written = update; }
  };
  const service = new DemoExperienceService(experiences as never);

  const result = await service.record({
    signalId: 'signal-late', strategy: 'fast_scalp', source: 'demo', modelVersion: 'fast-scalp-v1',
    symbol: 'XAUUSD', timeframe: 'M1', timestamp: new Date().toISOString(), decisionTimestamp: new Date().toISOString(),
    featureNames: ['rsi_14'], features: [.3], rawPrediction: 1, executedAction: 1,
    probabilities: { '-1': .1, '0': .2, '1': .7 }, confidence: .7, entryPrice: 2400,
    spreadPoints: 10, estimatedCostReturn: .0001, executionStatus: 'opened', blockReasons: [],
    sourceModelVersions: { unified5m: 'unified-5m-v1', expert_tabm_5m: 'tabm-5m-v1' },
    expertBlend: {
      contractVersion: 'bounded-demo-expert-blend-v1',
      schemaVersion: 'bounded-demo-expert-blend-v1',
      demoOnly: true,
      singleCoordinator: true,
      executionAuthority: false,
      totalWeight: .05,
      baseline: { probabilities: { buy: .6, flat: .1, sell: .3 }, action: 'buy', edgeR: .1 },
      final: { probabilities: { buy: .61, flat: .1, sell: .29 }, action: 'buy', edgeR: .12 }
    }
  } as never);

  assert.equal(result.executionStatus, 'closed');
  assert.equal(written?.$set.executionStatus, undefined);
  assert.equal(written?.$set.executedAction, undefined);
  assert.equal(written?.$set.trainingEligible, true);
  assert.deepEqual(written?.$set.features, [.3]);
  assert.equal(written?.$set.sourceModelVersions.expert_tabm_5m, 'tabm-5m-v1');
  assert.equal(written?.$set.expertBlend.executionAuthority, false);
  assert.equal(written?.$set.expertBlend.totalWeight, .05);
  assert.ok(Math.abs(written?.$set.rewardReturn - .01) < 1e-12);
  assert.equal(written?.$set.costAppliedToRewardReturn, 0);
  assert.equal(written?.$set.returnSemantics, 'broker_executable_fill_price_cost_embedded_v1');
  assert.equal(written?.$set.labelDirection, -1);
});

test('broker close persists executable-fill return semantics and bounded cost provenance', async () => {
  let written: Record<string, any> | undefined;
  const experiences = {
    findOne: () => ({
      lean: async () => ({
        strategy: 'unified_learning_canary', source: 'demo', executedAction: 1,
        estimatedCostReturn: .002, featureNames: ['feature_0'], features: [.1]
      })
    }),
    updateOne: async (_filter: unknown, update: Record<string, any>) => { written = update; }
  };
  const service = new DemoExperienceService(experiences as never);

  await service.markClosed({
    signalId: 'broker-close-1', positionId: 'position-1', tradeId: 'trade-1',
    entryPrice: 100, exitPrice: 101, pnl: 8,
    closedAt: new Date('2026-08-29T12:00:00.000Z'),
    actualCostPayload: {
      actual_cost_return: .002,
      gross_realized_pnl: 10,
      realized_pnl: 8,
      transaction_cost_breakdown: { commission: 1, swap: 0, fee: 1, total: 2 }
    }
  });

  assert.ok(Math.abs(written?.$set.rewardReturn - .01) < 1e-12);
  assert.equal(written?.$set.actualCostReturn, .002);
  assert.equal(written?.$set.costAppliedToRewardReturn, 0);
  assert.equal(written?.$set.returnSemantics, 'broker_executable_fill_price_cost_embedded_v1');
  assert.equal(written?.$set.brokerCostProvenance.contractVersion, 'demo-broker-cost-provenance-v1');
  assert.equal(written?.$set.brokerCostProvenance.derivation, 'persisted_at_broker_close_v1');
  assert.deepEqual(written?.$set.brokerCostProvenance.priceEmbeddedCosts, ['spread', 'fill_slippage']);
  assert.equal(written?.$set.brokerCostProvenance.resolvedCostReturnAppliedToReward, false);
  assert.equal(written?.$set.brokerCostProvenance.transactionCostBreakdownCurrency.total, 2);
});

test('Unified training feed bulk-joins bounded closed-trade exit outcomes at label availability time', async () => {
  const decisionAt = new Date('2026-08-03T12:00:00.000Z');
  const closedAt = new Date('2026-08-03T12:08:00.000Z');
  const maturedAt = new Date('2026-08-03T12:09:00.000Z');
  const missingClosedAt = new Date('2026-08-03T12:12:00.000Z');
  const rows = [
    {
      experienceId: 'demo_exp_signal-joined', signalId: 'signal-joined',
      strategy: 'unified_candidate', source: 'demo', modelVersion: 'bundle-1',
      symbol: 'EURUSD', timeframe: 'M1', timestamp: decisionAt,
      decisionTimestamp: decisionAt, featureNames: ['m1_return_1'], features: [.01],
      executedAction: 1, confidence: .6, entryPrice: 1.1, exitPrice: 1.101,
      estimatedCostReturn: .0002, actualCostReturn: .0002,
      actualCostSource: 'estimated', rewardReturn: .0007,
      executionStatus: 'closed', maturity: 'mature', mature: true,
      trainingEligible: true, openedAt: new Date('2026-08-03T12:01:00.000Z'),
      closedAt, maturedAt
    },
    {
      experienceId: 'demo_exp_signal-missing', signalId: 'signal-missing',
      strategy: 'unified_candidate', source: 'demo', modelVersion: 'bundle-1',
      symbol: 'EURUSD', timeframe: 'M1', timestamp: decisionAt,
      decisionTimestamp: decisionAt, featureNames: ['m1_return_1'], features: [.02],
      executedAction: -1, confidence: .55, entryPrice: 1.1, exitPrice: 1.099,
      executionStatus: 'closed', maturity: 'mature', mature: true,
      trainingEligible: true, closedAt: missingClosedAt
    }
  ];
  const experiences = {
    find: () => ({
      sort: () => ({ limit: () => ({ lean: async () => rows }) })
    })
  };
  let tradeQueries = 0;
  let tradeQuery: Record<string, any> | undefined;
  const trades = {
    find: (query: Record<string, any>) => {
      tradeQueries += 1;
      tradeQuery = query;
      return {
        select: () => ({
          lean: async () => [{
            signalId: 'signal-joined', source: 'demo', strategy: 'unified_candidate',
            direction: 'buy',
            stopLoss: 1.099, takeProfit: 1.102, barsHeld: 8.9,
            maxFavorableR: 1.4, maxAdverseR: -.3, peakToExitGivebackR: .7,
            rMultiple: .7, pnl: 7, reason: 'momentum_giveback_exit\u0000', closedAt,
            entryPrice: 1.1, exitPrice: 1.1007,
            openedAt: new Date('2026-08-03T12:01:00.000Z'),
            exitReasonCategory: 'trailing_stop_loss',
            exitReasonEvidence: {
              schemaVersion: 'mt5-public-exit-reason-v1',
              source: 'mt5_immutable_exit_deal_history',
              reasonCodes: [4], lastReasonCode: 4,
              initialStopLoss: 1.099, finalStopLoss: 1.1007
            },
            exitLearningSummary: {
              schemaVersion: 'broker-demo-exit-path-v1',
              policyVersion: 'broker-demo-mark-v1', currentR: .7,
              maxFavorableR: 1.4, maxAdverseR: -.3, peakToExitGivebackR: .7,
              privateToken: 'must-not-leak', nested: { unsafe: true }
            }
          }]
        })
      };
    }
  };
  const service = new DemoExperienceService(experiences as never, trades as never);

  const result = await service.trainingFeed('unified_candidate', 20) as Record<string, any>;
  const joined = result.experiences.find((item: Record<string, any>) => item.signalId === 'signal-joined');
  const missing = result.experiences.find((item: Record<string, any>) => item.signalId === 'signal-missing');

  assert.equal(result.contractVersion, 'demo-experience-feed-v2');
  assert.deepEqual(result.compatibleWith, ['legacy-unversioned-demo-experience-feed']);
  assert.equal(result.outcomeContractVersion, 'causal-trade-outcome-v1');
  assert.equal(tradeQueries, 1);
  assert.ok(tradeQuery);
  assert.deepEqual([...tradeQuery.signalId.$in].sort(), ['signal-joined', 'signal-missing']);
  assert.equal(joined.stateTimestamp, decisionAt.toISOString());
  assert.equal(joined.labelAvailableAt, maturedAt.toISOString());
  assert.notEqual(joined.labelAvailableAt, joined.stateTimestamp);
  assert.equal(joined.stopLoss, 1.099);
  assert.equal(joined.takeProfit, 1.102);
  assert.equal(joined.barsHeld, 8);
  assert.equal(joined.maxFavorableR, 1.4);
  assert.equal(joined.maxAdverseR, -.3);
  assert.equal(joined.peakToExitGivebackR, .7);
  assert.equal(joined.rMultiple, .7);
  assert.equal(joined.exitReason, 'momentum_giveback_exit');
  assert.equal(joined.exitLearningSummary.schemaVersion, 'broker-demo-exit-path-v1');
  assert.equal('privateToken' in joined.exitLearningSummary, false);
  assert.equal('nested' in joined.exitLearningSummary, false);
  assert.equal(joined.exitReasonCategory, 'trailing_stop_loss');
  assert.equal(joined.exitOutcomeClass, 'trailing_stop_profit_strong');
  assert.equal(joined.trailingCaptureClass, 'strong_profit');
  assert.equal(joined.outcomeContract.schemaVersion, 'causal-trade-outcome-v1');
  assert.equal(joined.outcomeContract.derivation, 'retroactive_read_time_from_immutable_trade_record');
  assert.equal(result.returnSemanticsContractVersion, 'demo-broker-executable-return-v1');
  assert.equal(joined.returnSemantics, 'broker_executable_fill_price_cost_embedded_v1');
  assert.equal(joined.costAppliedToRewardReturn, 0);
  assert.ok(Math.abs(joined.rewardReturn - ((1.1007 / 1.1) - 1)) < 1e-12);
  assert.equal(joined.actualCostReturn, .0002);
  assert.equal(joined.brokerCostProvenance.derivation, 'read_time_from_immutable_closed_demo_trade_v1');
  assert.equal(joined.brokerCostProvenance.resolvedCostReturnAppliedToReward, false);
  assert.equal(missing.labelAvailableAt, missingClosedAt.toISOString());
  assert.equal(missing.stopLoss, null);
  assert.equal(missing.takeProfit, null);
  assert.equal(missing.barsHeld, null);
  assert.equal(missing.maxFavorableR, null);
  assert.equal(missing.exitLearningSummary, null);
  assert.equal(missing.outcomeContract, null);
  assert.equal(missing.returnSemantics, null);
  assert.equal(missing.brokerCostProvenance, null);
});

test('Learning Canary feed v2 exposes the causal outcome without granting promotion authority', async () => {
  const featureNames = Array.from({ length: 242 }, (_, index) => `feature_${index}`);
  const features = Array.from({ length: 242 }, (_, index) => index / 242);
  const closedAt = new Date('2026-08-12T10:07:00.000Z');
  const rows = [{
    experienceId: 'demo_exp_canary-feed-v2', signalId: 'canary-feed-v2',
    decisionKey: 'decision-canary-feed-v2', symbol: 'XAUUSD', trainingSymbol: 'XAUUSD',
    coordinatorBundleId: 'coordinator-v1', sourceModelVersions: { unified5m: 'v1' },
    sourceModelVersionsHash: 'source-hash', featureVectorHash: 'feature-hash',
    stateVersion: 'unified-market-v7', featureCount: 242,
    trainingScopeContract: 'single-symbol-supervised-v1', featureNames, features,
    executedAction: 1, labelDirection: 1, rewardReturn: .0001, realizedPnl: 1.5,
    entryPrice: 4380, exitPrice: 4380.2, closedAt
  }];
  const experiences = {
    find: () => ({ sort: () => ({ limit: () => ({ lean: async () => rows }) }) })
  };
  const trades = {
    find: () => ({
      select: () => ({
        lean: async () => [{
          signalId: 'canary-feed-v2', positionId: 'position-canary-feed-v2',
          source: 'demo', strategy: 'unified_learning_canary',
          direction: 'buy', entryPrice: 4380, exitPrice: 4380.2,
          stopLoss: 4379, takeProfit: 4382, pnl: 1.5, rMultiple: .2,
          maxFavorableR: .9, maxAdverseR: -.25, peakToExitGivebackR: .7,
          barsHeld: 7, result: 'win', reason: 'broker trailing stop',
          openedAt: new Date('2026-08-12T10:00:00.000Z'), closedAt,
          exitReasonCategory: 'trailing_stop_loss',
          exitReasonEvidence: {
            schemaVersion: 'mt5-public-exit-reason-v1',
            source: 'mt5_immutable_exit_deal_history',
            reasonCodes: [4], lastReasonCode: 4,
            initialStopLoss: 4379, finalStopLoss: 4380.2
          }
        }]
      })
    })
  };
  const pathObservations = [-.1, .05, -.02, .08, .02, .15, .2].map((currentR, index) => ({
    positionId: 'position-canary-feed-v2', source: 'demo', symbol: 'XAUUSD',
    observedAt: new Date(`2026-08-12T10:0${index + 1}:00.000Z`), currentR
  }));
  const exitLearningObservations = {
    find: () => ({
      select: () => ({
        sort: () => ({
          limit: () => ({ lean: async () => pathObservations })
        })
      })
    })
  };
  const service = new DemoExperienceService(
    experiences as never,
    trades as never,
    undefined,
    undefined,
    undefined,
    undefined,
    exitLearningObservations as never
  );

  const result = await service.learningCanaryFeed(10) as Record<string, any>;
  const experience = result.experiences[0];

  assert.equal(result.contractVersion, 'canary-experience-feed-v2');
  assert.deepEqual(result.compatibleWith, ['canary-experience-feed-v1']);
  assert.equal(result.outcomeContractVersion, 'causal-trade-outcome-v1');
  assert.equal(result.returnSemanticsContractVersion, 'demo-broker-executable-return-v1');
  assert.equal(result.explorationOnly, true);
  assert.equal(result.promotionEligible, false);
  assert.equal(result.automaticApprovalAllowed, false);
  assert.equal(experience.symbol, 'XAUUSD');
  assert.equal(experience.trainingSymbol, 'XAUUSD');
  assert.equal(experience.exitReasonCategory, 'trailing_stop_loss');
  assert.equal(experience.exitOutcomeClass, 'trailing_stop_profit_small');
  assert.equal(experience.trailingCaptureClass, 'small_profit');
  assert.equal(experience.realizedR, .2);
  assert.equal(experience.givebackR, .7);
  assert.equal(result.pathTelemetryContractVersion, 'trade-path-telemetry-v2');
  assert.equal(result.pathTelemetryCoverage.status, 'available');
  assert.equal(experience.source, 'demo');
  assert.equal(experience.executionStatus, 'closed');
  assert.equal(experience.maturity, 'mature');
  assert.equal(experience.returnSemantics, 'broker_executable_fill_price_cost_embedded_v1');
  assert.equal(experience.costAppliedToRewardReturn, 0);
  assert.equal(experience.brokerCostProvenance.derivation, 'read_time_from_immutable_closed_demo_trade_v1');
  assert.equal(experience.pathTelemetry.schemaVersion, 'trade-path-telemetry-v2');
  assert.equal(experience.pathTelemetry.pathQualityStatus, 'usable');
  assert.equal(experience.pathTelemetry.materialDirectionChanges, 4);
  assert.ok(experience.pathTelemetry.pathCoverageRatio > .8);
  assert.ok(experience.pathTelemetry.timeUnderWaterRatio > .3);
  assert.equal(experience.outcomeContract.schemaVersion, 'causal-trade-outcome-v1');
  assert.equal(experience.outcomeContract.counterfactualEntryTiming.allowedUse, 'matured_research_label_only');
});

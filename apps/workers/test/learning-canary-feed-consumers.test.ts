import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { buildPastTradeMemoryShadow } from '../src/past-trade-memory-shadow';
import { buildTradePathQualityShadow } from '../src/trade-path-quality-shadow';

/**
 * Mirrors one row emitted by DemoExperienceService.learningCanaryFeed. This
 * integration guard exists because these research consumers intentionally
 * parse the dedicated raw feed independently; dropping lifecycle, lineage,
 * path or outcome fields at the transport boundary would make both report
 * zero accepted rows.
 */
function apiCanaryExperience(): Record<string, unknown> {
  const featureNames = [
    'session_asia',
    'session_london',
    'session_new_york',
    'session_overlap',
    ...Array.from({ length: 238 }, (_, index) => `entry_feature_${index}`)
  ];
  const features = Array.from({ length: 242 }, () => 0);
  features[1] = 1;
  const stateTimestamp = '2026-08-29T10:00:00.000Z';
  const decisionTimestamp = '2026-08-29T10:00:05.000Z';
  const openedAt = '2026-08-29T10:00:06.000Z';
  const closedAt = '2026-08-29T10:10:06.000Z';
  const labelAvailableAt = '2026-08-29T10:10:07.000Z';
  return {
    experienceId: 'demo_exp_api-canary-consumer-1',
    signalId: 'api-canary-consumer-1',
    decisionKey: 'decision-api-canary-consumer-1',
    symbol: 'XAUUSD',
    trainingSymbol: 'XAUUSD',
    coordinatorBundleId: 'coordinator-api-canary-v1',
    sourceModelVersions: {
      unified5m: 'unified-5m-v1',
      unified15m: 'unified-15m-v1',
      unified30m: 'unified-30m-v1'
    },
    sourceModelVersionsHash: 'a'.repeat(64),
    featureVectorHash: createHash('sha256')
      .update(JSON.stringify([featureNames, features]))
      .digest('hex'),
    stateVersion: 'unified-market-v7',
    featureCount: 242,
    trainingScopeContract: 'single-symbol-supervised-v1',
    timestamp: stateTimestamp,
    stateTimestamp,
    decisionTimestamp,
    recordedDecisionTimestamp: decisionTimestamp,
    decisionClockSource: 'experience_decision_timestamp',
    featureNames,
    features,
    source: 'demo',
    strategy: 'unified_learning_canary',
    executionStatus: 'closed',
    maturity: 'mature',
    mature: true,
    labelAvailableAt,
    executedAction: 1,
    direction: 'buy',
    labelDirection: 1,
    marketReturn: .0002,
    rewardReturn: .0002,
    actualCostReturn: .0001,
    totalCostReturn: .0001,
    actualCostSource: 'estimated',
    costAppliedToRewardReturn: 0,
    returnSemantics: 'broker_executable_fill_price_cost_embedded_v1',
    brokerCostProvenance: {
      contractVersion: 'demo-broker-cost-provenance-v1',
      derivation: 'read_time_from_immutable_closed_demo_trade_v1',
      priceSource: 'mt5_executable_entry_and_exit_deal_fills',
      priceEmbeddedCosts: ['spread', 'fill_slippage'],
      rewardReturnCostApplication: 'none_cost_already_embedded_in_fill_prices',
      resolvedCostReturn: .0001,
      resolvedCostReturnSource: 'estimated',
      resolvedCostReturnAppliedToReward: false
    },
    realizedPnl: 2,
    openedAt,
    closedAt,
    entryPrice: 4380,
    exitPrice: 4380.876,
    initialStopLoss: 4379,
    takeProfit: 4382,
    barsHeld: 11,
    maxFavorableR: 1.1,
    maxAdverseR: -.3,
    maxFavorableAt: '2026-08-29T10:06:06.000Z',
    maxAdverseAt: '2026-08-29T10:01:06.000Z',
    peakUnrealizedPnl: 11,
    troughUnrealizedPnl: -3,
    peakToExitGivebackR: .3,
    rMultiple: .8,
    realizedR: .8,
    outcomeContract: {
      schemaVersion: 'causal-trade-outcome-v1',
      derivation: 'retroactive_read_time_from_immutable_trade_record',
      openedAt,
      closedAt,
      maxFavorableR: 1.1,
      maxAdverseR: -.3,
      realizedR: .8,
      givebackR: .3,
      exitOutcomeClass: 'trailing_stop_profit_strong',
      trailingCaptureClass: 'strong_profit'
    },
    pathTelemetry: {
      schemaVersion: 'trade-path-telemetry-v2',
      provenance: 'persisted_exit_learning_observations',
      observationCount: 10,
      durationSeconds: 600,
      timeToFirstPositiveSeconds: 60,
      timeTo025RSeconds: 120,
      timeTo05RSeconds: 180,
      timeTo1RSeconds: 360,
      timeUnderWaterSeconds: 120,
      adverseBeforeRecovery: true,
      pathCoverageRatio: .9,
      timeUnderWaterRatio: .2,
      timePositiveRatio: .8,
      timeToObservedPeakSeconds: 360,
      totalVariationR: 1.8,
      favorablePathEfficiency: .8,
      netPathEfficiency: .7,
      materialDirectionChanges: 2,
      oscillationRate: .25,
      stagnationRatio: .1,
      medianObservationCadenceSeconds: 60,
      observationGapsOver90Seconds: 0,
      pathQualityStatus: 'usable'
    }
  };
}

test('dedicated API canary row is accepted by both strict path and memory consumers', () => {
  const feed = {
    contractVersion: 'canary-experience-feed-v2',
    experiences: [apiCanaryExperience()]
  };
  const generatedAt = '2026-08-29T11:00:00.000Z';
  const path = buildTradePathQualityShadow(feed.experiences, { generatedAt });
  const memory = buildPastTradeMemoryShadow(feed.experiences, { generatedAt });

  assert.equal(path.summary.suppliedRows, 1);
  assert.equal(path.summary.acceptedRows, 1);
  assert.equal(path.summary.excludedRows, 0);
  assert.equal(memory.suppliedRows, 1);
  assert.equal(memory.acceptedRows, 1);
  assert.equal(memory.excludedRows, 0);
});


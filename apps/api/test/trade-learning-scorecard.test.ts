import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildExitLearningSummary,
  buildTradeLearningScorecards,
  buildTradeOutcomeReview,
  enrichTradesWithPathTelemetry,
  sanitizeTradeFactorSnapshot
} from '../src/reports/trade-learning-scorecard';
import { DEMO_PROFIT_PROTECTION_POLICY_VERSION } from '../src/execution/demo-position-learning';

const now = new Date('2026-07-28T12:00:00.000Z');
const snapshot = (trendSupport: number, bundleId = 'bundle-1') => ({
  schemaVersion: 'trade-factor-snapshot-v2',
  direction: 'buy',
  factors: {
    trendSupport,
    momentumSupport: trendSupport,
    newsSupport: 0,
    numericEventSupport: .2,
    horizonAgreement: .3,
    volatilityLevel: .2,
    liquidityCostR: .1,
    calendarRisk: 0,
    confidence: .7,
    edgeR: .2,
    directionalMass: .5,
    conditionalConfidence: .7
  },
  policy: { minProbability: .58, minimumRiskReward: 2 },
  context: {
    session: 'london',
    newsQuality: 'complete',
    calendarQuality: 'complete',
    newsBlackout: false,
    routerRegime: 'trend',
    routerAdaptive: true,
    economicEventPhase: 'post_release_5m',
    economicEventTypeId: 'USD_CPI',
    economicActualKnown: true
  },
  contract: {
    stateVersion: 'unified-market-v6',
    labelContractVersion: 'labels-v3',
    bundleId
  }
});

const trade = (
  hoursAgo: number,
  rMultiple: number,
  trendSupport: number,
  extra: Record<string, unknown> = {}
) => ({
  closedAt: new Date(now.getTime() - (hoursAgo * 60 * 60 * 1_000)),
  rMultiple,
  direction: 'buy',
  symbol: 'EURUSD',
  auditLineage: {
    lane: 'candidate_paper',
    factorSnapshot: snapshot(trendSupport)
  },
  ...extra
});

test('factor snapshot sanitizer whitelists finite bounded fields', () => {
  const cleaned = sanitizeTradeFactorSnapshot({
    ...snapshot(.5),
    schemaVersion: 'trade-factor-snapshot-v4',
    factors: {
      ...snapshot(.5).factors,
      trendSupport: Number.POSITIVE_INFINITY,
      momentumSupport: 5_000,
      evidenceReliability: .72,
      evidenceConflictRisk: .31,
      marketTrapRiskProxy: .44,
      injected: 123
    },
    policy: { minProbability: .6, injected: 999 },
    context: {
      ...snapshot(.5).context,
      untrustedEvidenceVersion: 'observable-evidence-reliability-v1',
      evidenceStatus: 'partial',
      evidenceMissingInputs: ['partial_cross_market_coverage', 123, 'x'.repeat(200)],
      evidenceInterpretation: 'observable_market_evidence_proxy_not_participant_intent'
    }
  }, 'sell');
  assert.ok(cleaned);
  assert.equal(cleaned?.direction, 'sell');
  assert.equal(cleaned?.factors.trendSupport, undefined);
  assert.equal(cleaned?.factors.momentumSupport, 1_000);
  assert.equal((cleaned?.factors as Record<string, unknown>).injected, undefined);
  assert.equal(cleaned?.policy.injected, undefined);
  assert.equal(cleaned?.context.economicEventTypeId, 'USD_CPI');
  assert.equal(cleaned?.factors.evidenceReliability, .72);
  assert.equal(cleaned?.factors.evidenceConflictRisk, .31);
  assert.equal(cleaned?.factors.marketTrapRiskProxy, .44);
  assert.deepEqual(cleaned?.context.evidenceMissingInputs, [
    'partial_cross_market_coverage',
    'x'.repeat(80)
  ]);
  assert.equal(
    cleaned?.context.evidenceInterpretation,
    'observable_market_evidence_proxy_not_participant_intent'
  );
});

test('trade-learning scorecards use rolling day/week/month and exclude legacy trades', () => {
  const result = buildTradeLearningScorecards([
    trade(2, 1, .8),
    trade(12, -.5, -.6),
    trade(48, .4, .4),
    trade(240, -.2, -.3),
    { closedAt: new Date(now.getTime() - 60_000), rMultiple: 99 }
  ], now) as any;

  assert.equal(result.method, 'prequential_robust_association_not_causal');
  assert.equal(result.eligibleTrades, 4);
  assert.equal(result.excludedWithoutSnapshot, 1);
  assert.equal(result.windows.daily.closedTrades, 3);
  assert.equal(result.windows.daily.eligibleTrades, 2);
  assert.equal(result.windows.weekly.eligibleTrades, 3);
  assert.equal(result.windows.monthly.eligibleTrades, 4);
  const trend = result.windows.monthly.factors.find((item: any) => item.factor === 'trendSupport');
  assert.ok(trend.associationR > 0);
  assert.ok(trend.reliability < 1);
  assert.equal(trend.status, 'insufficient');
});

test('factor calibration evidence is partitioned by symbol and session', () => {
  const result = buildTradeLearningScorecards([
    trade(2, 1, .8, { symbol: 'EURUSD' }),
    trade(3, -.5, -.6, { symbol: 'XAUUSD' })
  ], now) as any;
  const evidence = result.monthlySymbolSessionFactors;
  assert.equal(evidence.length, 2);
  assert.deepEqual(
    evidence.map((item: any) => `${item.symbol}:${item.session}`).sort(),
    ['EURUSD:london', 'XAUUSD:london']
  );
  assert.ok(evidence.every((item: any) => item.samples === 1));
});

test('path telemetry reports actual first-profit timing and separates a useful direction from bad entry/exit timing', () => {
  const raw = trade(2, -1, .8, {
    tradeId: 't1',
    positionId: 'p1',
    openedAt: new Date(now.getTime() - (2.5 * 60 * 60 * 1_000)),
    maxFavorableR: 1.2,
    maxAdverseR: -.4,
    peakToExitGivebackR: 1.4,
    barsHeld: 30
  });
  const [enriched] = enrichTradesWithPathTelemetry([raw], [
    { positionId: 'p1', observedAt: new Date(now.getTime() - (2.4 * 60 * 60 * 1_000)), currentR: -.3 },
    { positionId: 'p1', observedAt: new Date(now.getTime() - (2.3 * 60 * 60 * 1_000)), currentR: .1 },
    { positionId: 'p1', observedAt: new Date(now.getTime() - (2.2 * 60 * 60 * 1_000)), currentR: .6 },
    { positionId: 'p1', observedAt: new Date(now.getTime() - (2.1 * 60 * 60 * 1_000)), currentR: 1.1 }
  ]);
  const review = buildTradeOutcomeReview(enriched) as any;
  assert.equal(review.evidence.path, 'derived_from_persisted_observations');
  assert.equal(review.timeToFirstPositiveSeconds, 12 * 60);
  assert.equal(review.timeTo05RSeconds, 18 * 60);
  assert.equal(review.timeTo1RSeconds, 24 * 60);
  assert.equal(review.adverseBeforeRecovery, true);
  assert.equal(review.directionOutcome, 'direction_opportunity_confirmed');
  assert.equal(review.exitOutcome, 'exit_giveback_failure');
  assert.equal(review.speedClass, 'slow');
});

test('robust factor attribution does not erase a useful direction after giveback and caps an extreme realized loss', () => {
  const structureSnapshot = {
    ...snapshot(.8),
    schemaVersion: 'trade-factor-snapshot-v4',
    factors: {
      ...snapshot(.8).factors,
      liquiditySweepSupport: .8,
      entryTimingQuality: -.8,
      marketStructureQuality: 1,
      evidenceReliability: .7,
      evidenceConflictRisk: .6,
      marketTrapRiskProxy: .8
    },
    context: {
      ...snapshot(.8).context,
      marketStructureVersion: 'unified-liquidity-structure-sidecar-v1',
      untrustedEvidenceVersion: 'observable-evidence-reliability-v1',
      evidenceStatus: 'partial',
      evidenceMissingInputs: ['partial_cross_market_coverage'],
      evidenceInterpretation: 'observable_market_evidence_proxy_not_participant_intent'
    }
  };
  const result = buildTradeLearningScorecards([{
    ...trade(2, -20, .8),
    maxFavorableR: 1.2,
    maxAdverseR: -.4,
    peakToExitGivebackR: 4,
    barsHeld: 30,
    auditLineage: { lane: 'candidate_demo_direct', factorSnapshot: structureSnapshot }
  }], now) as any;
  const review = result.recentTradeReviews[0];
  assert.equal(review.robustRealizedR, -2);
  assert.equal(review.directionOutcome, 'direction_opportunity_confirmed');
  assert.equal(review.exitOutcome, 'exit_giveback_failure');
  assert.equal(review.untrustedEvidence.reliability, .7);
  assert.equal(review.untrustedEvidence.conflictRisk, .6);
  assert.equal(review.untrustedEvidence.marketTrapRiskProxy, .8);
  assert.deepEqual(review.untrustedEvidence.missingInputs, ['partial_cross_market_coverage']);
  const trend = result.windows.daily.factors.find((item: any) => item.factor === 'trendSupport');
  const timing = result.windows.daily.factors.find((item: any) => item.factor === 'entryTimingQuality');
  assert.equal(trend.targetMode, 'direction_opportunity');
  assert.ok(trend.score > 0);
  assert.equal(timing.targetMode, 'entry_timing_quality');
  assert.ok(timing.score > 0, 'negative timing evidence aligned with a negative timing target');
});

test('missing market structure is N/A and never learned as zero trap risk', () => {
  const unavailableStructureSnapshot = {
    ...snapshot(.4),
    schemaVersion: 'trade-factor-snapshot-v4',
    factors: {
      ...snapshot(.4).factors,
      evidenceReliability: .25,
      evidenceConflictRisk: .4,
      marketTrapRiskProxy: 0
    },
    context: {
      ...snapshot(.4).context,
      marketStructureVersion: 'missing',
      untrustedEvidenceVersion: 'observable-evidence-reliability-v1',
      evidenceStatus: 'partial',
      evidenceMissingInputs: ['market_structure'],
      evidenceInterpretation: 'observable_market_evidence_proxy_not_participant_intent'
    }
  };
  const result = buildTradeLearningScorecards([{
    ...trade(1, .3, .4),
    auditLineage: {
      lane: 'candidate_demo_direct',
      factorSnapshot: unavailableStructureSnapshot
    }
  }], now) as any;

  assert.equal(result.recentTradeReviews[0].untrustedEvidence.marketTrapRiskProxy, null);
  const trapFactor = result.windows.daily.factors.find(
    (item: any) => item.factor === 'marketTrapRiskProxy'
  );
  assert.equal(trapFactor.samples, 0);
  assert.equal(trapFactor.score, null);
  assert.equal(trapFactor.timingAssociation, null);
});

test('exit learning summary distinguishes shadow precision from deployment readiness', () => {
  const labelContractVersion = 'interval_extreme_first_passage_giveback_vs_recovery_5bar_v4';
  const result = buildExitLearningSummary([
    { positionId: 'p1', policyVersion: DEMO_PROFIT_PROTECTION_POLICY_VERSION, maturity: 'pending', recommendation: 'hold' },
    { positionId: 'p1', policyVersion: DEMO_PROFIT_PROTECTION_POLICY_VERSION, maturity: 'matured', labelContractVersion, recommendation: 'protect_profit_exit', label: 'exit_now', exitAdvantageR: .5 },
    { positionId: 'p2', policyVersion: DEMO_PROFIT_PROTECTION_POLICY_VERSION, maturity: 'matured', labelContractVersion, recommendation: 'protect_breakeven', label: 'hold', exitAdvantageR: -.2 },
    { positionId: 'p3', policyVersion: DEMO_PROFIT_PROTECTION_POLICY_VERSION, maturity: 'matured', labelContractVersion, recommendation: 'hold', label: 'indifferent', exitAdvantageR: 0 },
    { positionId: 'legacy', policyVersion: 'broker-demo-adaptive-trailing-v1', maturity: 'matured', labelContractVersion, recommendation: 'protect_profit_exit', label: 'hold', exitAdvantageR: -9 }
  ]) as any;
  assert.equal(result.mode, 'shadow_recommendation_only');
  assert.equal(result.pendingObservations, 1);
  assert.equal(result.maturedObservations, 3);
  assert.equal(result.shadowRecommendations, 2);
  assert.equal(result.recommendationPrecision, .5);
  assert.equal(result.harmfulRecommendationRate, .5);
  assert.equal(result.trainingReady, false);
  assert.equal(result.policyVersion, DEMO_PROFIT_PROTECTION_POLICY_VERSION);
  assert.equal(result.differentPolicyObservationsExcluded, 1);
  assert.equal(result.policyCohorts.length, 2);
  assert.equal(result.policyCohorts.find((row: any) => row.active).maturedObservations, 3);
});

test('raw historical replay volume cannot bypass the profit-protection readiness cohort', () => {
  const labelContractVersion = 'interval_extreme_first_passage_giveback_vs_recovery_5bar_v4';
  const rows = Array.from({ length: 1_200 }, (_, index) => ({
    positionId: `p${index % 120}`,
    source: 'historical_paper_replay',
    policyVersion: 'historical-replay-shadow-v1',
    maturity: 'matured',
    maturedAt: new Date(1_750_000_000_000 + index * 60_000),
    labelContractVersion,
    recommendation: 'hold',
    label: index % 2 ? 'exit_now' : 'hold',
    transactionCostEstimateComplete: true,
    maxFavorableR: .2,
    hypotheticalExitR: .1,
    executionCostR: .02
  }));
  const result = buildExitLearningSummary(rows) as any;

  assert.equal(result.maturedObservations, 0);
  assert.equal(result.historicalReplayObservations, 0);
  assert.equal(result.trainingEligibleObservations, 0);
  assert.equal(result.trainingReady, false);
  assert.equal(result.differentPolicyObservationsExcluded, 1_200);
  assert.equal(result.policyCohorts[0].maturedObservations, 1_200);
});

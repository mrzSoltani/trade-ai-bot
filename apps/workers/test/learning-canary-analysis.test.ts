import assert from 'node:assert/strict';
import path from 'node:path';
import test from 'node:test';
import {
  analyzeLearningCanaryExperiences,
  learningCanaryAnalysisPath
} from '../src/learning-canary-analysis';

const hash = 'a'.repeat(64);
const names = Array.from({ length: 242 }, (_, index) => `feature_${index}`);

const row = (index: number, symbol = 'EURUSD'): Record<string, unknown> => {
  const winner = index % 2 === 0;
  const recent = index >= 24;
  const features = Array.from({ length: 242 }, () => 0);
  features[0] = winner ? 1 : -1;
  features[1] = recent ? (winner ? 2 : -2) : 0;
  const nameOverrides: Record<number, string> = {
    2: 'm1_close_location',
    3: 'm1_body_atr',
    4: 'm1_range_atr',
    5: 'm1_breakout_position_20',
    6: 'm1_gap_atr',
    7: 'm1_volatility_compression_5_20',
    8: 'm1_range_acceleration_1_5',
    9: 'm1_return_acceleration_3_6',
    10: 'm1_trend_direction',
    11: 'm5_trend_direction',
    12: 'm15_trend_direction'
  };
  const featureNames = names.map((name, featureIndex) =>
    nameOverrides[featureIndex] ?? name
  );
  features[2] = winner ? .85 : .5;
  features[3] = .2;
  features[4] = 1;
  features[5] = winner ? .9 : .1;
  features[7] = .3;
  features[8] = 1.2;
  features[9] = winner ? .4 : -.4;
  features[10] = winner ? 1 : -1;
  features[11] = winner ? 1 : -1;
  features[12] = winner ? 1 : -1;
  const exitOutcomeClass = winner
    ? index % 4 === 0 ? 'full_take_profit' : 'trailing_stop_profit_strong'
    : 'initial_stop_loss';
  const trailingCaptureClass = winner
    ? index % 4 === 0 ? 'not_trailing' : 'strong_profit'
    : 'not_trailing';
  return {
    experienceId: `experience-${symbol}-${index}`,
    symbol,
    trainingSymbol: symbol,
    coordinatorBundleId: `bundle-${symbol}`,
    sourceModelVersionsHash: hash,
    featureVectorHash: hash,
    stateVersion: 'unified-market-v7',
    featureCount: 242,
    trainingScopeContract: 'single-symbol-supervised-v1',
    featureNames,
    features,
    rewardReturn: winner ? .002 : -.001,
    realizedPnl: winner ? 2 : -1,
    direction: index % 3 === 0 ? 'sell' : 'buy',
    barsHeld: index + 1,
    maxFavorableR: winner ? 1.2 : .2,
    maxAdverseR: winner ? -.2 : -1,
    peakToExitGivebackR: winner ? .2 : .6,
    rMultiple: winner ? .8 : -1,
    exitReason: winner ? 'full_take_profit' : 'stop_loss',
    outcomeContract: {
      schemaVersion: 'causal-trade-outcome-v1',
      exitOutcomeClass,
      trailingCaptureClass,
      realizedR: winner ? .8 : -1,
      maxFavorableR: winner ? 1.2 : .2,
      maxAdverseR: winner ? -.2 : -1,
      givebackR: winner ? .2 : .6,
      profitCaptureRatio: winner ? 2 / 3 : 0,
      givebackRatio: winner ? 1 / 6 : 1,
      barsHeld: index + 1,
      holdingTimeClass: index < 12 ? 'fast' : index < 24 ? 'normal' : 'slow'
    },
    exitOutcomeClass,
    trailingCaptureClass,
    profitCaptureRatio: winner ? 2 / 3 : 0,
    givebackRatio: winner ? 1 / 6 : 1,
    holdingTimeClass: index < 12 ? 'fast' : index < 24 ? 'normal' : 'slow',
    closedAt: new Date(Date.UTC(2026, 7, 1 + Math.floor(index / 12), index % 24)).toISOString()
  };
};

const replay = (
  index: number,
  symbol = 'EURUSD',
  overrides: Record<string, unknown> = {}
): Record<string, unknown> => ({
  experienceId: `experience-${symbol}-${index}`,
  signalId: `signal-${symbol}-${index}`,
  symbol,
  trainingSymbol: symbol,
  direction: index % 3 === 0 ? 'sell' : 'buy',
  entryPrice: 100,
  initialStopLoss: 99,
  takeProfit: 102,
  openedAt: '2026-08-01T00:00:00.000Z',
  closedAt: '2026-08-01T00:05:00.000Z',
  riskDistance: 1,
  plannedRewardR: 2,
  transactionCostR: .05,
  costStatus: 'known_bounded_entry_factor',
  maturity: 'mature',
  exclusionReasons: [],
  orderedPath: {
    status: 'evaluated',
    firstEvent: 'initial_stop',
    adverseBeforeFavorable: true,
    firstStopBar: 1,
    firstHalfRBar: 3,
    firstOneRBar: 4,
    firstOriginalTpBar: 5
  },
  postStopContinuation: {
    eligible: true,
    status: 'evaluated',
    reclaimedEntry: true,
    reachedHalfR: true,
    reachedOneR: true,
    reachedOriginalTp: true,
    barsToReclaimEntry: 1,
    barsToHalfR: 2,
    barsToOneR: 3,
    barsToOriginalTp: 4
  },
  variants: [
    {
      id: 'immediate', triggered: true, filled: true, triggerBar: 0, fillBar: 0,
      fillPrice: 100, status: 'evaluated', outcome: 'stop_loss',
      rMultipleGross: -1, rMultipleNet: -1.05,
      costStatus: 'known_bounded_entry_factor', barsHeld: 1
    },
    {
      id: 'wait_one_closed_bar', triggered: true, filled: true, triggerBar: 1, fillBar: 2,
      fillPrice: 99.5, status: 'evaluated', outcome: 'take_profit',
      rMultipleGross: 2, rMultipleNet: 1.95,
      costStatus: 'known_bounded_entry_factor', barsHeld: 3
    },
    {
      id: 'adverse_sweep_reclaim_then_next_open', triggered: false, filled: false,
      triggerBar: null, fillBar: null, fillPrice: null, status: 'no_trigger',
      outcome: 'no_trigger', rMultipleGross: null, rMultipleNet: null,
      costStatus: 'unavailable', barsHeld: null
    },
    {
      id: 'directional_confirmation_then_next_open', triggered: true, filled: true,
      triggerBar: 2, fillBar: 3, fillPrice: 100.2, status: 'evaluated',
      outcome: 'take_profit', rMultipleGross: 2, rMultipleNet: null,
      costStatus: 'unavailable', barsHeld: 2
    }
  ],
  ...overrides
});

test('canary analysis stays per-symbol and exposes net profit plus temporal feature evidence', () => {
  const values = [
    ...Array.from({ length: 36 }, (_, index) => row(index)),
    ...Array.from({ length: 36 }, (_, index) => row(index, 'XAUUSD'))
  ];
  const result = analyzeLearningCanaryExperiences(values, '2026-08-12T00:00:00.000Z');

  assert.equal(result.overall.samples, 72);
  assert.equal(result.overall.profitFactorAfterCost, 2);
  assert.deepEqual(Object.keys(result.bySymbol), ['EURUSD', 'XAUUSD']);
  assert.equal(result.bySymbol.EURUSD?.performance.samples, 36);
  assert.equal(result.bySymbol.EURUSD?.featureEvidenceAvailable, true);
  assert.equal(result.bySymbol.EURUSD?.topStableFeatures[0]?.name, 'feature_0');
  assert.equal(result.bySymbol.EURUSD?.pathDiagnostics.availableSamples, 36);
  assert.equal(result.bySymbol.EURUSD?.pathDiagnostics.reachedOneR, 18);
  assert.equal(result.bySymbol.EURUSD?.pathDiagnostics.stopLikeLosses, 18);
  assert.equal(result.bySymbol.EURUSD?.pathDiagnostics.exitReasonCounts.stop_loss, 18);
  assert.equal(result.sourceContract, 'canary-experience-feed-v2');
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.evidenceAvailable, true);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.all.directionOpportunityRate, .5);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.all.directionFailureRate, .5);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.outcomeComposition.fullTakeProfit, 9);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.outcomeComposition.initialStopLoss, 18);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.outcomeComposition.trailingMeaningfulProfit, 9);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.entryExperimentPlan.variants.length, 4);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.entryExperimentPlan.executionAllowed, false);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.demoTradeReductionAllowed, false);
  assert.ok((result.bySymbol.EURUSD?.entryQualityResearch.targetSeparatedFeatureAssociations.length ?? 0) > 0);
  assert.equal(result.executionAllowed, false);
  assert.equal(result.automaticWeightMutation, false);
});

test('invalid or sparse evidence fails closed without producing feature hypotheses', () => {
  const invalid = { ...row(0), trainingSymbol: 'GBPUSD' };
  const result = analyzeLearningCanaryExperiences(
    [invalid, ...Array.from({ length: 10 }, (_, index) => row(index))]
  );
  assert.equal(result.excludedRows, 1);
  assert.equal(result.bySymbol.EURUSD?.featureEvidenceAvailable, false);
  assert.deepEqual(result.bySymbol.EURUSD?.emergingFeatures, []);
  assert.deepEqual(result.bySymbol.EURUSD?.hypotheses, []);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.evidenceAvailable, false);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.all.samples, 10);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.temporal.split.earlierSamples, 6);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.temporal.split.recentSamples, 4);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.outcomeComposition.fullTakeProfit, 3);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.outcomeComposition.initialStopLoss, 5);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.outcomeComposition.trailingMeaningfulProfit, 2);
  assert.deepEqual(result.bySymbol.EURUSD?.entryQualityResearch.targetSeparatedFeatureAssociations, []);
  assert.deepEqual(result.bySymbol.EURUSD?.entryQualityResearch.hypotheses, []);
});

test('v1 rows without the causal outcome contract are excluded fail closed', () => {
  const legacy = { ...row(0) };
  delete legacy.outcomeContract;
  const result = analyzeLearningCanaryExperiences([legacy]);
  assert.equal(result.overall.samples, 0);
  assert.equal(result.excludedRows, 1);
  assert.deepEqual(result.bySymbol, {});
});

test('symbols cannot share entry-quality evidence or chronological splits', () => {
  const values = [
    ...Array.from({ length: 36 }, (_, index) => row(index, 'EURUSD')),
    ...Array.from({ length: 36 }, (_, index) => ({
      ...row(index, 'XAUUSD'),
      maxFavorableR: .1,
      maxAdverseR: -1,
      rMultiple: -1,
      exitOutcomeClass: 'initial_stop_loss',
      outcomeContract: {
        ...row(index, 'XAUUSD').outcomeContract as Record<string, unknown>,
        exitOutcomeClass: 'initial_stop_loss',
        maxFavorableR: .1,
        maxAdverseR: -1,
        realizedR: -1
      }
    }))
  ];
  const result = analyzeLearningCanaryExperiences(values);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.all.directionOpportunityRate, .5);
  assert.equal(result.bySymbol.XAUUSD?.entryQualityResearch.all.directionOpportunityRate, 0);
  assert.equal(result.bySymbol.EURUSD?.entryQualityResearch.temporal.split.earlierSamples, 21);
  assert.equal(result.bySymbol.XAUUSD?.entryQualityResearch.temporal.split.earlierSamples, 21);
});

test('analysis snapshot path is anchored to the repository instead of Worker cwd', () => {
  const resolved = learningCanaryAnalysisPath(
    './storage/runtime/unified-learning-canary-analysis.json'
  );
  assert.equal(
    resolved,
    path.resolve(__dirname, '../../..', 'storage/runtime/unified-learning-canary-analysis.json')
  );
});

test('causal entry replay keeps ordered post-stop evidence and variants isolated per symbol', () => {
  const values = [
    row(1, 'EURUSD'),
    row(1, 'XAUUSD')
  ];
  const result = analyzeLearningCanaryExperiences(
    values,
    '2026-08-12T00:00:00.000Z',
    [
      replay(1, 'EURUSD'),
      // Syntactically valid but cannot attach across symbols/experience IDs.
      replay(1, 'EURUSD', { symbol: 'XAUUSD', trainingSymbol: 'XAUUSD' })
    ]
  );
  const eur = result.bySymbol.EURUSD?.entryQualityResearch.causalEntryReplay;
  const xau = result.bySymbol.XAUUSD?.entryQualityResearch.causalEntryReplay;
  assert.equal(result.replayFeedStatus, 'available');
  assert.equal(eur?.matchedSamples, 1);
  assert.equal(xau?.matchedSamples, 0);
  assert.equal(eur?.orderedEvidence.adverseBeforeFavorable, 1);
  assert.equal(eur?.postStopContinuation.eligibleInitialStopSamples, 1);
  assert.equal(eur?.postStopContinuation.reachedOriginalTakeProfit, 1);
  assert.equal(eur?.variants.wait_one_closed_bar.takeProfit, 1);
  assert.equal(eur?.variants.wait_one_closed_bar.poorTimingRescued, 1);
  assert.equal(eur?.variants.wait_one_closed_bar.netR, 1.95);
  // Gross R is intentionally not substituted when immutable cost evidence is absent.
  assert.equal(eur?.variants.directional_confirmation_then_next_open.pathEvaluated, 1);
  assert.equal(eur?.variants.directional_confirmation_then_next_open.netEvaluated, 0);
  assert.equal(eur?.variants.directional_confirmation_then_next_open.netR, null);
  assert.equal(eur?.executionAuthority, false);
  assert.equal(eur?.demoTradeReductionAllowed, false);
});

test('missing or malformed replay fails closed without blocking the base canary snapshot', () => {
  const malformed = replay(1);
  (malformed.variants as unknown[]).pop();
  const unavailable = analyzeLearningCanaryExperiences([row(1)]);
  const malformedResult = analyzeLearningCanaryExperiences(
    [row(1)],
    '2026-08-12T00:00:00.000Z',
    [malformed],
    true
  );
  assert.equal(unavailable.overall.samples, 1);
  assert.equal(unavailable.replayFeedStatus, 'unavailable');
  assert.equal(unavailable.bySymbol.EURUSD?.entryQualityResearch.causalEntryReplay.matchedSamples, 0);
  assert.equal(malformedResult.overall.samples, 1);
  assert.equal(malformedResult.replayFeedStatus, 'available');
  assert.equal(malformedResult.excludedReplayRows, 1);
  assert.equal(malformedResult.bySymbol.EURUSD?.entryQualityResearch.causalEntryReplay.matchedSamples, 0);
});

test('same-candle ambiguity is counted but never admitted as net-R evidence', () => {
  const ambiguous = replay(1, 'EURUSD', {
    orderedPath: {
      status: 'ambiguous',
      firstEvent: 'ambiguous',
      adverseBeforeFavorable: null,
      firstStopBar: 1,
      firstHalfRBar: 1,
      firstOneRBar: null,
      firstOriginalTpBar: null
    }
  });
  const variants = ambiguous.variants as Array<Record<string, unknown>>;
  variants[0] = {
    ...variants[0],
    status: 'ambiguous',
    outcome: 'ambiguous',
    // Even an upstream numeric value cannot enter net evidence for ambiguity.
    rMultipleNet: 99
  };
  const result = analyzeLearningCanaryExperiences(
    [row(1)],
    '2026-08-12T00:00:00.000Z',
    [ambiguous]
  );
  const replayResearch = result.bySymbol.EURUSD
    ?.entryQualityResearch.causalEntryReplay;
  assert.equal(replayResearch?.orderedEvidence.sameBarAmbiguous, 1);
  assert.equal(replayResearch?.variants.immediate.ambiguous, 1);
  assert.equal(replayResearch?.variants.immediate.pathEvaluated, 0);
  assert.equal(replayResearch?.variants.immediate.netEvaluated, 0);
  assert.equal(replayResearch?.variants.immediate.netR, null);
});

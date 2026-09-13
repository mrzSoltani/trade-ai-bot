import assert from 'node:assert/strict';
import test from 'node:test';
import {
  recordSuccessfulNewsFeedCollection,
  selectUnifiedInferenceBundle,
  successfulNewsFeedAgeSeconds,
  effectiveUnifiedNewsQuality,
  summarizeUnifiedInferenceRuntime,
  unifiedBundleSymbolCoverageReasons,
  unifiedCandidatePaperBlockingReasons,
  unifiedCandidateDemoExpectedEdge,
  unifiedCandidateDemoExecutionEnvironmentReasons,
  unifiedCandidateRejectedDemoExplorationEnvironmentReasons,
  unifiedCandidatePaperEnvironmentReasons,
  unifiedCandidatePaperPolicy,
  unifiedCandidatePolicyFromProbabilities,
  unifiedSideEffectAllowed,
  type UnifiedInferenceResult,
  type UnifiedSideEffect
} from '../src/unified-market-inference';

test('bounded RL blend may veto but never flips the supervised direction', () => {
  const policy = unifiedCandidatePolicyFromProbabilities(
    .30,
    .31,
    .20,
    .50,
    0,
    'buy'
  );
  assert.equal(policy.decision, 'abstain');
  assert.ok(policy.reasons.includes('RL_BLEND_DIRECTION_FLIP_BLOCKED'));
});

test('a new instrument waits until every head declares it in the training universe', () => {
  const trained = {
    trainingSymbol: 'DJIUSD',
    heads: [5, 15, 30].map((horizon) => ({
      trainingSymbol: 'DJIUSD',
      modelType: `unified_market_${horizon}m`,
      trainingPeriod: { symbols: ['EURUSD', 'XAUUSD', 'DJIUSD'] }
    }))
  };
  assert.deepEqual(unifiedBundleSymbolCoverageReasons(trained, 'DJIUSD'), []);
  assert.deepEqual(
    unifiedBundleSymbolCoverageReasons({
      trainingSymbol: 'DJIUSD',
      heads: trained.heads.map((head, index) => index === 1
        ? { ...head, trainingPeriod: { symbols: ['EURUSD', 'XAUUSD'] } }
        : head)
    }, 'DJIUSD'),
    ['SYMBOL_NOT_IN_BUNDLE_TRAINING_UNIVERSE']
  );
  assert.deepEqual(
    unifiedBundleSymbolCoverageReasons({ trainingSymbol: 'DJIUSD', heads: [{ trainingSymbol: 'DJIUSD' }, { trainingSymbol: 'DJIUSD' }, { trainingSymbol: 'DJIUSD' }] }, 'DJIUSD'),
    ['BUNDLE_TRAINING_UNIVERSE_UNDECLARED']
  );
});

const bundle = (
  bundleId: string,
  statuses: [string, string, string],
  candidateShadow = false,
  executionEligible = true
) => ({
  bundleId,
  trainingSymbol: 'EURUSD',
  candidateShadow,
  executionEligible,
  heads: [5, 15, 30].map((horizon, index) => ({
    trainingSymbol: 'EURUSD',
    bundleId,
    modelType: `unified_market_${horizon}m`,
    modelVersion: `${bundleId}-${horizon}m`,
    status: statuses[index],
    stateVersion: 'unified-market-v7',
    labelContract: {
      version: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
      costModel: 'spread_plus_max_25pct_spread_3pct_risk_v1',
      stopAtrMultiplier: .75,
      minimumRiskReward: 2,
      targetAtrMultiplier: 1.5
    }
  }))
});

test('approved coherent bundle always wins over a newer research candidate', () => {
  const approved = bundle('approved', ['approved', 'approved', 'deployed']);
  const candidate = bundle('candidate', ['rejected', 'trained', 'rejected'], true, false);
  const selected = selectUnifiedInferenceBundle(approved, candidate);
  assert.equal(selected.bundle?.bundleId, 'approved');
  assert.equal(selected.mode, 'approved_shadow');
  assert.equal(selected.executionEligible, true);
});

test('complete rejected/trained bundle is admitted only with explicit candidate-shadow contract', () => {
  const candidate = bundle('candidate', ['rejected', 'trained', 'rejected'], true, false);
  const selected = selectUnifiedInferenceBundle(null, candidate);
  assert.equal(selected.bundle?.bundleId, 'candidate');
  assert.equal(selected.mode, 'candidate_shadow');
  assert.equal(selected.executionEligible, false);

  assert.equal(
    selectUnifiedInferenceBundle(null, { ...candidate, candidateShadow: false }).mode,
    'waiting'
  );
  assert.equal(
    selectUnifiedInferenceBundle(null, { ...candidate, executionEligible: true }).mode,
    'waiting'
  );
});

test('candidate-shadow refuses incomplete, mixed-bundle, or approved heads', () => {
  const candidate = bundle('candidate', ['rejected', 'trained', 'rejected'], true, false);
  assert.equal(
    selectUnifiedInferenceBundle(null, { ...candidate, heads: candidate.heads.slice(0, 2) }).mode,
    'waiting'
  );
  assert.equal(
    selectUnifiedInferenceBundle(null, {
      ...candidate,
      heads: candidate.heads.map((head, index) => index === 1 ? { ...head, bundleId: 'other' } : head)
    }).mode,
    'waiting'
  );
  assert.equal(
    selectUnifiedInferenceBundle(null, bundle('candidate', ['rejected', 'approved', 'rejected'], true, false)).mode,
    'waiting'
  );
});

test('candidate-shadow refuses a complete bundle with a stale label contract', () => {
  const candidate = bundle('candidate', ['rejected', 'trained', 'rejected'], true, false);
  const stale = {
    ...candidate,
    heads: candidate.heads.map((head) => ({
      ...head,
      labelContract: {
        ...head.labelContract,
        version: 'cost_adjusted_first_passage_min_2R_net_1R_net_v2'
      }
    }))
  };
  assert.equal(selectUnifiedInferenceBundle(null, stale).mode, 'waiting');
});

test('flat coordinator refuses sequence challenger bundles', () => {
  const candidate = bundle('tcn-candidate', ['rejected', 'trained', 'rejected'], true, false);
  const sequence = {
    ...candidate,
    requestedAlgorithm: 'temporal_cnn',
    heads: candidate.heads.map((head) => ({
      ...head,
      algorithm: 'temporal_cnn',
      architecture: 'causal_tcn_v1',
      inputContract: {
        kind: 'causal_sequence',
        sequence_length: 64,
        base_feature_count: 242
      },
      labelContract: {
        ...head.labelContract,
        sequenceContractVersion: 'causal-sequence-v1'
      }
    }))
  };
  assert.equal(selectUnifiedInferenceBundle(null, sequence).mode, 'waiting');
});

test('candidate-shadow hard boundary allows feedback records and no execution side effects', () => {
  const recordEffects: UnifiedSideEffect[] = ['prediction_record', 'decision_record'];
  const executionEffects: UnifiedSideEffect[] = ['signal_generate', 'paper_open', 'risk_guard', 'mt5_order'];
  for (const effect of recordEffects) assert.equal(unifiedSideEffectAllowed('candidate_shadow', effect), true, effect);
  for (const effect of executionEffects) assert.equal(unifiedSideEffectAllowed('candidate_shadow', effect), false, effect);
  // Existing positions are always marked/closed even while no bundle can
  // authorize a fresh entry.
  assert.equal(unifiedSideEffectAllowed('candidate_shadow', 'paper_mark'), true);
  assert.equal(unifiedSideEffectAllowed('waiting', 'paper_mark'), true);
  assert.equal(unifiedSideEffectAllowed('approved_shadow', 'paper_open'), true);
  assert.equal(unifiedSideEffectAllowed('approved_shadow', 'risk_guard'), false);
  assert.equal(unifiedSideEffectAllowed('approved_shadow', 'mt5_order'), false);
});

test('candidate-paper remains isolated and rejected heads can never enter direct Demo execution', () => {
  const candidate = bundle('candidate', ['rejected', 'trained', 'rejected'], true, false);
  const selected = selectUnifiedInferenceBundle(null, candidate, true);
  assert.equal(selected.mode, 'candidate_paper');
  assert.equal(selected.executionEligible, false);

  for (const effect of ['prediction_record', 'decision_record', 'paper_mark', 'signal_generate', 'paper_open'] as UnifiedSideEffect[]) {
    assert.equal(unifiedSideEffectAllowed('candidate_paper', effect), true, effect);
  }
  assert.equal(unifiedSideEffectAllowed('candidate_paper', 'risk_guard'), false);
  assert.equal(unifiedSideEffectAllowed('candidate_paper', 'mt5_order'), false);
  const direct = selectUnifiedInferenceBundle(null, candidate, false, true);
  assert.equal(direct.mode, 'candidate_shadow');
  assert.equal(direct.executionEligible, false);
  const rejectedExploration = selectUnifiedInferenceBundle(
    null,
    candidate,
    false,
    true,
    true
  );
  assert.equal(rejectedExploration.mode, 'candidate_shadow');
  assert.equal(rejectedExploration.executionEligible, false);

  const passed = bundle(
    'passed-candidate',
    ['trained', 'trained', 'trained'],
    true,
    false
  );
  const qualifiedDirect = selectUnifiedInferenceBundle(
    null,
    passed,
    false,
    true
  );
  assert.equal(qualifiedDirect.mode, 'candidate_demo');
  assert.equal(qualifiedDirect.executionEligible, false);
  for (const effect of ['prediction_record', 'decision_record', 'paper_mark', 'signal_generate', 'risk_guard', 'mt5_order'] as UnifiedSideEffect[]) {
    assert.equal(unifiedSideEffectAllowed('candidate_demo', effect), true, effect);
  }
  assert.equal(unifiedSideEffectAllowed('candidate_demo', 'paper_open'), false);

  assert.deepEqual(unifiedCandidatePaperEnvironmentReasons({
    UNIFIED_CANDIDATE_PAPER_ENABLED: 'true',
    TRADING_MODE: 'demo',
    LIVE_TRADING_ENABLED: 'false'
  } as NodeJS.ProcessEnv), []);
  assert.deepEqual(unifiedCandidatePaperEnvironmentReasons({
    UNIFIED_CANDIDATE_PAPER_ENABLED: 'true',
    TRADING_MODE: 'live',
    LIVE_TRADING_ENABLED: 'true'
  } as NodeJS.ProcessEnv), [
    'CANDIDATE_PAPER_REQUIRES_DEMO_MODE',
    'CANDIDATE_PAPER_BLOCKED_WHEN_LIVE_ENABLED'
  ]);
  assert.deepEqual(unifiedCandidateDemoExecutionEnvironmentReasons({
    UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED: 'true',
    UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED: 'true',
    TRADING_MODE: 'demo',
    LIVE_TRADING_ENABLED: 'false',
    AUTO_TRADE_ENABLED: 'true',
    SIGNAL_ONLY_MODE: 'false'
  } as NodeJS.ProcessEnv), []);
  assert.ok(unifiedCandidateDemoExecutionEnvironmentReasons({
    UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED: 'true',
    UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED: 'true',
    TRADING_MODE: 'live',
    LIVE_TRADING_ENABLED: 'true',
    AUTO_TRADE_ENABLED: 'true',
    SIGNAL_ONLY_MODE: 'false'
  } as NodeJS.ProcessEnv).includes('UNIFIED_CANDIDATE_DEMO_MODE_REQUIRED'));
  assert.ok(unifiedCandidateRejectedDemoExplorationEnvironmentReasons({
    UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED: 'true',
    UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED: 'true',
    UNIFIED_CANDIDATE_DEMO_ALLOW_REJECTED_EXPLORATION: 'true',
    TRADING_MODE: 'demo',
    LIVE_TRADING_ENABLED: 'false',
    AUTO_TRADE_ENABLED: 'true',
    SIGNAL_ONLY_MODE: 'false'
  } as NodeJS.ProcessEnv).includes('UNIFIED_CANDIDATE_REJECTED_EXECUTION_FORBIDDEN'));
  assert.ok(unifiedCandidateRejectedDemoExplorationEnvironmentReasons({
    UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED: 'true',
    UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED: 'true',
    UNIFIED_CANDIDATE_DEMO_ALLOW_REJECTED_EXPLORATION: 'true',
    TRADING_MODE: 'live',
    LIVE_TRADING_ENABLED: 'true',
    AUTO_TRADE_ENABLED: 'true',
    SIGNAL_ONLY_MODE: 'false'
  } as NodeJS.ProcessEnv).includes('UNIFIED_CANDIDATE_DEMO_MODE_REQUIRED'));
});

test('candidate-demo expected R charges flat outcomes as time exits, not full stops', () => {
  const edge = unifiedCandidateDemoExpectedEdge({
    chosenProbability: .22,
    oppositeProbability: .10,
    flatProbability: .68,
    netRewardR: 1.9,
    netLossR: 1.1,
    executionCostR: .03,
    flatPenaltyR: .05
  });
  assert.ok(Math.abs(edge - .274) < 1e-12);
  assert.ok(edge > 0);
});

test('healthy collector freshness is independent of the age of the last relevant headline', () => {
  recordSuccessfulNewsFeedCollection('2026-07-28T10:00:00.000Z');
  assert.equal(successfulNewsFeedAgeSeconds(Date.parse('2026-07-28T10:00:45.000Z')), 45);
});

test('a fresh successful collector turns cluster absence into quiet news, never stale health', () => {
  assert.equal(effectiveUnifiedNewsQuality('missing', 45, 1_800), 'empty');
  assert.equal(effectiveUnifiedNewsQuality('missing', undefined, 1_800), 'missing');
  assert.equal(effectiveUnifiedNewsQuality('missing', 1_801, 1_800), 'missing');
  assert.equal(effectiveUnifiedNewsQuality('observed', 10_000, 1_800), 'observed');
  assert.equal(effectiveUnifiedNewsQuality('empty', undefined, 1_800), 'empty');
});

test('candidate-paper keeps raw three-class probability separate from conditional direction confidence', () => {
  const heads = [5, 15, 30].map((horizonMinutes) => ({
    horizonMinutes,
    modelVersion: `candidate-${horizonMinutes}m`,
    prediction: 0 as const,
    confidence: .68,
    pUp: .22,
    pDown: .10,
    pFlat: .68,
    status: 'predicted' as const,
    detail: 'MODEL_ABSTAINED'
  }));
  const policy = unifiedCandidatePaperPolicy(heads, .20, .56, .03);
  assert.equal(policy.decision, 'buy');
  assert.ok(Math.abs(policy.directionalMass - .32) < 1e-12);
  assert.ok(Math.abs(policy.unconditionalDirectionProbability - .22) < 1e-12);
  assert.ok(Math.abs(policy.conditionalConfidence - .6875) < 1e-12);
  assert.ok(policy.conditionalConfidence > policy.unconditionalDirectionProbability);
  assert.deepEqual(policy.reasons, []);
});

test('candidate-paper preserves a missing calendar feed as a hard blocker', () => {
  assert.deepEqual(unifiedCandidatePaperBlockingReasons([
    'CALENDAR_STATE_MISSING',
    'HORIZON_HEAD_ABSTAINED',
    'NET_EXPECTED_EDGE_BELOW_THRESHOLD',
    'NEWS_DIRECTION_CONFLICT_WITH_MODEL',
    'CALENDAR_HIGH_IMPACT_BLACKOUT',
    'HEAD_FEATURE_CONTRACT_MISMATCH'
  ]), [
    'CALENDAR_STATE_MISSING',
    'NEWS_DIRECTION_CONFLICT_WITH_MODEL',
    'CALENDAR_HIGH_IMPACT_BLACKOUT',
    'HEAD_FEATURE_CONTRACT_MISMATCH'
  ]);
});

test('heartbeat detects a candidate-shadow bundle while the market is closed', () => {
  const closed: UnifiedInferenceResult = {
    symbol: 'EURUSD',
    timestamp: '2026-07-24T20:59:00.000Z',
    bundleId: 'candidate',
    decision: 'waiting',
    executionStage: 'candidate_shadow',
    executionEligible: false,
    confidence: 0,
    edgeR: 0,
    newsBlackout: false,
    calendarQuality: 'observed',
    heads: [],
    reasons: ['MARKET_SESSION_CLOSED']
  };

  assert.deepEqual(summarizeUnifiedInferenceRuntime([closed]), {
    failed: 0,
    ready: 0,
      candidateShadow: 1,
      candidatePaper: 0,
      candidateDemo: 0,
      learningCanary: 0,
      marketSessionClosed: 1
  });
});

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildUnifiedDecisionJournalPayload,
  selectUnifiedLearningCanaryBundle,
  summarizeUnifiedInferenceRuntime,
  type UnifiedInferenceResult,
  UNIFIED_LEARNING_CANARY_XAUUSD_OFF_SESSION_EXECUTION_BLOCKER,
  unifiedLearningCanaryEnvironmentReasons,
  unifiedLearningCanaryXauusdOffSessionExecutionGuard,
  unifiedPaperDecisionKey,
  unifiedSideEffectAllowed
} from '../src/unified-market-inference';
import {
  unifiedLearningCanaryLineageReasons,
  unifiedSourceModelVersionsHash
} from '../src/trading-execution';

const candidate = (statuses: [string, string, string], trainingSymbol = 'EURUSD') => ({
  bundleId: 'bundle-eurusd-rejected-v1',
  trainingSymbol,
  candidateShadow: true,
  executionEligible: false,
  heads: [5, 15, 30].map((horizon, index) => ({
    bundleId: 'bundle-eurusd-rejected-v1',
    trainingSymbol,
    modelType: `unified_market_${horizon}m`,
    modelVersion: `eurusd-${horizon}m-v1`,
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

test('learning canary requires explicit non-Live Demo execution environment', () => {
  assert.deepEqual(unifiedLearningCanaryEnvironmentReasons({
    UNIFIED_LEARNING_CANARY_ENABLED: 'true',
    TRADING_MODE: 'demo',
    LIVE_TRADING_ENABLED: 'false',
    AUTO_TRADE_ENABLED: 'true',
    SIGNAL_ONLY_MODE: 'false'
  }), []);
  assert.ok(unifiedLearningCanaryEnvironmentReasons({
    UNIFIED_LEARNING_CANARY_ENABLED: 'true',
    TRADING_MODE: 'live',
    LIVE_TRADING_ENABLED: 'true',
    AUTO_TRADE_ENABLED: 'true',
    SIGNAL_ONLY_MODE: 'false'
  }).includes('UNIFIED_LEARNING_CANARY_BLOCKED_WHEN_LIVE_ENABLED'));
});

test('only an exact-symbol bundle with at least one rejected head enters canary', () => {
  const selected = selectUnifiedLearningCanaryBundle(
    candidate(['trained', 'rejected', 'trained']),
    true,
    'EURUSD'
  );
  assert.equal(selected?.mode, 'learning_canary');
  assert.equal(selected?.executionEligible, false);
  assert.equal(selectUnifiedLearningCanaryBundle(candidate(['trained', 'trained', 'trained']), true, 'EURUSD'), null);
  assert.equal(selectUnifiedLearningCanaryBundle(candidate(['trained', 'rejected', 'trained']), true, 'XAUUSD'), null);
  assert.equal(selectUnifiedLearningCanaryBundle(candidate(['trained', 'rejected', 'trained']), false, 'EURUSD'), null);
});

test('learning canary has an isolated decision key and side-effect boundary', () => {
  const candidateKey = unifiedPaperDecisionKey('bundle', 'EURUSD', '2026-08-11T10:00:00.000Z', 'candidate_demo');
  const canaryKey = unifiedPaperDecisionKey('bundle', 'EURUSD', '2026-08-11T10:00:00.000Z', 'learning_canary');
  assert.notEqual(canaryKey, candidateKey);
  for (const effect of ['signal_generate', 'risk_guard', 'mt5_order'] as const) {
    assert.equal(unifiedSideEffectAllowed('learning_canary', effect), true);
  }
  assert.equal(unifiedSideEffectAllowed('learning_canary', 'paper_open'), false);
});

test('XAUUSD learning-canary off-session execution guard is explicit and default-off', () => {
  const defaultOff = unifiedLearningCanaryXauusdOffSessionExecutionGuard({
    mode: 'learning_canary',
    symbol: 'XAUUSD',
    session: 'off_session'
  }, {});
  assert.equal(defaultOff.enabled, false);
  assert.equal(defaultOff.blocked, false);
  assert.equal(defaultOff.blocker, null);
  assert.equal(defaultOff.preflightAllowed, true);
  assert.equal(defaultOff.orderAllowed, true);
  assert.equal(defaultOff.decisionTelemetryPreserved, true);

  const enabled = unifiedLearningCanaryXauusdOffSessionExecutionGuard({
    mode: 'learning_canary',
    symbol: 'xauusd',
    session: 'off_session'
  }, {
    UNIFIED_LEARNING_CANARY_XAUUSD_OFF_SESSION_EXECUTION_GUARD_ENABLED: 'true'
  });
  assert.equal(enabled.enabled, true);
  assert.equal(enabled.blocked, true);
  assert.equal(
    enabled.blocker,
    UNIFIED_LEARNING_CANARY_XAUUSD_OFF_SESSION_EXECUTION_BLOCKER
  );
  assert.equal(enabled.preflightAllowed, false);
  assert.equal(enabled.orderAllowed, false);
  assert.equal(enabled.decisionTelemetryPreserved, true);
});

test('XAUUSD off-session guard cannot affect approved, candidate, other-symbol, or active-session execution', () => {
  const env = {
    UNIFIED_LEARNING_CANARY_XAUUSD_OFF_SESSION_EXECUTION_GUARD_ENABLED: 'true'
  };
  const unaffected = [
    { mode: 'approved_shadow' as const, symbol: 'XAUUSD', session: 'off_session' },
    { mode: 'candidate_demo' as const, symbol: 'XAUUSD', session: 'off_session' },
    { mode: 'candidate_paper' as const, symbol: 'XAUUSD', session: 'off_session' },
    { mode: 'learning_canary' as const, symbol: 'EURUSD', session: 'off_session' },
    { mode: 'learning_canary' as const, symbol: 'XAUUSD', session: 'london' }
  ];
  for (const input of unaffected) {
    const audit = unifiedLearningCanaryXauusdOffSessionExecutionGuard(input, env);
    assert.equal(audit.blocked, false, JSON.stringify(input));
    assert.equal(audit.preflightAllowed, true, JSON.stringify(input));
    assert.equal(audit.orderAllowed, true, JSON.stringify(input));
  }
});

test('learning canary lineage binds the exact three heads and 242-vector contract', () => {
  const sourceModelVersions = {
    unified5m: 'eurusd-5m-v1',
    unified15m: 'eurusd-15m-v1',
    unified30m: 'eurusd-30m-v1'
  };
  const sourceModelVersionsHash = unifiedSourceModelVersionsHash(sourceModelVersions);
  assert.deepEqual(unifiedLearningCanaryLineageReasons({
    symbol: 'EURUSD',
    modelVersion: 'bundle-eurusd-rejected-v1',
    trainingSymbol: 'EURUSD',
    coordinatorBundleId: 'bundle-eurusd-rejected-v1',
    sourceModelVersions,
    sourceModelVersionsHash: sourceModelVersionsHash ?? undefined,
    decisionKey: 'unified:unified-market-v7:bundle-eurusd-rejected-v1:EURUSD:closed-candle:learning_canary',
    featureVectorHash: 'a'.repeat(64),
    stateVersion: 'unified-market-v7',
    featureCount: 242,
    trainingScopeContract: 'single-symbol-supervised-v1',
    experienceUse: 'explicit_tagged_experience_only'
  }), []);
  assert.ok(unifiedLearningCanaryLineageReasons({
    symbol: 'XAUUSD',
    modelVersion: 'bundle-eurusd-rejected-v1',
    trainingSymbol: 'EURUSD',
    coordinatorBundleId: 'bundle-eurusd-rejected-v1',
    sourceModelVersions: { ...sourceModelVersions, expert_news: 'forbidden-extra-key' },
    sourceModelVersionsHash: sourceModelVersionsHash ?? undefined,
    decisionKey: 'wrong-symbol',
    featureVectorHash: 'a'.repeat(64),
    stateVersion: 'unified-market-v7',
    featureCount: 242,
    trainingScopeContract: 'single-symbol-supervised-v1',
    experienceUse: 'explicit_tagged_experience_only'
  }).includes('UNIFIED_LEARNING_CANARY_SOURCE_MODELS_INVALID'));
});

test('both learning-canary decision writes preserve one accepted lineage and final telemetry', () => {
  const featureNames = Array.from({ length: 242 }, (_, index) => `f_${index}`);
  const features = featureNames.map((_, index) => index / 242);
  const sourceModelVersions = {
    unified5m: 'eurusd-5m-v1',
    unified15m: 'eurusd-15m-v1',
    unified30m: 'eurusd-30m-v1'
  };
  const sourceModelVersionsHash = unifiedSourceModelVersionsHash(sourceModelVersions);
  const decisionKey = 'unified:unified-market-v7:bundle-eurusd-rejected-v1:EURUSD:2026-08-18T08:13:00.000Z:learning_canary';
  const base: UnifiedInferenceResult = {
    symbol: 'EURUSD',
    timestamp: '2026-08-18T08:13:00.000Z',
    bundleId: 'bundle-eurusd-rejected-v1',
    decisionKey,
    decision: 'learning_canary',
    action: 'buy',
    dominantDirection: 'buy',
    executionStage: 'learning_canary',
    executionEligible: false,
    shadowDecision: 'buy',
    confidence: .6,
    edgeR: .25,
    newsBlackout: false,
    newsQuality: 'observed',
    newsScore: 0,
    newsConflict: false,
    calendarQuality: 'observed',
    heads: [],
    reasons: [],
    executionSnapshot: {
      status: 'not_attempted',
      accepted: false,
      blocked: false,
      source: 'demo'
    }
  };
  const context = {
    riskDecision: {
      proposedDecision: 'buy',
      decisionGatePassed: true,
      executionEligible: false
    },
    featureNames,
    features,
    featureVectorHash: 'a'.repeat(64),
    stateVersion: 'unified-market-v7',
    labelContractVersion: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
    trainingSymbol: 'EURUSD',
    coordinatorBundleId: 'bundle-eurusd-rejected-v1',
    sourceModelVersions,
    sourceModelVersionsHash
  };
  const finalRecord: UnifiedInferenceResult = {
    ...base,
    signalId: 'ulcan_signal_v1',
    demoExecution: 'filled',
    executionSnapshot: {
      status: 'filled',
      signalId: 'ulcan_signal_v1',
      accepted: true,
      blocked: false,
      source: 'demo',
      accountMode: 'demo'
    }
  };

  const pre = buildUnifiedDecisionJournalPayload(base, context);
  const final = buildUnifiedDecisionJournalPayload(finalRecord, context);
  const lineageKeys = [
    'trainingSymbol',
    'coordinatorBundleId',
    'sourceModelVersions',
    'sourceModelVersionsHash',
    'featureCount',
    'trainingScopeContract',
    'experienceUse',
    'explorationOnly',
    'promotionEligible',
    'approvedPerformanceEligible',
    'automaticApprovalAllowed'
  ];
  for (const key of lineageKeys) assert.deepEqual(final[key], pre[key]);
  for (const payload of [pre, final]) {
    assert.deepEqual(unifiedLearningCanaryLineageReasons({
      symbol: String(payload.symbol),
      modelVersion: String(payload.bundleId),
      trainingSymbol: String(payload.trainingSymbol),
      coordinatorBundleId: String(payload.coordinatorBundleId),
      sourceModelVersions: payload.sourceModelVersions as Record<string, string>,
      sourceModelVersionsHash: String(payload.sourceModelVersionsHash),
      decisionKey: String(payload.decisionKey),
      featureVectorHash: String(payload.featureVectorHash),
      stateVersion: String(payload.stateVersion),
      featureCount: Number(payload.featureCount),
      trainingScopeContract: payload.trainingScopeContract as 'single-symbol-supervised-v1',
      experienceUse: payload.experienceUse as 'explicit_tagged_experience_only'
    }), []);
    assert.equal(payload.explorationOnly, true);
    assert.equal(payload.promotionEligible, false);
    assert.equal(payload.approvedPerformanceEligible, false);
    assert.equal(payload.automaticApprovalAllowed, false);
    assert.equal((payload.featureNames as string[]).length, 242);
  }
  assert.equal(final.demoExecution, 'filled');
  assert.equal(final.signalId, 'ulcan_signal_v1');
  assert.equal((final.executionSnapshot as Record<string, unknown>).status, 'filled');
});

test('a future learning-canary lineage failure is counted as a failed cycle', () => {
  const invalid: UnifiedInferenceResult = {
    symbol: 'EURUSD',
    decision: 'waiting',
    executionStage: 'learning_canary',
    executionEligible: false,
    confidence: 0,
    edgeR: 0,
    newsBlackout: false,
    calendarQuality: 'missing',
    heads: [],
    reasons: ['UNIFIED_LEARNING_CANARY_LINEAGE_INVALID']
  };
  assert.equal(summarizeUnifiedInferenceRuntime([invalid]).failed, 1);
});

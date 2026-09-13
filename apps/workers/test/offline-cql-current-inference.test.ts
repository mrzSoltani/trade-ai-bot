import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  buildOfflineCqlCurrentPredictionRecord,
  clearOfflineCqlCurrentInferenceCacheForTests,
  clearOfflineCqlPolicyDiscoveryCacheForTests,
  discoverOfflineCqlPolicies,
  OFFLINE_CQL_ALGORITHM,
  OFFLINE_CQL_ARTIFACT_CONTRACT,
  offlineCqlPolicyCompatibilityReason,
  resolveOfflineCqlCurrentState,
  runOfflineCqlCurrentInference,
  validateOfflineCqlPolicyArtifact,
  type OfflineCqlCurrentState,
  type OfflineCqlPolicyArtifact,
  type OfflineCqlPrediction
} from '../src/offline-cql-current-inference';
import {
  canonicalCoordinatorExpert,
  FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION,
  NEXT_OPEN_FILL_POLICY
} from '../src/bounded-expert-coordinator';
import {
  OFFLINE_RL_ACTION_CONTRACT_VERSION,
  OFFLINE_RL_TRANSITION_CONTRACT_VERSION
} from '../src/rl-training';
import { unifiedRlFeatureSetHash } from '../src/unified-rl-critic';
import { UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION } from '../src/unified-market-training';
import {
  UNIFIED_CURRENT_DECISION_STATE_CONTRACT_VERSION,
  UNIFIED_CURRENT_COST_MODEL_VERSION,
  type UnifiedCurrentDecisionState
} from '../src/unified-current-decision-state';

const featureNames = ['feature_a', 'feature_b'];
const artifactBytes = Buffer.from('valid-offline-cql-test-artifact');
const artifactSha256 = createHash('sha256').update(artifactBytes).digest('hex');

const metadata = (
  root: string,
  policyVersion: string,
  createdAt: string,
  overrides: Record<string, unknown> = {}
): Record<string, unknown> => ({
  artifactContract: OFFLINE_CQL_ARTIFACT_CONTRACT,
  policyVersion,
  algorithm: OFFLINE_CQL_ALGORITHM,
  architecture: 'terminal_contextual_cql_mlp_hold_zero_v1',
  status: 'rejected',
  createdAt,
  artifactPath: path.join(root, `${policyVersion}.pt`),
  artifactSha256,
  researchOnly: true,
  shadowOnly: true,
  executionAllowed: false,
  autoDeployAllowed: false,
  authorityWeight: 0,
  symbol: 'XAUUSD',
  timeframe: 'M1',
  stateVersion: 'unified-market-v7',
  featureNames,
  featureCount: featureNames.length,
  featureSetHash: unifiedRlFeatureSetHash(featureNames),
  datasetLineage: 'a'.repeat(64),
  transitionFingerprint: 'b'.repeat(64),
  transitionContractVersion: OFFLINE_RL_TRANSITION_CONTRACT_VERSION,
  actionContractVersion: OFFLINE_RL_ACTION_CONTRACT_VERSION,
  rewardContractVersion: 'unified-demo-fast-profit-target-and-explicit-weight-v3',
  qualityGate: { passed: false, reasons: ['LOCKED_OPE_NOT_POSITIVE'] },
  ...overrides
});

const writePolicy = async (
  root: string,
  policyVersion: string,
  createdAt: string,
  overrides: Record<string, unknown> = {}
): Promise<void> => {
  await writeFile(path.join(root, `${policyVersion}.pt`), artifactBytes);
  await writeFile(
    path.join(root, `${policyVersion}.metadata.json`),
    JSON.stringify(metadata(root, policyVersion, createdAt, overrides))
  );
};

const policy = (
  overrides: Partial<OfflineCqlPolicyArtifact> = {}
): OfflineCqlPolicyArtifact => ({
  policyVersion: 'offline-cql-XAUUSD-test',
  algorithm: OFFLINE_CQL_ALGORITHM,
  architecture: 'terminal_contextual_cql_mlp_hold_zero_v1',
  status: 'rejected',
  createdAt: '2026-08-10T11:59:00.000Z',
  artifactPath: 'offline-cql-XAUUSD-test.pt',
  artifactSha256,
  symbol: 'XAUUSD',
  timeframe: 'M1',
  stateVersion: 'unified-market-v7',
  featureNames,
  featureCount: featureNames.length,
  featureSetHash: unifiedRlFeatureSetHash(featureNames),
  datasetLineage: 'a'.repeat(64),
  transitionFingerprint: 'b'.repeat(64),
  transitionContractVersion: OFFLINE_RL_TRANSITION_CONTRACT_VERSION,
  actionContractVersion: OFFLINE_RL_ACTION_CONTRACT_VERSION,
  rewardContractVersion: 'unified-demo-fast-profit-target-and-explicit-weight-v3',
  qualityGatePassed: false,
  ...overrides
});

const unifiedState = (
  overrides: Partial<UnifiedCurrentDecisionState> = {}
): UnifiedCurrentDecisionState => ({
  contractVersion: UNIFIED_CURRENT_DECISION_STATE_CONTRACT_VERSION,
  symbol: 'XAUUSD',
  timeframe: 'M1',
  timestamp: '2026-08-10T12:00:00.000Z',
  eventTime: '2026-08-10T11:59:00.000Z',
  horizonMinutes: 5,
  featureNames,
  features: [.1, -.2],
  row: {},
  recentRows: [],
  decisionPrice: 3_400,
  riskDistance: 2,
  targetDistance: 4.5,
  transactionCost: .00012,
  minimumRiskReward: 2,
  stateVersion: 'unified-market-v7',
  featureSetVersion: 'unified-market-v7',
  datasetVersion: 'unified-market-test',
  manifestId: 'manifest-test',
  labelContractVersion: UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
  fillPolicy: NEXT_OPEN_FILL_POLICY,
  costModelVersion: UNIFIED_CURRENT_COST_MODEL_VERSION,
  feedbackContractVersion: FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION,
  feedbackMaturityAt: '2026-08-10T12:05:00.000Z',
  ...overrides
});

const currentState = (): OfflineCqlCurrentState => {
  const resolved = resolveOfflineCqlCurrentState(
    unifiedState(),
    'XAUUSD',
    new Date('2026-08-10T12:00:30.000Z')
  );
  assert.equal(resolved.reason, 'OFFLINE_CQL_EXACT_CURRENT_UNIFIED_ROW_READY');
  assert.ok(resolved.state);
  return resolved.state;
};

const prediction = (
  overrides: Partial<OfflineCqlPrediction> = {}
): OfflineCqlPrediction => ({
  policy_version: 'offline-cql-XAUUSD-test',
  algorithm: OFFLINE_CQL_ALGORITHM,
  action: 1,
  action_name: 'target_long',
  confidence: .70,
  probabilities: {
    hold: .10,
    target_long: .70,
    target_short: .20
  },
  q_values: { hold: 0, target_long: .01, target_short: -.01 },
  status: 'rejected',
  research_only: true,
  shadow_only: true,
  execution_allowed: false,
  ...overrides
});

test('CQL artifact discovery verifies checksum/safety and selects the newest policy per symbol', async (context) => {
  const root = await mkdtemp(path.join(os.tmpdir(), 'offline-cql-current-'));
  context.after(async () => { await rm(root, { recursive: true, force: true }); });
  await writePolicy(
    root,
    'offline-cql-XAUUSD-old',
    '2026-08-10T10:00:00.000Z'
  );
  await writePolicy(
    root,
    'offline-cql-XAUUSD-new',
    '2026-08-10T11:00:00.000Z'
  );
  const discovery = await discoverOfflineCqlPolicies({
    artifactRoot: root,
    allowRejectedShadow: true,
    bypassCache: true
  });
  assert.equal(discovery.validPolicies, 2);
  assert.equal(
    discovery.latestBySymbol.get('XAUUSD')?.policyVersion,
    'offline-cql-XAUUSD-new'
  );

  await writeFile(
    path.join(root, 'offline-cql-XAUUSD-new.pt'),
    Buffer.from('corrupted')
  );
  const invalid = await validateOfflineCqlPolicyArtifact(
    metadata(root, 'offline-cql-XAUUSD-new', '2026-08-10T11:00:00.000Z'),
    path.join(root, 'offline-cql-XAUUSD-new.metadata.json'),
    root,
    true
  );
  assert.equal(invalid.policy, null);
  assert.equal(invalid.reason, 'OFFLINE_CQL_ARTIFACT_INTEGRITY_FAILED');
});

test('rejected CQL artifacts remain fail-closed when rejected Shadow inference is disabled', async (context) => {
  const root = await mkdtemp(path.join(os.tmpdir(), 'offline-cql-disabled-'));
  context.after(async () => { await rm(root, { recursive: true, force: true }); });
  const version = 'offline-cql-XAUUSD-rejected';
  await writePolicy(root, version, '2026-08-10T11:00:00.000Z');
  const result = await validateOfflineCqlPolicyArtifact(
    metadata(root, version, '2026-08-10T11:00:00.000Z'),
    path.join(root, `${version}.metadata.json`),
    root,
    false
  );
  assert.equal(result.policy, null);
  assert.equal(result.reason, 'OFFLINE_CQL_REJECTED_SHADOW_DISABLED');
});

test('two inference cycles reuse bounded policy validation instead of re-hashing PT history', async (context) => {
  clearOfflineCqlPolicyDiscoveryCacheForTests();
  const root = await mkdtemp(path.join(os.tmpdir(), 'offline-cql-cache-'));
  context.after(async () => {
    clearOfflineCqlPolicyDiscoveryCacheForTests();
    await rm(root, { recursive: true, force: true });
  });
  const version = 'offline-cql-XAUUSD-cache';
  await writePolicy(root, version, '2026-08-10T11:00:00.000Z');
  const first = await discoverOfflineCqlPolicies({
    artifactRoot: root,
    allowRejectedShadow: true
  });
  await writeFile(path.join(root, `${version}.pt`), Buffer.from('corrupted'));
  const second = await discoverOfflineCqlPolicies({
    artifactRoot: root,
    allowRejectedShadow: true
  });
  assert.equal(first, second);
  assert.equal(second.validPolicies, 1);

  const explicitRefresh = await discoverOfflineCqlPolicies({
    artifactRoot: root,
    allowRejectedShadow: true,
    bypassCache: true
  });
  assert.equal(explicitRefresh.validPolicies, 0);
  assert.equal(explicitRefresh.invalidArtifacts, 1);
});

test('CQL current state accepts only the exact shared Unified first-passage contract', () => {
  const resolved = resolveOfflineCqlCurrentState(
    unifiedState(),
    'XAUUSD',
    new Date('2026-08-10T12:00:30.000Z')
  );
  assert.ok(resolved.state);
  assert.equal(resolved.state?.featureSetHash, unifiedRlFeatureSetHash(featureNames));
  assert.equal(resolved.state?.feedbackMaturityAt, '2026-08-10T12:05:00.000Z');

  const wrongCost = resolveOfflineCqlCurrentState(
    unifiedState({ costModelVersion: 'wrong' as never }),
    'XAUUSD',
    new Date('2026-08-10T12:00:30.000Z')
  );
  assert.equal(wrongCost.state, null);
  assert.equal(wrongCost.reason, 'OFFLINE_CQL_UNIFIED_DATASET_CONTRACT_MISMATCH');

  const stale = resolveOfflineCqlCurrentState(
    unifiedState(),
    'XAUUSD',
    new Date('2026-08-10T12:04:00.000Z')
  );
  assert.equal(stale.state, null);
  assert.equal(stale.reason, 'OFFLINE_CQL_CURRENT_UNIFIED_ROW_STALE');
});

test('a policy created after the decision clock can never backfill a prequential opinion', () => {
  assert.equal(
    offlineCqlPolicyCompatibilityReason(
      policy({ createdAt: '2026-08-10T12:00:01.000Z' }),
      currentState()
    ),
    'OFFLINE_CQL_POLICY_NOT_AVAILABLE_AT_DECISION_CLOCK'
  );
});

test('CQL current ModelPrediction is exact-current, feedback eligible, and permanently non-executing', () => {
  const body = buildOfflineCqlCurrentPredictionRecord(
    policy(),
    currentState(),
    prediction(),
    new Date('2026-08-10T12:00:30.000Z')
  );
  assert.equal(body.modelType, 'offline_cql_shadow');
  assert.equal(body.timestamp, '2026-08-10T12:00:00.000Z');
  assert.equal(body.horizon, '5m');
  assert.equal(body.prediction, 1);
  const audit = body.metadata as Record<string, any>;
  assert.equal(audit.feedbackEligible, true);
  assert.equal(audit.prequential, true);
  assert.equal(audit.executionAllowed, false);
  assert.equal(audit.executionEligible, false);
  assert.equal(audit.authorityWeight, 0);
  assert.equal(audit.effectiveDecisionWeight, 0);
  assert.equal(audit.sharedExpertAndRlMaximumWeight, .15);
  assert.equal(audit.feedbackContractVersion, FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION);
  assert.equal(audit.labelContractVersion, UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION);
  assert.equal(audit.fillPolicy, NEXT_OPEN_FILL_POLICY);
  assert.equal(audit.costModelVersion, UNIFIED_CURRENT_COST_MODEL_VERSION);
  assert.equal(audit.counterfactualOutcomesInvented, false);
  assert.equal(audit.allowedUse, 'prequential_feedback_then_bounded_demo_router_only');
  assert.equal(canonicalCoordinatorExpert(audit.algorithm), 'offline_cql');
});

test('recurrent CQL inference records once per exact policy/symbol/clock and then reuses the immutable prediction', async () => {
  clearOfflineCqlCurrentInferenceCacheForTests();
  const selectedPolicy = policy();
  const discovery = {
    artifactRoot: 'test',
    filesScanned: 1,
    validPolicies: 1,
    invalidArtifacts: 0,
    rejectedPoliciesDisabled: 0,
    latestBySymbol: new Map([['XAUUSD', selectedPolicy]]),
    reasons: []
  };
  let predictions = 0;
  const recordedBodies: Record<string, unknown>[] = [];
  const dependencies = {
    now: () => new Date('2026-08-10T12:00:30.000Z'),
    discoverPolicies: async () => discovery,
    loadUnifiedDecisionState: async () => unifiedState(),
    predict: async () => {
      predictions += 1;
      return prediction();
    },
    record: async (body: Record<string, unknown>) => {
      recordedBodies.push(body);
      return true;
    }
  };
  const environment = {
    UNIFIED_RL_TRAINING_SYMBOLS: 'XAUUSD',
    OFFLINE_RL_SHADOW_ENABLED: 'true',
    OFFLINE_RL_CURRENT_SHADOW_ENABLED: 'true'
  };
  const first = await runOfflineCqlCurrentInference(dependencies, environment);
  const second = await runOfflineCqlCurrentInference(dependencies, environment);
  assert.equal(first.summary.predicted, 1);
  assert.equal(first.summary.predictionsRecorded, 1);
  assert.equal(second.summary.unchanged, 1);
  assert.equal(predictions, 1);
  assert.equal(recordedBodies.length, 1);
});

test('multiple CQL policies resolve in parallel so advisory work cannot add one timeout per symbol', async () => {
  clearOfflineCqlCurrentInferenceCacheForTests();
  const symbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'XAUUSD', 'DJIUSD'];
  const latestBySymbol = new Map(symbols.map((symbol) => {
    const version = `offline-cql-${symbol}-parallel`;
    return [symbol, policy({ symbol, policyVersion: version })] as const;
  }));
  let active = 0;
  let maximumConcurrency = 0;
  const result = await runOfflineCqlCurrentInference({
    now: () => new Date('2026-08-10T12:00:30.000Z'),
    discoverPolicies: async () => ({
      artifactRoot: 'test',
      filesScanned: symbols.length,
      validPolicies: symbols.length,
      invalidArtifacts: 0,
      rejectedPoliciesDisabled: 0,
      latestBySymbol,
      reasons: []
    }),
    loadUnifiedDecisionState: async (symbol) => {
      active += 1;
      maximumConcurrency = Math.max(maximumConcurrency, active);
      await new Promise<void>((resolve) => setTimeout(resolve, 25));
      active -= 1;
      return unifiedState({ symbol });
    },
    predict: async (selected) => prediction({
      policy_version: selected.policyVersion
    }),
    record: async () => true
  }, {
    UNIFIED_RL_TRAINING_SYMBOLS: symbols.join(','),
    OFFLINE_RL_SHADOW_ENABLED: 'true',
    OFFLINE_RL_CURRENT_SHADOW_ENABLED: 'true',
    OFFLINE_RL_CURRENT_STATE_WAIT_MS: '500',
    OFFLINE_RL_CURRENT_CYCLE_BUDGET_MS: '2500'
  });
  assert.equal(maximumConcurrency, symbols.length);
  assert.equal(result.summary.predicted, symbols.length);
  assert.equal(result.summary.failed, 0);
});

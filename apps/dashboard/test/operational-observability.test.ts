import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildReadinessGates,
  classifyFreshness,
  deriveDecisionTelemetry,
  type OperationalSnapshot
} from '../lib/operational-observability';

const now = Date.parse('2026-07-23T12:00:00.000Z');

test('freshness distinguishes current, delayed, stale, missing, and clock-skewed timestamps', () => {
  assert.equal(classifyFreshness('2026-07-23T11:59:00.000Z', now, 120_000, 600_000).state, 'fresh');
  assert.equal(classifyFreshness('2026-07-23T11:55:00.000Z', now, 120_000, 600_000).state, 'delayed');
  assert.equal(classifyFreshness('2026-07-23T11:00:00.000Z', now, 120_000, 600_000).state, 'stale');
  assert.equal(classifyFreshness(null, now, 120_000, 600_000).state, 'missing');
  assert.equal(classifyFreshness('2026-07-23T12:05:00.000Z', now, 120_000, 600_000).state, 'future');
});

test('decision telemetry derives entropy and disagreement only from recorded head probabilities', () => {
  const telemetry = deriveDecisionTelemetry({
    recentDecisions: [{
      timestamp: '2026-07-23T11:59:00.000Z',
      symbol: 'EURUSD',
      decision: 'abstain',
      confidence: 0.52,
      regimeProbabilities: { trend: 0.7, range: 0.3 },
      riskDecision: { status: 'blocked' },
      riskPolicyVersion: 'risk-v2',
      heads: [
        { status: 'predicted', prediction: 1, pUp: 1 / 3, pFlat: 1 / 3, pDown: 1 / 3 },
        { status: 'predicted', prediction: -1, pUp: 0.1, pFlat: 0.1, pDown: 0.8 },
        { status: 'missing', prediction: 1, pUp: 1, pFlat: 0, pDown: 0 }
      ]
    }]
  });

  assert.equal(telemetry.symbol, 'EURUSD');
  assert.equal(telemetry.uncertaintySource, 'head_probability_entropy');
  assert.ok(telemetry.probabilityEntropy !== null && telemetry.probabilityEntropy > 0 && telemetry.probabilityEntropy <= 1);
  assert.equal(telemetry.ensembleDisagreement, 0.5);
  assert.equal(telemetry.regime, 'trend');
  assert.equal(telemetry.regimeConfidence, 0.7);
  assert.equal(telemetry.riskDecision, 'blocked');
});

test('missing decision telemetry stays explicitly null instead of manufacturing zeroes', () => {
  const telemetry = deriveDecisionTelemetry({ recentDecisions: [] });

  assert.equal(telemetry.confidence, null);
  assert.equal(telemetry.probabilityEntropy, null);
  assert.equal(telemetry.regime, null);
  assert.equal(telemetry.riskDecision, null);
});

test('candidate_demo reports direct MT5 Demo separately while Live remains locked', () => {
  const snapshot: OperationalSnapshot = {
    system: {
      app: 'api',
      tradingMode: 'demo',
      autoTradeEnabled: true,
      candidateDemoOrderExecutionConfigured: true,
      liveTradingSupported: false,
      disclaimer: 'fixture'
    },
    research: {
      candles: 100,
      ticks: 100,
      technicalFeatures: 100,
      datasetManifests: 2,
      brokerMetadataVersions: 3,
      latestCandleAt: '2026-07-23T11:59:00.000Z',
      latestTickAt: '2026-07-23T11:59:30.000Z'
    },
    unified: {
      inferenceMode: 'candidate_demo',
      bundleReady: false,
      paperEvaluationEnabled: true,
      paperUsesTrainedHeads: false,
      executionEnabled: true,
      legacyExecutionLocked: true,
      candidateDemoExecutionConfigured: true
    },
    risk: null,
    feedback: null,
    agents: null
  };
  const gates = buildReadinessGates(snapshot, now);
  const byId = Object.fromEntries(gates.map((gate) => [gate.id, gate]));

  assert.equal(byId.data_contract?.state, 'ready');
  assert.equal(byId.live_feed?.state, 'ready');
  assert.equal(byId.model_bundle?.state, 'blocked');
  assert.equal(byId.paper_shadow?.state, 'blocked');
  assert.equal(byId.candidate_demo?.state, 'ready');
  assert.match(byId.candidate_demo?.detail ?? '', /rechecked before every order/);
  assert.doesNotMatch(byId.candidate_demo?.detail ?? '', /Mirror|Paper/);
  assert.equal(byId.live_execution?.state, 'blocked');
});

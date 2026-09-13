import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildDecisionJournalEntries,
  enrichTradeWithDecisionSnapshot,
  normalizedDecisionCoreKey,
  summarizeDecisionJournal
} from '../src/reports/decision-journal';

const timestamp = new Date('2026-07-28T12:00:00.000Z');
const core = 'unified-market-v6:bundle-1:XAUUSD:2026-07-28T12:00:00.000Z';
const signalDecisionKey = `unified:${core}:candidate_demo`;
const factorSnapshot = {
  schemaVersion: 'trade-factor-snapshot-v1',
  direction: 'buy',
  factors: { trendSupport: .4, liquidityCostR: .1 }
};

test('decision journal normalizes legacy and canonical decision keys', () => {
  assert.equal(normalizedDecisionCoreKey(core), core);
  assert.equal(normalizedDecisionCoreKey(signalDecisionKey), core);
});

test('decision journal links model evidence through signal, order, position and trade', () => {
  const entries = buildDecisionJournalEntries({
    decisions: [{
      decisionKey: core,
      decisionSchemaVersion: 'unified-decision-journal-v1',
      symbol: 'XAUUSD',
      timestamp,
      action: 'buy',
      dominantDirection: 'buy',
      executionStage: 'candidate_demo',
      confidence: .62,
      edgeR: .18,
      heads: [{
        horizonMinutes: 5,
        modelVersion: 'head-5',
        prediction: 1,
        pUp: .62,
        pFlat: .21,
        pDown: .17,
        status: 'predicted'
      }],
      attribution: factorSnapshot,
      rlPolicyEvidence: {
        schemaVersion: 'unified-rl-policy-evidence-v1',
        policyVersion: 'rl-ppo-unified-v1',
        action: 'target_long',
        effectiveWeight: .2,
        advisoryOnly: true,
        executionAuthority: false
      },
      gateChecks: [{ code: 'EXPECTED_EDGE_ACCEPTED', passed: true, actual: .18, threshold: .05 }],
      marketSnapshot: { buyProbability: .62, flatProbability: .21, sellProbability: .17 },
      featureNames: ['m1_return_1'],
      features: [.002],
      featureVectorHash: 'a'.repeat(64),
      riskDecision: { proposedDecision: 'buy', decisionGatePassed: true, blockingReasons: [] }
    }],
    signals: [{
      signalId: 'ucand_1',
      decisionKey: signalDecisionKey,
      direction: 'buy',
      riskStatus: 'allowed'
    }],
    orders: [{
      signalId: 'ucand_1',
      orderId: 'order-1',
      status: 'filled',
      effectiveRiskReward: 2.1
    }],
    positions: [{
      signalId: 'ucand_1',
      positionId: 'position-1',
      status: 'closed'
    }],
    trades: [{
      signalId: 'ucand_1',
      tradeId: 'trade-1',
      result: 'win',
      source: 'demo',
      pnl: 20,
      rMultiple: 1.2
    }],
    predictions: [{
      symbol: 'XAUUSD',
      timestamp,
      modelVersion: 'head-5',
      horizon: '5m',
      prediction: 1,
      realizedOutcome: {
        status: 'labeled',
        actualDirection: 1,
        correct: true,
        rawReturn: .003,
        edgeReturn: .0002,
        maturedAt: new Date('2026-07-28T12:05:00.000Z')
      }
    }]
  }) as any[];

  assert.equal(entries.length, 1);
  assert.equal(entries[0].execution.status, 'closed');
  assert.equal(entries[0].execution.signal.signalId, 'ucand_1');
  assert.equal(entries[0].execution.order.effectiveRiskReward, 2.1);
  assert.equal(entries[0].execution.trade.rMultiple, 1.2);
  assert.equal(entries[0].feedback.directional.correct, true);
  assert.equal(entries[0].featureSnapshot.count, 1);
  assert.equal(entries[0].factorSnapshot.factors.trendSupport, .4);
  assert.equal(entries[0].rlPolicyEvidence.policyVersion, 'rl-ppo-unified-v1');
  assert.equal(entries[0].rlPolicyEvidence.executionAuthority, false);
  assert.equal(entries[0].contracts.rlPolicyEvidenceVersion, 'unified-rl-policy-evidence-v1');
});

test('no-trade feedback stays counterfactual and is summarized separately from broker results', () => {
  const entries = buildDecisionJournalEntries({
    decisions: [{
      decisionKey: core.replace('XAUUSD', 'EURUSD'),
      symbol: 'EURUSD',
      timestamp,
      action: 'no_trade',
      dominantDirection: 'buy',
      heads: [{ horizonMinutes: 5, modelVersion: 'head-5', pUp: .4, pFlat: .3, pDown: .3 }],
      riskDecision: { proposedDecision: 'abstain', blockingReasons: ['EDGE_TOO_LOW'] }
    }],
    signals: [],
    orders: [],
    positions: [],
    trades: [],
    predictions: [{
      symbol: 'EURUSD',
      timestamp,
      modelVersion: 'head-5',
      horizon: '5m',
      prediction: 0,
      realizedOutcome: {
        status: 'labeled',
        actualDirection: 1,
        correct: false,
        rawReturn: .002,
        edgeReturn: .0002
      }
    }]
  }) as any[];
  const summary = summarizeDecisionJournal(entries) as any;

  assert.equal(entries[0].execution.status, 'not_attempted');
  assert.equal(entries[0].feedback.noTrade.missedDirectionalMove, true);
  assert.equal(summary.noTrade, 1);
  assert.equal(summary.executed, 0);
  assert.equal(summary.noTradeMissedMoveRate, 1);
});

test('trade enrichment recovers factor evidence from both new signals and legacy decisions', () => {
  const fromSignal = enrichTradeWithDecisionSnapshot(
    { tradeId: 'trade-1', auditLineage: { executionId: 'exec-1' } },
    { decisionKey: signalDecisionKey, auditLineage: { factorSnapshot } },
    undefined
  );
  assert.equal(fromSignal.auditLineage.factorSnapshot.factors.trendSupport, .4);
  assert.equal(fromSignal.auditLineage.executionId, 'exec-1');

  const fromLegacyDecision = enrichTradeWithDecisionSnapshot(
    { tradeId: 'trade-2' },
    { decisionKey: signalDecisionKey },
    { decisionKey: core, attribution: factorSnapshot }
  );
  assert.equal(fromLegacyDecision.auditLineage.decisionKey, signalDecisionKey);
  assert.equal(fromLegacyDecision.auditLineage.factorSnapshot.factors.liquidityCostR, .1);
});

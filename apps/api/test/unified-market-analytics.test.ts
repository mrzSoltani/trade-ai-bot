import 'reflect-metadata';
import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildDemoExpertPnlAssociation,
  buildUnifiedMarketAnalytics
} from '../src/models/model-registry.module';

test('Unified analytics is chronological, compact and counts blockers without exposing state vectors', () => {
  const result = buildUnifiedMarketAnalytics([
    {
      timestamp: new Date('2026-08-03T12:02:00.000Z'),
      symbol: 'XAUUSD',
      action: 'no_trade',
      confidence: .18,
      edgeR: .04,
      directionalMass: .25,
      conditionalConfidence: .7,
      marketSnapshot: { costR: .12, spreadPoints: 11 },
      features: [1, 2, 3],
      artifactPath: 'secret/model.zip',
      reasons: ['EDGE_LOW', 'MASS_LOW'],
      heads: [{ horizonMinutes: 5, pUp: .2, pFlat: .7, pDown: .1, confidence: .7, prediction: 0 }],
      rlPolicyEvidence: {
        policyVersion: 'rl-xau-m1-v1',
        status: 'evaluated',
        action: 'target_flat',
        contractMatched: true,
        qualityGatePassed: true,
        requestedWeight: .05,
        effectiveWeight: .05,
        maximumWeight: .15,
        probabilities: { hold: .1, target_long: .2, target_short: .1, target_flat: .6, reduce_half: 0 },
        shadowFeedback: { samples: 40, meanPolicyReward: .001, cumulativePolicyReward: .04, meanAdvantage: .0002, positiveAdvantageRate: .55, maxDrawdown: .02 }
      },
      expertBlend: {
        schemaVersion: 'bounded-demo-expert-blend-v1',
        contractVersion: 'bounded-demo-expert-blend-v1',
        timestamp: '2026-08-03T12:02:00.000Z',
        demoOnly: true,
        singleCoordinator: true,
        executionAuthority: false,
        applied: true,
        baseline: { probabilities: { buy: .2, flat: .7, sell: .1 }, action: 'no_trade', edgeR: .04 },
        final: { probabilities: { buy: .24, flat: .66, sell: .1 }, action: 'no_trade', edgeR: .06 },
        totalWeight: .05,
        effectiveExternalWeight: .05,
        disagreement: .08,
        changedAction: false,
        abstain: false,
        perHorizon: [{
          horizon: '5m',
          totalWeight: .05,
          experts: [{
            expertId: 'causal_tcn',
            modelVersion: 'tcn-v1',
            algorithm: 'temporal_cnn',
            horizon: '5m',
            rawProbabilities: { buy: .8, flat: .1, sell: .1 },
            routerWeight: .1,
            effectiveWeight: .05,
            evidence: { status: 'bounded_demo_cold_start', maturePredictions: 18 },
            reasons: []
          }]
        }],
        sourceModelVersions: ['tcn-v1'],
        reasons: [],
        privatePath: 'must-not-leak'
      }
    },
    {
      timestamp: new Date('2026-08-03T12:01:00.000Z'),
      symbol: 'EURUSD',
      action: 'buy',
      confidence: .62,
      edgeR: .3,
      reasons: ['EDGE_LOW'],
      riskDecision: { executionEligible: true },
      heads: [{ horizonMinutes: 15, pUp: .6, pFlat: .3, pDown: .1, confidence: .6, prediction: 1 }]
    }
  ] as any[]);

  const view = result as Record<string, any>;
  assert.equal(view.sampleCount, 2);
  assert.equal(view.executableDecisions, 1);
  assert.equal(view.tradeActions, 1);
  assert.equal(view.decisions[0].symbol, 'EURUSD');
  assert.equal(view.decisions[1].rl.effectiveWeight, .05);
  assert.equal(view.decisions[1].rl.shadowFeedback.samples, 40);
  assert.equal(view.decisions[1].directionalMass, .25);
  assert.equal(view.decisions[1].conditionalConfidence, .7);
  assert.equal(view.decisions[1].executionCostR, .12);
  assert.equal(view.decisions[1].expertBlend.applied, true);
  assert.equal(view.decisions[1].expertBlend.baseline.probabilities.buy, .2);
  assert.equal(view.decisions[1].expertBlend.final.probabilities.buy, .24);
  assert.equal(view.decisions[1].expertBlend.perHorizon[0].experts[0].effectiveWeight, .05);
  assert.equal('privatePath' in view.decisions[1].expertBlend, false);
  assert.deepEqual(view.blockerCounts, [
    { reason: 'EDGE_LOW', count: 2 },
    { reason: 'MASS_LOW', count: 1 }
  ]);
  assert.equal('features' in view.decisions[1], false);
  assert.equal('artifactPath' in view.decisions[1], false);
});

test('Unified analytics excludes invalid clocks and keeps missing evidence explicitly null', () => {
  const result = buildUnifiedMarketAnalytics([
    { timestamp: 'invalid', symbol: 'BAD' },
    { timestamp: '2026-08-03T12:00:00.000Z', symbol: 'GBPUSD', heads: [], reasons: [] }
  ] as any[]) as Record<string, any>;
  assert.equal(result.sampleCount, 1);
  assert.equal(result.decisions[0].confidence, null);
  assert.equal(result.decisions[0].edgeR, null);
  assert.equal(result.decisions[0].rl, null);
  assert.equal(result.decisions[0].expertBlend, null);
});

test('Demo expert PnL association uses only applied bounded audits and never claims causality', () => {
  const audit = {
    contractVersion: 'bounded-demo-expert-blend-v1',
    demoOnly: true,
    singleCoordinator: true,
    executionAuthority: false,
    applied: true,
    perHorizon: [
      { horizon: '5m', experts: [{ expertId: 'causal_tcn', effectiveWeight: .03 }] },
      { horizon: '15m', experts: [{ expertId: 'causal_tcn', effectiveWeight: .02 }, { expertId: 'patchtst', effectiveWeight: .01 }] }
    ]
  };
  const result = buildDemoExpertPnlAssociation([
    { expertBlend: audit, realizedPnl: 10, rewardReturn: .02, closedAt: '2026-08-08T10:00:00.000Z' },
    { expertBlend: audit, realizedPnl: -4, rewardReturn: -.01, closedAt: '2026-08-08T11:00:00.000Z' },
    { expertBlend: { ...audit, applied: false }, realizedPnl: 100, closedAt: '2026-08-08T12:00:00.000Z' },
    { expertBlend: { contractVersion: 'legacy' }, realizedPnl: 100 }
  ] as any[]) as Record<string, any>;

  assert.equal(result.availability, 'available');
  assert.equal(result.causalAttribution, false);
  assert.equal(result.closedExperiencesWithContract, 3);
  assert.equal(result.influencedClosedExperiences, 2);
  const tcn = result.experts.find((item: Record<string, unknown>) => item.expertId === 'causal_tcn');
  assert.equal(tcn.influencedTrades, 2);
  assert.equal(tcn.wins, 1);
  assert.equal(tcn.losses, 1);
  assert.ok(Math.abs(tcn.averageEffectiveWeight - .05) < 1e-12);
  assert.ok(Math.abs(tcn.weightedRealizedPnl - .3) < 1e-12);
  assert.equal(tcn.lastClosedAt, '2026-08-08T11:00:00.000Z');
});

test('Demo expert PnL association reports unavailable evidence without synthetic zero PnL', () => {
  const result = buildDemoExpertPnlAssociation([], false) as Record<string, any>;
  assert.equal(result.availability, 'unavailable');
  assert.equal(result.statusReason, 'DEMO_EXPERIENCE_MODEL_UNAVAILABLE');
  assert.deepEqual(result.experts, []);
});

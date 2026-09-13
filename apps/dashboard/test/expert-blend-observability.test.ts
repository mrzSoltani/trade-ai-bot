import assert from 'node:assert/strict';
import test from 'node:test';
import {
  expertBlendDecisionPoints,
  expertBlendZeroWeightReasons,
  parseExpertBlendAudit,
  parseExpertPnlAssociation
} from '../lib/expert-blend-observability';
import type { UnifiedMarketAnalytics } from '../lib/api';

const audit = (overrides: Record<string, unknown> = {}) => ({
  contractVersion: 'bounded-demo-expert-blend-v1',
  timestamp: '2026-08-09T10:00:00.000Z',
  demoOnly: true,
  singleCoordinator: true,
  executionAuthority: false,
  applied: true,
  baseline: { probabilities: { buy: .2, flat: .7, sell: .1 }, action: 'no_trade', edgeR: .01 },
  final: { probabilities: { buy: .24, flat: .66, sell: .1 }, action: 'no_trade', edgeR: .03 },
  totalWeight: .03,
  effectiveExternalWeight: .03,
  disagreement: .08,
  changedAction: false,
  abstain: false,
  perHorizon: [{
    horizon: '5m', totalWeight: .03, experts: [{
      expertId: 'causal_tcn', modelVersion: 'tcn-v1', algorithm: 'temporal_cnn',
      horizon: '5m', rawProbabilities: { buy: .8, flat: .1, sell: .1 },
      routerWeight: .1, effectiveWeight: .03,
      evidence: { status: 'bounded_demo_cold_start', maturePredictions: 18, activePredictions: 8, independentDays: 2, activeHitRate: .6, netDirectionalReturn: .01, lastEvidenceAt: '2026-08-09T09:55:00.000Z', reasons: [] },
      reasons: []
    }]
  }],
  sourceModelVersions: ['tcn-v1'],
  reasons: [],
  ...overrides
});

test('expert blend parser accepts only bounded Demo single-coordinator audits', () => {
  const parsed = parseExpertBlendAudit(audit());
  assert.equal(parsed?.applied, true);
  assert.equal(parsed?.baseline?.probabilities?.flat, .7);
  assert.equal(parsed?.perHorizon?.[0]?.experts?.[0]?.effectiveWeight, .03);
  assert.equal(parseExpertBlendAudit(audit({ executionAuthority: true })), null);
  assert.equal(parseExpertBlendAudit(audit({ final: { probabilities: { buy: .9, flat: .9, sell: .9 } } })), null);
  assert.equal(parseExpertBlendAudit(audit({ effectiveExternalWeight: .9 })), null);
});

test('expert decision points require exact decision/audit timestamp and expose zero-weight reasons', () => {
  const analytics: UnifiedMarketAnalytics = {
    decisions: [
      { symbol: 'XAUUSD', timestamp: '2026-08-09T10:00:00.000Z', expertBlend: audit() },
      { symbol: 'XAUUSD', timestamp: '2026-08-09T10:01:00.000Z', expertBlend: audit({ timestamp: '2026-08-09T10:01:00.000Z', applied: false, totalWeight: 0, effectiveExternalWeight: 0, reasons: ['EXPERT_EVIDENCE_INSUFFICIENT'] }) },
      { symbol: 'EURUSD', timestamp: '2026-08-09T10:02:00.000Z', expertBlend: audit({ timestamp: '2026-08-09T10:03:00.000Z' }) }
    ]
  };
  const points = expertBlendDecisionPoints(analytics);
  assert.equal(points.length, 2);
  assert.deepEqual(expertBlendZeroWeightReasons(points), [
    { reason: 'EXPERT_EVIDENCE_INSUFFICIENT', count: 1 }
  ]);
});

test('PnL association parser preserves missing values as N/A-compatible null', () => {
  const parsed = parseExpertPnlAssociation({
    contractVersion: 'demo-expert-blend-pnl-association-v1',
    availability: 'available',
    statusReason: 'AVAILABLE',
    causalAttribution: false,
    interpretation: 'weight_scaled_association_not_incremental_causal_pnl',
    source: 'demo_experience_closed_unified_candidate',
    window: 'most_recent_5000_contract_rows',
    closedExperiencesWithContract: 4,
    influencedClosedExperiences: 2,
    experts: [{ expertId: 'causal_tcn', influencedTrades: 2, averageEffectiveWeight: .03, weightedRealizedPnl: null }]
  });
  assert.equal(parsed?.experts[0]?.weightedRealizedPnl, null);
  assert.equal(parsed?.causalAttribution, false);
  assert.equal(parseExpertPnlAssociation({ contractVersion: 'wrong' }), null);
});

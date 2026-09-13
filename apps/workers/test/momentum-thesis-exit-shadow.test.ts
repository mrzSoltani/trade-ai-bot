import assert from 'node:assert/strict';
import test from 'node:test';
import {
  parseMomentumThesisExitShadowReport
} from '../src/momentum-thesis-exit-shadow';

const summary = (overrides: Record<string, unknown> = {}) => ({
  rowsEvaluated: 10,
  distinctPositions: 5,
  independentDays: 3,
  evidenceAvailableRows: 8,
  actionCounts: { hold: 6, tighten: 2, close: 2 },
  firstCloseRecommendations: 2,
  firstCloseIndependentDays: 2,
  beneficialCloseRecommendations: 1,
  harmfulCloseRecommendations: 1,
  neutralCloseRecommendations: 0,
  recommendationPrecision: .5,
  harmfulRecommendationRate: .5,
  meanExitAdvantageR: .04,
  meanExitAdvantageRLower95: null,
  researchGatePassed: false,
  researchGateReasons: ['MINIMUM_1000_OBSERVATIONS_NOT_MET'],
  researchOnly: true,
  executionAllowed: false,
  automaticActivationAllowed: false,
  ...overrides
});

const report = (overrides: Record<string, unknown> = {}) => ({
  ready: true,
  contractVersion: 'momentum-thesis-exit-shadow-v2',
  generatedAt: '2026-08-21T00:00:00.000Z',
  overall: summary(),
  bySymbol: { XAUUSD: summary() },
  live: [],
  researchOnly: true,
  executionAllowed: false,
  automaticActivationAllowed: false,
  reasons: [],
  ...overrides
});

test('strict parser accepts internally consistent research-only report', () => {
  const parsed = parseMomentumThesisExitShadowReport(report());
  assert.equal(parsed.overall.actionCounts.close, 2);
  assert.equal(parsed.executionAllowed, false);
  assert.equal(parsed.bySymbol.XAUUSD?.researchGatePassed, false);
});

test('strict parser rejects any execution or automatic activation authority', () => {
  for (const invalid of [
    report({ executionAllowed: true }),
    report({ automaticActivationAllowed: true }),
    report({ overall: summary({ executionAllowed: true }) })
  ]) {
    assert.throws(
      () => parseMomentumThesisExitShadowReport(invalid),
      /MOMENTUM_THESIS_EXIT_SHADOW/
    );
  }
});

test('strict parser rejects count drift and impossible evaluation totals', () => {
  for (const invalidSummary of [
    summary({ actionCounts: { hold: 6, tighten: 2, close: 3 } }),
    summary({ firstCloseRecommendations: 1 }),
    summary({ firstCloseIndependentDays: 4 }),
    summary({ evidenceAvailableRows: 11 })
  ]) {
    assert.throws(
      () => parseMomentumThesisExitShadowReport(report({ overall: invalidSummary })),
      /MOMENTUM_THESIS_EXIT_SHADOW/
    );
  }
});

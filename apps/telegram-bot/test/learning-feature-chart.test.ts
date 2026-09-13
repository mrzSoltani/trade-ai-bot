import assert from 'node:assert/strict';
import test from 'node:test';
import { buildLearningFeatureChart } from '../src/learning-feature-chart';

const fixture = {
  rawFeatureLearning: {
    schemaVersion: 'raw-feature-learning-report-v1',
    evidenceScope: 'persisted_fixture_vectors_and_closed_demo_trades',
    expectedFeatureCount: 232,
    status: 'evaluated',
    selectedContract: { stateVersion: 'unified-state-v4', featureCount: 232 },
    coverage: {
      inputRecords: 50,
      validExpectedContractRecords: 40,
      contractCohortCount: 2,
      excludedRecords: { feature_count_not_expected: 10 }
    },
    timeSplit: {
      discoverySamples: 20,
      embargoedOverlappingTrades: 5,
      laterEvaluationSamples: 15,
      cutoffAt: '2026-08-01T12:00:00.000Z'
    },
    individualFeatures: {
      topFeatures: [{
        feature: 'momentum<&',
        discoveryAssociation: .42,
        laterAssociation: .31,
        signStable: true,
        reliability: .76,
        shrunkenStableAssociation: .23,
        status: 'reviewable'
      }, {
        feature: 'liquidity_sweep_risk',
        discoveryAssociation: -.18,
        laterAssociation: null,
        signStable: false,
        reliability: null,
        shrunkenStableAssociation: null,
        status: 'undefined_association'
      }]
    },
    pairInteractions: {
      topInteractions: [{
        featureA: 'momentum',
        featureB: 'volume_intensity',
        laterResidualAssociation: 0,
        laterRelativeMseImprovement: null,
        shrunkenInteractionScore: .11,
        reliability: .6
      }]
    },
    prequentialFeatureBasket: {
      status: 'associated_with_better_later_outcomes',
      laterSamples: 15,
      scoreOutcomeAssociation: .28,
      highMinusLowMeanRobustR: .34,
      executionAuthority: false,
      wasAppliedToTheseTrades: false
    },
    priorCalibrationEvaluation: {
      status: 'associated_with_improvement',
      laterAppliedSamples: 11,
      laterIndependentDays: 6,
      brierImprovement: .0123
    },
    safeguards: {
      associationIsNotCausation: true,
      shapValuesComputed: false,
      automaticWeightOrExecutionMutation: false,
      missingValuesReplacedWithZero: false
    }
  }
};

test('raw-feature chart renders persisted earlier/later evidence and explicit research limits', () => {
  const result = buildLearningFeatureChart(fixture);
  assert.equal(result.ok, true);
  if (!result.ok) return;

  assert.equal(result.chart.filename, 'raw-feature-learning.svg');
  assert.match(result.chart.caption, /فقط association/);
  assert.match(result.chart.caption, /نه SHAP/);
  assert.match(result.chart.svg, /momentum&lt;&amp;/);
  assert.match(result.chart.svg, /E \+0\.42 · L \+0\.31/);
  assert.match(result.chart.svg, /E -0\.18 · L N\/A/);
  assert.match(result.chart.svg, /momentum × volume_intensity/);
  assert.match(result.chart.svg, /Later 0\.00 · ΔMSE N\/A/);
  assert.match(result.chart.svg, /Earlier 20/);
  assert.match(result.chart.svg, /Later 15/);
  assert.match(result.chart.svg, /NOT causality · NOT SHAP · NO execution authority/);
  assert.doesNotMatch(result.chart.svg, /<script|<image/i);
});

test('raw-feature chart fails closed when the API report is missing', () => {
  const result = buildLearningFeatureChart({ learningScorecards: {} });
  assert.equal(result.ok, false);
  if (result.ok) return;

  assert.match(result.message, /rawFeatureLearning/);
  assert.match(result.message, /هیچ صفر یا سری ساختگی رسم نشد/);
});

test('raw-feature chart keeps absent evidence as N/A while preserving an actual zero', () => {
  const result = buildLearningFeatureChart(fixture);
  assert.equal(result.ok, true);
  if (!result.ok) return;

  assert.match(result.chart.svg, /Later 0\.00 · ΔMSE N\/A/);
  assert.match(result.chart.svg, /rel N\/A/);
});

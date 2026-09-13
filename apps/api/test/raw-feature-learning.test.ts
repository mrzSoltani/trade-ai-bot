import assert from 'node:assert/strict';
import test from 'node:test';
import { buildRawFeatureLearningReport } from '../src/reports/raw-feature-learning';

function syntheticTrade(index: number): Record<string, unknown> {
  const decisionTimestamp = new Date(Date.UTC(2026, 0, index + 1, 0, 0, 0));
  const closedAt = new Date(Date.UTC(2026, 0, index + 1, 1, 0, 0));
  const signal = ((index % 9) - 4) / 4;
  const left = index % 2 ? 1 : -1;
  const right = Math.floor(index / 2) % 2 ? 1 : -1;
  const noise = ((index % 5) - 2) * .01;
  const rMultiple = (.7 * signal) + (.8 * left * right) + noise;
  return {
    tradeId: `trade-${index}`,
    symbol: 'XAUUSD',
    source: 'demo',
    direction: 'buy',
    result: rMultiple > 0 ? 'win' : 'loss',
    rMultiple,
    decisionTimestamp,
    openedAt: decisionTimestamp,
    closedAt,
    stateVersion: 'unified-market-v6',
    featureSetVersion: 'unified-market-v6',
    featureNames: ['trend_signal', 'interaction_left', 'interaction_right', 'constant'],
    features: [signal, left, right, 1],
    factorCalibration: {
      schemaVersion: 'adaptive-factor-calibrator-v1',
      applied: true,
      rawConditionalBuy: .5,
      calibratedConditionalBuy: rMultiple > 0 ? .62 : .38,
      evidenceSamples: 120 + index,
      independentDays: 8
    }
  };
}

test('raw feature report discovers earlier signals and evaluates them only on later trades', () => {
  const report = buildRawFeatureLearningReport(
    Array.from({ length: 90 }, (_, index) => syntheticTrade(index)),
    {
      expectedFeatureCount: 4,
      minimumSamplesPerWindow: 10,
      minimumIndependentDays: 2,
      screenedFeatureLimit: 4,
      topFeatureLimit: 4,
      topInteractionLimit: 6
    }
  ) as any;

  assert.equal(report.status, 'evaluated');
  assert.equal(report.selectedContract.featureCount, 4);
  assert.ok(report.timeSplit.discoverySamples >= 10);
  assert.ok(report.timeSplit.laterEvaluationSamples >= 10);
  assert.equal(report.timeSplit.laterDecisionsOccurAfterDiscoveryOutcomes, true);
  assert.ok(report.individualFeatures.topFeatures.some(
    (item: any) => item.feature === 'trend_signal'
      && item.discoveryAssociation > 0
      && item.laterAssociation > 0
  ));
  assert.ok(report.pairInteractions.topInteractions.some(
    (item: any) => new Set([item.featureA, item.featureB]).has('interaction_left')
      && new Set([item.featureA, item.featureB]).has('interaction_right')
      && item.laterRelativeMseImprovement > 0
  ));
  assert.equal(
    report.prequentialFeatureBasket.warning,
    'research_counterfactual_only_not_an_executed_policy'
  );
  assert.equal(report.priorCalibrationEvaluation.status, 'associated_with_improvement');
  assert.ok(report.priorCalibrationEvaluation.brierImprovement > 0);
  assert.equal(report.safeguards.shapValuesComputed, false);
  assert.equal(report.safeguards.missingValuesReplacedWithZero, false);
});

test('raw feature report excludes absent outcomes and vectors instead of manufacturing zeros', () => {
  const valid = Array.from({ length: 15 }, (_, index) => syntheticTrade(index));
  const report = buildRawFeatureLearningReport([
    ...valid,
    { ...syntheticTrade(30), tradeId: 'missing-r', rMultiple: null },
    { ...syntheticTrade(31), tradeId: 'missing-feature', features: [0, null, 1, 1] },
    { ...syntheticTrade(32), tradeId: 'wrong-count', features: [0, 1], featureNames: ['a', 'b'] }
  ], {
    expectedFeatureCount: 4,
    minimumSamplesPerWindow: 10,
    minimumIndependentDays: 2
  }) as any;

  assert.equal(report.status, 'insufficient_prequential_evidence');
  assert.equal(report.coverage.excludedRecords.realized_r_missing, 1);
  assert.equal(report.coverage.excludedRecords.feature_value_missing_or_invalid, 1);
  assert.equal(report.coverage.excludedRecords.feature_count_not_expected, 1);
  assert.deepEqual(report.individualFeatures.topFeatures, []);
  assert.equal(report.safeguards.missingValuesReplacedWithZero, false);
});

test('raw feature report never merges feature vectors with different name contracts', () => {
  const primary = Array.from({ length: 50 }, (_, index) => syntheticTrade(index));
  const incompatible = Array.from({ length: 12 }, (_, index) => ({
    ...syntheticTrade(index + 60),
    featureNames: ['different_signal', 'interaction_left', 'interaction_right', 'constant']
  }));
  const report = buildRawFeatureLearningReport([...primary, ...incompatible], {
    expectedFeatureCount: 4,
    minimumSamplesPerWindow: 10,
    minimumIndependentDays: 2
  }) as any;

  assert.equal(report.coverage.validExpectedContractRecords, 50);
  assert.equal(report.coverage.contractCohortCount, 2);
  assert.equal(report.coverage.excludedRecords.feature_contract_mismatch, 12);
});

test('undefined outcome correlations remain null and never enter rankings as zero', () => {
  const constantOutcomes = Array.from({ length: 60 }, (_, index) => ({
    ...syntheticTrade(index),
    result: 'win',
    rMultiple: 1,
    factorCalibration: {
      schemaVersion: 'adaptive-factor-calibrator-v1',
      applied: false
    }
  }));
  const report = buildRawFeatureLearningReport(constantOutcomes, {
    expectedFeatureCount: 4,
    minimumSamplesPerWindow: 10,
    minimumIndependentDays: 2,
    screenedFeatureLimit: 4
  }) as any;

  assert.equal(report.status, 'evaluated');
  assert.equal(report.individualFeatures.undefinedAssociationCount, 3);
  assert.equal(report.individualFeatures.constantCount, 1);
  assert.deepEqual(report.individualFeatures.topFeatures, []);
  assert.equal(report.pairInteractions.testedPairCount, 0);
  assert.deepEqual(report.pairInteractions.topInteractions, []);
  assert.equal(report.prequentialFeatureBasket.status, 'insufficient_evidence');
  assert.equal(report.prequentialFeatureBasket.scoreOutcomeAssociation, null);
  assert.equal(report.safeguards.missingValuesReplacedWithZero, false);
});

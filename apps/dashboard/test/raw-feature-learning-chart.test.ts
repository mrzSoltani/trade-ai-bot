import assert from 'node:assert/strict';
import test from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { RawFeatureLearningCharts } from '../components/raw-feature-learning-charts';

const render = (learning: unknown): string => renderToStaticMarkup(
  createElement(RawFeatureLearningCharts, { learning })
);

test('raw feature dashboard compares discovery evidence with genuinely later trades', () => {
  const markup = render({
    status: 'evaluated',
    coverage: {
      inputRecords: 180,
      validExpectedContractRecords: 150,
      excludedRecords: { feature_contract_mismatch: 30 }
    },
    expectedFeatureCount: 242,
    selectedContract: { featureCount: 242 },
    timeSplit: {
      discoverySamples: 90,
      laterEvaluationSamples: 55,
      embargoedOverlappingTrades: 5,
      discoveryIndependentDays: 8,
      laterIndependentDays: 6
    },
    individualFeatures: {
      featureCountEvaluated: 242,
      reviewableCount: 2,
      unstableCount: 1,
      topFeatures: [
        {
          feature: 'trend_signal',
          featureIndex: 12,
          discoveryAssociation: .28,
          laterAssociation: .19,
          signStable: true,
          reliability: .72,
          shrunkenStableAssociation: .09,
          status: 'reviewable'
        },
        {
          feature: 'missingLater',
          featureIndex: 13,
          discoveryAssociation: .2,
          laterAssociation: null,
          signStable: null,
          reliability: null,
          shrunkenStableAssociation: null,
          status: 'weak'
        }
      ]
    },
    pairInteractions: {
      testedPairCount: 31,
      reviewablePairCount: 1,
      topInteractions: [{
        featureA: 'trend_signal',
        featureB: 'volume_signal',
        discoveryResidualAssociation: .18,
        laterResidualAssociation: .12,
        laterRelativeMseImprovement: .04,
        reliability: .61,
        shrunkenInteractionScore: .03,
        signStable: true,
        status: 'reviewable'
      }]
    },
    prequentialFeatureBasket: {
      status: 'associated_with_better_later_outcomes',
      selectedFeatures: [{ feature: 'trend_signal', discoveryWeight: .65 }],
      laterSamples: 55,
      laterIndependentDays: 6,
      scoreOutcomeAssociation: .14,
      highMinusLowMeanRobustR: .23,
      scoreBuckets: {
        low: { samples: 18, meanRobustR: -.08, medianRawR: -.05, winRate: .39 },
        middle: { samples: 19, meanRobustR: null, medianRawR: null, winRate: null },
        high: { samples: 18, meanRobustR: .15, medianRawR: .11, winRate: .61 }
      }
    },
    priorCalibrationEvaluation: {
      status: 'associated_with_improvement',
      laterAppliedSamples: 44,
      laterIndependentDays: 6,
      brierImprovement: .008,
      logLossImprovement: .011,
      meanShiftOutcomeAlignment: .003,
      directionChangedCount: 2
    }
  });

  assert.match(markup, /242-FEATURE PREQUENTIAL AUDIT/);
  assert.match(markup, /trend_signal/);
  assert.match(markup, /volume_signal/);
  assert.match(markup, /بازهٔ کشف اولیه/);
  assert.match(markup, /معاملات بعدیِ دست‌نخورده/);
  assert.match(markup, /SHAP/);
  assert.match(markup, /نه رابطهٔ علت‌ومعلولی/);
  assert.match(markup, /missingLater \| earlier .* \| later N\/A/);
  assert.match(markup, /N\/A/);
  assert.equal(markup.includes('NaN'), false);
  assert.equal(markup.includes('Infinity'), false);
});

test('raw feature dashboard refuses to manufacture charts when the API has no evidence', () => {
  const missing = render(null);
  const insufficient = render({
    status: 'insufficient_prequential_evidence',
    coverage: {},
    timeSplit: {},
    individualFeatures: { topFeatures: [] },
    pairInteractions: { topInteractions: [] },
    prequentialFeatureBasket: { status: 'insufficient_evidence', selectedFeatures: [] },
    priorCalibrationEvaluation: { status: 'insufficient_evidence' }
  });

  assert.match(missing, /rawFeatureLearning/);
  assert.match(missing, /هیچ نموداری ساخته نمی‌شود/);
  assert.match(insufficient, /N\/A/);
  assert.match(insufficient, /مقدار گمشده با صفر جایگزین نمی‌شود/);
  for (const markup of [missing, insufficient]) {
    assert.equal(markup.includes('NaN'), false);
    assert.equal(markup.includes('Infinity'), false);
  }
});

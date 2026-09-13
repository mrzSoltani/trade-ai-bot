import assert from 'node:assert/strict';
import test from 'node:test';
import type { UnifiedTrainingProgress } from '../lib/api';
import {
  buildTrainingProgressView,
  trainingHeadHorizons,
  trainingHeadQualitySegments,
  trainingSeriesMaximum,
  trainingSeriesSegments
} from '../lib/training-progress';

const fixture = (): UnifiedTrainingProgress => ({
  generatedAt: '2026-07-25T12:30:00.000Z',
  order: 'ascending',
  policy: {
    overlappingTestWindowsMayRepeatSamples: true,
    cumulativeHeadSamplesAreIndependentEvidence: false,
    distinctDatasetVersionsAreIndependentSamples: false,
    prequentialShadowUsesOnlyMaturedPredictions: true,
    prequentialShadowLabelContract: 'close_to_close_directional_feedback_v1',
    prequentialShadowMatchesTrainingFirstPassageContract: false,
    prequentialShadowCanApprove: false
  },
  summary: {
    totalBundles: 3,
    completeBundles: 2,
    partialBundles: 1,
    returnedBundles: 3,
    cumulative: {
      walkForwardEvaluations: 27,
      validationHeadSamples: 300,
      holdoutHeadSamples: 150,
      stressScenarios: 9,
      distinctDatasetVersions: 5,
      maturedShadowPredictions: 12
    }
  },
  points: [
    {
      bundleId: 'bundle-2',
      status: 'rejected',
      complete: true,
      startedAt: '2026-07-25T11:00:00.000Z',
      finishedAt: '2026-07-25T11:01:00.000Z',
      durationMs: 60_000,
      cumulative: {
        bundleOrdinal: 2,
        walkForwardEvaluations: 18,
        validationHeadSamples: 200,
        holdoutHeadSamples: 100,
        stressScenarios: 6,
        distinctDatasetVersions: 4
      },
      thisRun: {
        walkForwardEvaluations: 9,
        validationHeadSamples: 100,
        holdoutHeadSamples: 50,
        stressScenarios: 3,
        newDatasetVersions: 1
      },
      evidence: {
        latestPeriodEnd: '2026-07-25T10:30:00.000Z',
        comparableHeadCount: 3,
        advancedHeadCount: 0,
        marketWindowAdvanced: false
      },
      quality: {
        gatePassed: false,
        failureCount: 4,
        worstTestNetReturn: -0.01,
        worstTestSharpe: -1.2,
        worstTestHitRate: 0.45,
        worstTestRocAuc: 0.54,
        worstTestMaxDrawdown: -0.03
      }
    },
    {
      bundleId: 'bundle-1',
      status: 'trained',
      complete: true,
      startedAt: '2026-07-25T10:00:00.000Z',
      finishedAt: '2026-07-25T10:01:00.000Z',
      cumulative: {
        bundleOrdinal: 1,
        walkForwardEvaluations: 9,
        validationHeadSamples: 100,
        holdoutHeadSamples: 50,
        stressScenarios: 3,
        distinctDatasetVersions: 3
      },
      thisRun: {
        walkForwardEvaluations: 9,
        validationHeadSamples: 100,
        holdoutHeadSamples: 50,
        stressScenarios: 3,
        newDatasetVersions: 3
      },
      evidence: {
        latestPeriodEnd: '2026-07-25T09:30:00.000Z',
        comparableHeadCount: 0,
        advancedHeadCount: 0,
        marketWindowAdvanced: true
      },
      quality: { gatePassed: true, failureCount: 0 }
    },
    {
      bundleId: 'bundle-3',
      status: 'partial',
      complete: false,
      missingHorizons: [30],
      startedAt: '2026-07-25T12:00:00.000Z',
      finishedAt: '2026-07-25T12:01:00.000Z',
      cumulative: {
        bundleOrdinal: 3,
        walkForwardEvaluations: 27,
        validationHeadSamples: 300,
        holdoutHeadSamples: 150,
        stressScenarios: 9,
        distinctDatasetVersions: 5
      },
      thisRun: {
        walkForwardEvaluations: 9,
        validationHeadSamples: 100,
        holdoutHeadSamples: 50,
        stressScenarios: 3,
        newDatasetVersions: 1
      },
      evidence: {
        latestPeriodEnd: '2026-07-25T11:30:00.000Z',
        comparableHeadCount: 2,
        advancedHeadCount: 1,
        marketWindowAdvanced: null
      },
      quality: { gatePassed: false, failureCount: 1 },
      prequentialShadow: {
        mode: 'prequential_shadow',
        available: true,
        totalPredictions: 20,
        maturedPredictions: 12,
        pendingPredictions: 5,
        excludedPredictions: 3,
        activePredictions: 8,
        coverage: 2 / 3,
        activeHitRate: 0.625,
        netDirectionalReturn: 0.004,
        cumulativeMaturedPredictions: 12,
        lastLabeledAt: '2026-07-25T11:55:00.000Z'
      }
    }
  ]
});

test('progress transformation sorts bundles and keeps pass, reject, and partial distinct', () => {
  const view = buildTrainingProgressView(fixture());

  assert.deepEqual(view.points.map((point) => point.bundleId), ['bundle-1', 'bundle-2', 'bundle-3']);
  assert.deepEqual(view.points.map((point) => point.outcome), ['passed', 'rejected', 'partial']);
  assert.equal(view.summary.passedReturned, 1);
  assert.equal(view.summary.rejectedReturned, 1);
  assert.equal(view.summary.partialReturned, 1);
  assert.equal(view.latest?.missingHorizons[0], 30);
});

test('progress transformation distinguishes market advancement from overlap and unknown evidence', () => {
  const view = buildTrainingProgressView(fixture());

  assert.deepEqual(view.points.map((point) => point.evidence.state), ['advanced', 'overlap', 'unknown']);
  assert.equal(view.points[1]?.thisRun.newDatasetVersions, 1);
  assert.equal(view.latest?.prequential.maturedPredictions, 12);
  assert.equal(view.summary.maturedShadowPredictions, 12);
});

test('summary and policy remain tied to backend evidence rather than inferred independence', () => {
  const view = buildTrainingProgressView(fixture());

  assert.equal(view.summary.cumulativeWalkForwardEvaluations, 27);
  assert.equal(view.summary.cumulativeValidationHeadSamples, 300);
  assert.equal(view.summary.cumulativeHoldoutHeadSamples, 150);
  assert.equal(view.summary.distinctDatasetVersions, 5);
  assert.equal(view.policy.overlappingTestWindowsMayRepeatSamples, true);
  assert.equal(view.policy.cumulativeHeadSamplesAreIndependentEvidence, false);
  assert.equal(view.policy.prequentialShadowLabelContract, 'close_to_close_directional_feedback_v1');
  assert.equal(view.policy.prequentialShadowMatchesTrainingFirstPassageContract, false);
  assert.equal(view.policy.prequentialShadowCanApprove, false);
});

test('series logic preserves gaps instead of drawing invented values', () => {
  const payload = fixture();
  if (payload.points?.[0]?.cumulative) {
    payload.points[0].cumulative.validationHeadSamples = null;
  }
  const view = buildTrainingProgressView(payload);
  const validation = trainingSeriesSegments(view.points, 'validationHeadSamples');
  const holdout = trainingSeriesSegments(view.points, 'holdoutHeadSamples');

  assert.deepEqual(validation.map((segment) => segment.map((node) => node.index)), [[0], [2]]);
  assert.deepEqual(holdout.map((segment) => segment.map((node) => node.index)), [[0, 1, 2]]);
  assert.equal(trainingSeriesMaximum(view.points, ['validationHeadSamples', 'holdoutHeadSamples']), 300);
});

test('a decreasing cumulative counter is surfaced as an integrity warning', () => {
  const payload = fixture();
  if (payload.points?.[2]?.cumulative) {
    payload.points[2].cumulative.holdoutHeadSamples = 90;
  }
  const view = buildTrainingProgressView(payload);

  assert.equal(view.hasCumulativeRegression, true);
});

test('missing and malformed response fields produce nulls and never fabricated chart points', () => {
  const malformed = {
    generatedAt: 42,
    summary: { totalBundles: -4 },
    points: 'not-an-array',
    policy: { overlappingTestWindowsMayRepeatSamples: 'yes' }
  } as unknown as UnifiedTrainingProgress;
  const view = buildTrainingProgressView(malformed);

  assert.equal(view.generatedAt, null);
  assert.equal(view.points.length, 0);
  assert.equal(view.latest, null);
  assert.equal(view.summary.totalBundles, null);
  assert.equal(view.summary.returnedBundles, 0);
  assert.equal(view.policy.overlappingTestWindowsMayRepeatSamples, null);
  assert.equal(trainingSeriesMaximum(view.points, ['walkForwardEvaluations']), null);
});

test('earlier contract aliases remain readable during a rolling backend deployment', () => {
  const payload = {
    points: [{
      bundleId: 'compat',
      status: 'rejected',
      complete: true,
      cumulative: {
        globalBundleOrdinal: 7,
        walkForwardEvaluations: 63
      },
      thisRun: {},
      evidence: {
        marketWindowAdvanced: true,
        newDatasetVersionCount: 2
      },
      quality: {
        bundleGatePassed: false,
        failureCount: 2,
        worstHead: {
          testReturn: -0.02,
          testSharpe: -0.5,
          hitRate: 0.4,
          auc: 0.51,
          maxDrawdown: -0.04
        }
      }
    }]
  } satisfies UnifiedTrainingProgress;
  const point = buildTrainingProgressView(payload).latest;

  assert.equal(point?.ordinal, 7);
  assert.equal(point?.thisRun.newDatasetVersions, 2);
  assert.equal(point?.quality.gatePassed, false);
  assert.equal(point?.quality.worstTestNetReturn, -0.02);
  assert.equal(point?.quality.worstTestRocAuc, 0.51);
});

test('per-head quality metrics remain separate by horizon and preserve missing-series gaps', () => {
  const payload = {
    points: [
      {
        bundleId: 'quality-1',
        status: 'rejected',
        complete: true,
        cumulative: { bundleOrdinal: 1 },
        thisRun: {},
        evidence: {},
        quality: { gatePassed: false },
        heads: [
          {
            horizonMinutes: 5,
            modelType: 'unified_market_5m',
            status: 'rejected',
            samples: { validation: 100, holdout: 50 },
            tests: { walkForwardEvaluations: 9 },
            quality: {
              gatePassed: false,
              failureCount: 2,
              testNetReturn: -0.01,
              testSharpe: -0.4,
              testHitRate: 0.48,
              testBalancedAccuracy: 0.51,
              testRocAuc: 0.55,
              testMaxDrawdown: -0.03,
              stressNetReturn: -0.02
            }
          },
          {
            horizonMinutes: 15,
            modelType: 'unified_market_15m',
            status: 'trained',
            samples: {},
            tests: {},
            quality: { gatePassed: true, testNetReturn: 0.02, testSharpe: 0.8 }
          }
        ]
      },
      {
        bundleId: 'quality-2',
        status: 'partial',
        complete: false,
        cumulative: { bundleOrdinal: 2 },
        thisRun: {},
        evidence: {},
        quality: { gatePassed: false },
        heads: [{
          horizonMinutes: 15,
          modelType: 'unified_market_15m',
          status: 'trained',
          samples: {},
          tests: {},
          quality: { gatePassed: true, testNetReturn: 0.03, testSharpe: 0.9 }
        }]
      },
      {
        bundleId: 'quality-3',
        status: 'trained',
        complete: true,
        cumulative: { bundleOrdinal: 3 },
        thisRun: {},
        evidence: {},
        quality: { gatePassed: true },
        heads: [{
          horizonMinutes: 5,
          modelType: 'unified_market_5m',
          status: 'trained',
          samples: {},
          tests: {},
          quality: { gatePassed: true, testNetReturn: 0.01, testSharpe: 0.5 }
        }]
      }
    ]
  } satisfies UnifiedTrainingProgress;
  const view = buildTrainingProgressView(payload);
  const fiveMinuteReturns = trainingHeadQualitySegments(view.points, 5, 'testNetReturn');

  assert.deepEqual(trainingHeadHorizons(view.points), [5, 15]);
  assert.deepEqual(fiveMinuteReturns.map((segment) => segment.map((node) => node.index)), [[0], [2]]);
  assert.deepEqual(fiveMinuteReturns.map((segment) => segment[0]?.gatePassed), [false, true]);
  assert.equal(view.points[0]?.heads[0]?.quality.testRocAuc, 0.55);
  assert.equal(view.points[0]?.heads[0]?.samples.holdout, 50);
  assert.equal(view.points[0]?.heads[0]?.tests.walkForwardEvaluations, 9);
});

test('head quality never joins different model families into one line segment', () => {
  const view = buildTrainingProgressView({
    points: [
      { bundleId: 'lgbm-1', algorithm: 'lightgbm_hurdle', status: 'rejected', complete: true, heads: [{ horizonMinutes: 5, algorithm: 'lightgbm_hurdle', quality: { testNetReturn: .01 } }] },
      { bundleId: 'tabm-1', algorithm: 'tabm', status: 'rejected', complete: true, heads: [{ horizonMinutes: 5, algorithm: 'tabm', quality: { testNetReturn: .02 } }] },
      { bundleId: 'lgbm-2', algorithm: 'lightgbm_hurdle', status: 'rejected', complete: true, heads: [{ horizonMinutes: 5, algorithm: 'lightgbm_hurdle', quality: { testNetReturn: .03 } }] }
    ]
  } as never);
  const segments = trainingHeadQualitySegments(view.points, 5, 'testNetReturn');
  assert.deepEqual(segments.map((segment) => segment[0]?.family).sort(), ['lightgbm', 'tabm']);
  assert.deepEqual(segments.find((segment) => segment[0]?.family === 'lightgbm')?.map((node) => node.index), [0, 2]);
  assert.deepEqual(segments.find((segment) => segment[0]?.family === 'tabm')?.map((node) => node.index), [1]);
});

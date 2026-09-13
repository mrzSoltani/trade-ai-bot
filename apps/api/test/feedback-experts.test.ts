import assert from 'node:assert/strict';
import test from 'node:test';
import {
  aggregateStableFeedbackExperts,
  stableFeedbackExpertKey
} from '../src/models/feedback-experts';

const row = (
  modelVersion: string,
  algorithm: string,
  activePredictions: number,
  activeHitRate: number,
  netDirectionalReturn: number
) => ({
  modelVersion,
  modelType: 'unified_market_15m',
  algorithm,
  trainingSymbol: 'EURUSD',
  stateVersion: 'unified-market-v6',
  labelContractVersion:
    'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
  labeledPredictions: 20,
  activePredictions,
  activeHitRate,
  averageConfidence: .7,
  netDirectionalReturn,
  lastLabeledAt: '2026-07-28T12:00:00.000Z',
  lastForecastAt: '2026-07-27T12:00:00.000Z',
  lastOutcomeAt: '2026-07-27T12:15:00.000Z',
  lastEvidenceAt: '2026-07-27T12:15:00.000Z',
  windows: {
    day: {
      labeledPredictions: 10,
      activePredictions,
      activeHitRate,
      netDirectionalReturn,
      independentDecisions: 2,
      independentDays: 1,
      independentDecisionKeys: ['shared-cohort', `${modelVersion}-cohort`],
      independentDayKeys: ['2026-07-27']
    },
    week: {
      labeledPredictions: 20,
      activePredictions,
      activeHitRate,
      netDirectionalReturn,
      independentDecisions: 2,
      independentDays: 1,
      independentDecisionKeys: ['shared-cohort', `${modelVersion}-cohort`],
      independentDayKeys: ['2026-07-27']
    },
    month: {
      labeledPredictions: 20,
      activePredictions,
      activeHitRate,
      netDirectionalReturn,
      independentDecisions: 2,
      independentDays: 1,
      independentDecisionKeys: ['shared-cohort', `${modelVersion}-cohort`],
      independentDayKeys: ['2026-07-27']
    }
  }
});

test('stable expert identity excludes incompatible algorithms and contracts', () => {
  assert.equal(
    stableFeedbackExpertKey(row('a', 'lightgbm', 1, 1, .01)),
    'lightgbm:eurusd:unified-market-v6:cost_adjusted_first_passage_next_open_min_2r_net_1r_net_v3:unified_market_15m'
  );
  assert.equal(
    stableFeedbackExpertKey({
      ...row('a', 'lightgbm', 1, 1, .01),
      labelContractVersion: ''
    }),
    null
  );
});

test('stable expert evidence never mixes two training symbols', () => {
  const experts = aggregateStableFeedbackExperts([
    row('eur-v1', 'lightgbm', 4, .5, .004),
    {
      ...row('xau-v1', 'lightgbm', 6, 2 / 3, .006),
      trainingSymbol: 'XAUUSD'
    }
  ]);

  assert.equal(experts.length, 2);
  assert.deepEqual(
    experts.map((expert) => expert.trainingSymbol).sort(),
    ['EURUSD', 'XAUUSD']
  );
});

test('stable expert feedback survives artifact retraining without mixing TCN', () => {
  const experts = aggregateStableFeedbackExperts([
    row('lightgbm-v1', 'lightgbm', 4, .5, .004),
    row('lightgbm-v2', 'lightgbm', 6, 2 / 3, .006),
    row('tcn-v1', 'temporal_cnn', 10, 1, .10)
  ]);

  assert.equal(experts.length, 2);
  const lightgbm = experts.find(
    (expert) => expert.algorithm === 'lightgbm'
  );
  assert.ok(lightgbm);
  assert.equal(lightgbm.sourceVersionCount, 2);
  assert.equal(lightgbm.labeledPredictions, 40);
  assert.equal(lightgbm.activePredictions, 10);
  assert.ok(
    Math.abs(Number(lightgbm.activeHitRate) - .6) < 1e-12
  );
  assert.ok(
    Math.abs(Number(lightgbm.netDirectionalReturn) - .01) < 1e-12
  );
  const day = (lightgbm.windows as Record<string, Record<string, number>>).day;
  assert.equal(day.labeledPredictions, 20);
  assert.equal(day.activePredictions, 10);
  assert.equal(day.independentDecisions, 3);
  assert.equal(day.independentDays, 1);
  assert.ok(Math.abs(day.activeHitRate - .6) < 1e-12);
  assert.equal(lightgbm.lastEvidenceAt, '2026-07-27T12:15:00.000Z');
});

test('stable expert keeps causal freshness separate from label processing time', () => {
  const expert = aggregateStableFeedbackExperts([{
    ...row('lightgbm-old', 'lightgbm', 20, .8, .01),
    lastLabeledAt: '2026-07-28T12:00:00.000Z',
    lastEvidenceAt: '2026-06-01T12:15:00.000Z'
  }])[0];

  assert.equal(expert.lastLabeledAt, '2026-07-28T12:00:00.000Z');
  assert.equal(expert.lastEvidenceAt, '2026-06-01T12:15:00.000Z');
});

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildAdaptiveHorizonRouter,
  detectRoutingRegime
} from '../src/adaptive-horizon-router';

test('router detects regime only from supplied causal feature values', () => {
  assert.equal(
    detectRoutingRegime(
      ['m15_trend_direction', 'h1_ema_spread_atr', 'm1_range_acceleration_1_5'],
      [0.8, 0.7, 0.4]
    ),
    'trend'
  );
  assert.equal(
    detectRoutingRegime(
      ['m15_trend_direction', 'm1_range_acceleration_1_5'],
      [0.1, 1.8]
    ),
    'high_volatility'
  );
  assert.equal(detectRoutingRegime([], []), 'unknown');
});

test('insufficient feedback keeps bounded regime priors', () => {
  const result = buildAdaptiveHorizonRouter({
    featureNames: ['m15_trend_direction'],
    features: [0.8],
    feedback: {
      5: {
        activePredictions: 2,
        activeHitRate: 1,
        averageDirectionalReturn: 0.01,
        lastEvidenceAt: '2026-07-28T10:00:00.000Z'
      }
    },
    nowMs: Date.parse('2026-07-28T10:05:00.000Z'),
    minimumActiveSamples: 15
  });
  assert.equal(result.adaptive, false);
  assert.deepEqual(result.weights, result.baseWeights);
});

test('mature net feedback shifts weights but fixed-share and floor preserve every expert', () => {
  const now = Date.parse('2026-07-28T10:05:00.000Z');
  const result = buildAdaptiveHorizonRouter({
    featureNames: ['m15_trend_direction'],
    features: [0.8],
    feedback: {
      5: {
        activePredictions: 100,
        activeHitRate: .35,
        averageDirectionalReturn: -.001,
        lastEvidenceAt: '2026-07-28T10:00:00.000Z',
        windows: {
          week: {
            activePredictions: 100,
            activeHitRate: .35,
            averageDirectionalReturn: -.001,
            independentDecisions: 100,
            independentDays: 5
          }
        }
      },
      15: {
        activePredictions: 100,
        activeHitRate: .62,
        averageDirectionalReturn: .0008,
        lastEvidenceAt: '2026-07-28T10:00:00.000Z',
        windows: {
          week: {
            activePredictions: 100,
            activeHitRate: .62,
            averageDirectionalReturn: .0008,
            independentDecisions: 100,
            independentDays: 5
          }
        }
      },
      30: {
        activePredictions: 100,
        activeHitRate: .58,
        averageDirectionalReturn: .0005,
        lastEvidenceAt: '2026-07-28T10:00:00.000Z',
        windows: {
          week: {
            activePredictions: 100,
            activeHitRate: .58,
            averageDirectionalReturn: .0005,
            independentDecisions: 100,
            independentDays: 5
          }
        }
      }
    },
    nowMs: now,
    minimumWeight: .08,
    fixedShare: .2
  });
  const total = result.weights[5] + result.weights[15] + result.weights[30];
  assert.ok(Math.abs(total - 1) < 1e-12);
  assert.equal(result.adaptive, true);
  assert.ok(result.weights[15] > result.weights[5]);
  assert.ok(result.weights[5] >= .08);
  assert.ok(result.weights[30] >= .08);
});

test('stale or future feedback cannot mutate routing weights', () => {
  const input = {
    featureNames: ['m15_trend_direction'],
    features: [0.8],
    feedback: {
      5: {
        activePredictions: 500,
        activeHitRate: 1,
        averageDirectionalReturn: .01,
        lastLabeledAt: '2026-07-28T10:04:59.000Z',
        lastEvidenceAt: '2026-06-01T00:00:00.000Z',
        windows: {
          week: {
            activePredictions: 500,
            activeHitRate: 1,
            averageDirectionalReturn: .01,
            independentDecisions: 500,
            independentDays: 7
          }
        }
      }
    },
    nowMs: Date.parse('2026-07-28T10:05:00.000Z')
  } as const;
  const result = buildAdaptiveHorizonRouter(input);
  assert.equal(result.adaptive, false);
  assert.deepEqual(result.weights, result.baseWeights);
});

test('fresh day/week/month evidence takes priority over stale lifetime luck', () => {
  const result = buildAdaptiveHorizonRouter({
    featureNames: ['m15_trend_direction'],
    features: [.8],
    nowMs: Date.parse('2026-07-28T10:05:00.000Z'),
    feedback: {
      5: {
        activePredictions: 1_000,
        activeHitRate: .9,
        averageDirectionalReturn: .01,
        lastEvidenceAt: '2026-07-28T10:00:00.000Z',
        windows: {
          day: {
            activePredictions: 30,
            activeHitRate: .30,
            averageDirectionalReturn: -.001,
            independentDecisions: 30,
            independentDays: 2
          },
          week: {
            activePredictions: 80,
            activeHitRate: .40,
            averageDirectionalReturn: -.0005,
            independentDecisions: 80,
            independentDays: 5
          },
          month: {
            activePredictions: 200,
            activeHitRate: .48,
            averageDirectionalReturn: -.0001,
            independentDecisions: 200,
            independentDays: 15
          }
        }
      },
      15: {
        activePredictions: 100,
        activeHitRate: .55,
        averageDirectionalReturn: .0002,
        lastEvidenceAt: '2026-07-28T10:00:00.000Z',
        windows: {
          day: {
            activePredictions: 30,
            activeHitRate: .65,
            averageDirectionalReturn: .001,
            independentDecisions: 30,
            independentDays: 2
          },
          week: {
            activePredictions: 80,
            activeHitRate: .60,
            averageDirectionalReturn: .0007,
            independentDecisions: 80,
            independentDays: 5
          }
        }
      }
    }
  });
  assert.equal(result.evidence[5].evidenceWindow, 'day_week_month_blend');
  assert.equal(result.evidence[15].evidenceWindow, 'day_week_month_blend');
  assert.ok(result.weights[15] > result.weights[5]);
});

test('recent processing time cannot refresh an old causal backlog', () => {
  const result = buildAdaptiveHorizonRouter({
    featureNames: ['m15_trend_direction'],
    features: [.8],
    nowMs: Date.parse('2026-07-28T10:05:00.000Z'),
    feedback: {
      15: {
        activePredictions: 1_000,
        activeHitRate: .8,
        averageDirectionalReturn: .01,
        lastLabeledAt: '2026-07-28T10:04:59.000Z',
        lastEvidenceAt: '2026-06-01T00:00:00.000Z',
        windows: {
          week: {
            activePredictions: 200,
            activeHitRate: .8,
            averageDirectionalReturn: .01,
            independentDecisions: 100,
            independentDays: 5
          }
        }
      }
    }
  });
  assert.equal(result.evidence[15].fresh, false);
  assert.equal(result.evidence[15].current, false);
  assert.equal(result.evidence[15].multiplier, 1);
  assert.equal(result.adaptive, false);
  assert.deepEqual(result.weights, result.baseWeights);
});

test('correlated forecasts from too few days keep the neutral regime prior', () => {
  const result = buildAdaptiveHorizonRouter({
    featureNames: ['m15_trend_direction'],
    features: [.8],
    nowMs: Date.parse('2026-07-28T10:05:00.000Z'),
    feedback: {
      15: {
        activePredictions: 10_000,
        activeHitRate: .99,
        averageDirectionalReturn: .02,
        lastEvidenceAt: '2026-07-28T10:00:00.000Z',
        windows: {
          day: {
            activePredictions: 10_000,
            activeHitRate: .99,
            averageDirectionalReturn: .02,
            independentDecisions: 500,
            independentDays: 1
          },
          week: {
            activePredictions: 10_000,
            activeHitRate: .99,
            averageDirectionalReturn: .02,
            independentDecisions: 500,
            independentDays: 1
          },
          month: {
            activePredictions: 10_000,
            activeHitRate: .99,
            averageDirectionalReturn: .02,
            independentDecisions: 500,
            independentDays: 1
          }
        }
      }
    }
  });
  assert.equal(result.evidence[15].fresh, true);
  assert.equal(result.evidence[15].current, false);
  assert.equal(result.evidence[15].evidenceWindow, 'none');
  assert.equal(result.adaptive, false);
  assert.deepEqual(result.weights, result.baseWeights);
});

test('lifetime luck without an independently supported recent window is ignored', () => {
  const result = buildAdaptiveHorizonRouter({
    featureNames: ['m15_trend_direction'],
    features: [.8],
    nowMs: Date.parse('2026-07-28T10:05:00.000Z'),
    feedback: {
      15: {
        activePredictions: 100_000,
        activeHitRate: 1,
        averageDirectionalReturn: .1,
        lastEvidenceAt: '2026-07-28T10:00:00.000Z'
      }
    }
  });
  assert.equal(result.evidence[15].evidenceWindow, 'none');
  assert.equal(result.adaptive, false);
  assert.deepEqual(result.weights, result.baseWeights);
});

import assert from 'node:assert/strict';
import test from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { ExitProtectionCharts } from '../components/exit-protection-charts';
import { TradeLearningScorecards } from '../components/trade-learning-scorecards';
import { TrainingProgress } from '../components/training-progress';
import { ModelRlAnalytics } from '../components/model-rl-analytics';
import { BrokerPerformanceCharts } from '../components/broker-performance-charts';

const render = (element: React.ReactNode): string => renderToStaticMarkup(element);

test('broker performance presentation never substitutes paper data for MT5 history', () => {
  const unavailable = render(createElement(BrokerPerformanceCharts, { performance: null }));
  assert.match(unavailable, /MT5 BROKER PERFORMANCE/);
  assert.match(unavailable, /Paper/);
  assert.match(unavailable, /chart-empty/);

  const snapshotOnly = render(createElement(BrokerPerformanceCharts, {
    performance: {
      mode: 'demo',
      account: { available: true, balance: 10_000, equity: 10_005 },
      freshness: { accountObservedAt: '2026-08-08T12:00:00Z', accountSnapshotCount: 1 },
      curve: [{ key: 'mark', kind: 'account_mark', timestamp: '2026-08-08T12:00:00Z', balance: 10_000, equity: 10_005, pnl: null, drawdown: .001 }]
    }
  }));
  assert.match(snapshotOnly, /MT5 BROKER PERFORMANCE/);
  assert.match(snapshotOnly, /account_mark|Risk Snapshot|Snapshot/);
  assert.doesNotMatch(snapshotOnly, /paper-equity|PaperPerformanceCharts/);
});

test('exit and learning charts render transport failure and empty API payloads without invalid SVG values', () => {
  const unavailable = render(createElement(ExitProtectionCharts, { execution: null }));
  const empty = render(createElement(ExitProtectionCharts, {
    execution: { recentTrades: [], openPositions: [] }
  }));
  const learning = render(createElement(TradeLearningScorecards, { learning: {} }));

  assert.match(unavailable, /exit-observability/);
  assert.match(unavailable, /role="alert"/);
  assert.match(empty, /exit-observability-grid/);
  assert.match(empty, /chart-empty/);
  assert.match(learning, /exit-learning-visuals/);
  assert.match(learning, /trade-learning-empty/);
  for (const markup of [unavailable, empty, learning]) {
    assert.equal(markup.includes('NaN'), false);
    assert.equal(markup.includes('Infinity'), false);
  }
});

test('new exit charts tolerate partial and malformed real-world records', () => {
  const markup = render(createElement(ExitProtectionCharts, {
    execution: {
      recentTrades: [
        null,
        { tradeId: 'missing-source', rMultiple: 1 },
        {
          tradeId: 'partial-demo',
          source: 'demo',
          symbol: 'EURUSD',
          rMultiple: Number.NaN,
          maxFavorableR: .7,
          peakToExitGivebackR: undefined
        }
      ],
      openPositions: [
        {
          positionId: 'partial-position',
          source: 'demo',
          symbol: 'XAUUSD',
          currentR: undefined,
          maxFavorableR: .4,
          givebackR: Number.POSITIVE_INFINITY,
          brokerStopLoss: null,
          initialStopLoss: null
        }
      ]
    }
  }));

  assert.match(markup, /XAUUSD/);
  assert.match(markup, /active-protection-list/);
  assert.match(markup, /N\/A/);
  assert.equal(markup.includes('NaN'), false);
  assert.equal(markup.includes('Infinity'), false);
});

test('open-position protection UI does not call a worsened stop protected or invent a hold recommendation', () => {
  const markup = render(createElement(ExitProtectionCharts, {
    execution: {
      recentTrades: [],
      openPositions: [{
        positionId: 'worse-buy-stop',
        source: 'demo',
        symbol: 'EURUSD',
        direction: 'buy',
        entryPrice: 1.1,
        initialStopLoss: 1.09,
        brokerStopLoss: 1.085,
        currentR: .1,
        maxFavorableR: .2,
        lastExitRecommendation: null
      }]
    }
  }));

  assert.match(markup, /بدتر شده/);
  assert.match(markup, /N\/A/);
  assert.equal(markup.includes('protection-installed'), false);
  assert.equal(markup.includes('hold / waiting'), false);
});

test('training progress client component has a stable no-data server render', () => {
  const missing = render(createElement(TrainingProgress, { initialProgress: null }));
  const empty = render(createElement(TrainingProgress, {
    initialProgress: {
      generatedAt: '2026-08-02T00:00:00.000Z',
      points: [],
      summary: {}
    }
  }));

  assert.match(missing, /training-progress-card/);
  assert.match(missing, /is-disconnected/);
  assert.match(missing, /chart-empty/);
  assert.match(empty, /training-progress-card/);
  assert.match(empty, /is-connected/);
  assert.match(empty, /chart-empty/);
  for (const markup of [missing, empty]) {
    assert.equal(markup.includes('NaN'), false);
    assert.equal(markup.includes('Infinity'), false);
  }
});

test('learning charts render the current v4 exit contract alongside replay evidence fields', () => {
  const markup = render(createElement(TradeLearningScorecards, {
    learning: {
      exitLearning: {
        labelContractVersion: 'interval_extreme_first_passage_giveback_vs_recovery_5bar_v4',
        maturedObservations: 1_110,
        distinctMaturedPositions: 105,
        trainingEligibleObservations: 1_010,
        trainingEligiblePositions: 101,
        trainingAvailabilityMinuteGroups: 81,
        trainingEligibleLabels: { exitNow: 549, defer: 530 },
        labels: { exitNow: 549, hold: 530, indifferent: 31 },
        trainingReady: true,
        trainingRequirements: {
          eligibleObservations: 1_000,
          distinctPositions: 100,
          availabilityMinuteGroups: 80,
          exitNowLabels: 50,
          deferLabels: 50
        }
      },
      replayEvidence: {
        unifiedCandidateDemoExperiencesReady: 35,
        use: 'candidate_calibration_and_future_challenger_research',
        directlyChangesCurrentModel: false
      }
    }
  }));

  assert.match(markup, /interval_extreme_first_passage_giveback_vs_recovery_5bar_v4/);
  assert.match(markup, /exit-ready/);
  assert.equal(markup.includes('NaN'), false);
  assert.equal(markup.includes('Infinity'), false);
});

test('trade learning scorecards render the Demo plus Paper decision-learning contract', () => {
  const markup = render(createElement(TradeLearningScorecards, {
    learning: {
      schemaVersion: 'decision-learning-report-v1',
      sourceScope: 'closed_demo_and_paper_trades_with_decision_lineage',
      tradeCounts: { total: 2, demo: 1, paper: 1 },
      learningScorecards: {
        eligibleTrades: 2,
        excludedWithoutSnapshot: 0,
        windows: {
          monthly: {
            status: 'preliminary',
            eligibleTrades: 2,
            meanR: .25,
            winRate: .5,
            factors: [{ factor: 'momentumSupport', score: .12, samples: 2 }]
          }
        },
        outcomeAttribution: {
          samples: 2,
          directionOutcomes: { direction_opportunity_confirmed: 1, direction_failed: 1 },
          timingOutcomes: { entry_timing_efficient: 1, entry_timing_adverse: 1 },
          exitOutcomes: { profit_capture_effective: 1, exit_giveback_failure: 1 }
        },
        recentTradeReviews: [{
          tradeId: 'demo-1',
          symbol: 'XAUUSD',
          direction: 'buy',
          realizedR: .4,
          maxFavorableR: .9,
          maxAdverseR: -.2,
          givebackR: .5,
          durationSeconds: 300,
          timeTo05RSeconds: 120,
          speedClass: 'fast',
          directionOutcome: 'direction_opportunity_confirmed',
          timingOutcome: 'entry_timing_efficient',
          exitOutcome: 'exit_giveback_failure',
          topEntryFactors: [{ factor: 'liquiditySweepSupport', value: .8 }],
          liquidityContext: { sweepSupport: .8, sweepRisk: 0, fastMovePrecursorSupport: .7, quality: 1 },
          evidence: { factorSnapshot: 'recorded', path: 'derived_from_persisted_observations', pathObservations: 5 }
        }]
      }
    }
  }));

  assert.match(markup, /Demo/);
  assert.match(markup, /Paper/);
  assert.match(markup, /momentumSupport|مومنتوم/);
  assert.match(markup, /trade-factor-chart/);
  assert.match(markup, /trade-path-chart/);
  assert.match(markup, /تفکیک نتیجه/);
  assert.match(markup, /XAUUSD/);
  assert.match(markup, /Sweep/);
  assert.equal(markup.includes('NaN'), false);
  assert.equal(markup.includes('Infinity'), false);
});

test('model and RL analytics renders independent head, quality, RL and funnel charts safely', () => {
  const markup = render(createElement(ModelRlAnalytics, {
    analytics: {
      sampleCount: 1,
      tradeActions: 0,
      executableDecisions: 0,
      blockerCounts: [{ reason: 'CANDIDATE_DIRECTIONAL_MASS_BELOW_THRESHOLD', count: 1 }],
      decisions: [{
        timestamp: '2026-08-03T12:00:00.000Z',
        symbol: 'XAUUSD',
        action: 'no_trade',
        edgeR: .02,
        confidence: .42,
        directionalMass: .35,
        conditionalConfidence: .7,
        executionCostR: .12,
        executionEligible: false,
        reasons: ['CANDIDATE_DIRECTIONAL_MASS_BELOW_THRESHOLD'],
        heads: [
          { horizonMinutes: 5, pUp: .2, pFlat: .7, pDown: .1 },
          { horizonMinutes: 15, pUp: .3, pFlat: .6, pDown: .1 },
          { horizonMinutes: 30, pUp: .4, pFlat: .5, pDown: .1 }
        ],
        rl: { policyVersion: 'rl-xau-M1-v1', requestedWeight: 0, effectiveWeight: 0, shadowFeedback: { samples: 1, meanAdvantage: -.01 } }
      }]
    },
    progress: { points: [] },
    recent: { models: [], trainingRuns: [], rlPolicies: [] },
    rlShadow: {
      generatedAt: '2026-08-03T12:10:00.000Z',
      requestedPolicies: 1,
      availablePolicies: 1,
      feedback: [{
        policyVersion: 'rl-xau-M1-v1',
        symbol: 'XAUUSD',
        actualTradeSamples: 0,
        counterfactualSamples: 1,
        rewardSeries: [{
          availableAt: '2026-08-03T12:05:00.000Z',
          policyReward: .01,
          advantage: .005,
          cumulativePolicyReward: .01,
          action: 'target_long',
          source: 'mature_counterfactual',
          session: 'london'
        }]
      }]
    }
  }));
  assert.match(markup, /MODEL &amp; RL ANALYTICS/);
  assert.match(markup, /Head 5/);
  assert.match(markup, /RL INFLUENCE/);
  assert.match(markup, /SIGNAL READINESS/);
  assert.match(markup, /EXECUTION ECONOMICS/);
  assert.match(markup, /OPPORTUNITY FUNNEL/);
  assert.match(markup, /NO-TRADE DIAGNOSTICS/);
  assert.match(markup, /RL MATURED LEARNING EVIDENCE/);
  assert.match(markup, /توزیع نظرهای RL/);
  assert.match(markup, /اعتبار RL در هر سشن بازار/);
  assert.equal(markup.includes('NaN'), false);
  assert.equal(markup.includes('Infinity'), false);
});

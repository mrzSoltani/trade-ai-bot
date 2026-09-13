import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildUnifiedFactorSnapshot,
  type UnifiedFactorSnapshotInput
} from '../src/unified-market-inference';

const input = (): UnifiedFactorSnapshotInput => ({
  featureNames: [
    'm1_return_1',
    'm5_ema_spread_atr',
    'm15_trend_direction',
    'm1_atr_pct',
    'm1_spread_pct',
    'm1_spread_acceleration_1_20',
    'm1_volume_acceleration_3_20',
    'm5_volume_acceleration_3_20',
    'm15_volume_acceleration_3_20',
    'h1_volume_acceleration_3_20',
    'h4_volume_acceleration_3_20',
    'd1_volume_acceleration_3_20',
    'session_london',
    'cal_post_high_5m',
    'cal_last_actual_known',
    'cal_last_surprise_z_oriented',
    'cal_last_event_importance',
    'cal_last_data_quality',
    'cal_hist_sample_confidence'
  ],
  features: [.2, .5, 1, .01, .0001, 1, 1.4, 1.2, 1.1, 1, .9, .8, 1, 1, 1, .6, 1, 1, 1],
  direction: 'buy',
  heads: [
    { horizonMinutes: 5, modelVersion: 'm5', prediction: 1, confidence: .7, pUp: .7, pDown: .2, pFlat: .1, status: 'predicted', detail: 'ok' },
    { horizonMinutes: 15, modelVersion: 'm15', prediction: 1, confidence: .6, pUp: .6, pDown: .25, pFlat: .15, status: 'predicted', detail: 'ok' },
    { horizonMinutes: 30, modelVersion: 'm30', prediction: 0, confidence: .5, pUp: .5, pDown: .3, pFlat: .2, status: 'predicted', detail: 'ok' }
  ],
  row: {
    price: 1.1,
    riskDistance: .001,
    transactionCost: .0001,
    newsDirectionalScore: .4,
    newsQuality: 'complete',
    calendarQuality: 'complete',
    calendarEventTypeId: 'USD_CPI',
    isNewsBlackout: false,
    crossMarketContext: {
      schemaVersion: 'cross-market-context-v1',
      targetDirectionalSupport: .45,
      coverage: .8,
      dispersion: .2
    },
    marketStructureContext: {
      schemaVersion: 'unified-liquidity-structure-sidecar-v1',
      timeframes: {
        M1: {
          quality: 1,
          lowerSweepReclaimAtr: .8,
          upperSweepReclaimAtr: 0,
          bullishDisplacement: .7,
          bearishDisplacement: 0,
          bullishImbalanceAtr: .2,
          bearishImbalanceAtr: 0,
          equalLowPoolStrength: .4,
          equalHighPoolStrength: 0,
          priorLowDistanceAtr: .2,
          priorHighDistanceAtr: 1,
          compressionBeforeMove: .5,
          tickActivityExpansion: 2
        },
        M5: {
          quality: .8,
          lowerSweepReclaimAtr: .4,
          upperSweepReclaimAtr: 0,
          bullishDisplacement: .3,
          bearishDisplacement: 0,
          bullishImbalanceAtr: .1,
          bearishImbalanceAtr: 0,
          equalLowPoolStrength: .2,
          equalHighPoolStrength: 0,
          priorLowDistanceAtr: .5,
          priorHighDistanceAtr: 1,
          compressionBeforeMove: .3,
          tickActivityExpansion: 1.5
        }
      }
    },
    validTimeframes: ['M1', 'M5', 'M15', 'H1', 'H4', 'D1']
  },
  confidence: .65,
  edgeR: .3,
  directionalMass: .6,
  conditionalConfidence: .7,
  bundleId: 'bundle-1',
  minProbability: .58,
  minEdgeR: .1,
  regimeTransition: {
    schemaVersion: 'causal-regime-transition-shadow-v1',
    status: 'observed',
    shadowOnly: true,
    samples: 36,
    baselineWindow: 24,
    recentWindow: 12,
    riskScore: .1,
    directionalShiftZ: .2,
    volatilityRatio: 1.1,
    spreadRatio: 1,
    rangeAccelerationRatio: 1.1,
    level: 'stable',
    observedAt: '2026-08-06T10:00:00.000Z'
  }
});

test('unified factor snapshot is independent of feature order and finite', () => {
  const first = buildUnifiedFactorSnapshot(input()) as any;
  const reversed = input();
  reversed.featureNames.reverse();
  reversed.features.reverse();
  const second = buildUnifiedFactorSnapshot(reversed) as any;
  assert.deepEqual(first.factors, second.factors);
  assert.equal(first.context.session, 'london');
  assert.equal(first.context.economicEventPhase, 'post_release_5m');
  assert.equal(first.context.economicEventTypeId, 'USD_CPI');
  assert.ok(first.factors.numericEventSupport > 0);
  assert.equal(first.schemaVersion, 'trade-factor-snapshot-v4');
  assert.equal(first.factors.crossMarketConfirmation, .45);
  assert.equal(first.factors.crossMarketCoverage, .8);
  assert.equal(first.context.marketStructureVersion, 'unified-liquidity-structure-sidecar-v1');
  assert.ok(first.factors.liquiditySweepSupport > 0);
  assert.equal(first.factors.liquiditySweepRisk, 0);
  assert.ok(first.factors.displacementSupport > 0);
  assert.ok(first.factors.imbalanceSupport > 0);
  assert.ok(first.factors.entryTimingQuality > 0);
  assert.ok(first.factors.evidenceReliability > .5);
  assert.ok(first.factors.evidenceConflictRisk >= 0);
  assert.ok(first.factors.marketTrapRiskProxy >= 0);
  assert.equal(
    first.context.evidenceInterpretation,
    'observable_market_evidence_proxy_not_participant_intent'
  );
  assert.ok(Object.values(first.factors).every((value) =>
    typeof value === 'number' && Number.isFinite(value)
  ));
});

test('buy and sell snapshots side-adjust directional evidence', () => {
  const buy = buildUnifiedFactorSnapshot(input()) as any;
  const sellInput = input();
  sellInput.direction = 'sell';
  const sell = buildUnifiedFactorSnapshot(sellInput) as any;
  assert.equal(Math.sign(buy.factors.trendSupport), 1);
  assert.equal(Math.sign(sell.factors.trendSupport), -1);
  assert.equal(buy.factors.newsSupport, .4);
  assert.equal(sell.factors.newsSupport, -.4);
  assert.ok(buy.factors.horizonAgreement > 0);
  assert.ok(sell.factors.horizonAgreement < 0);
  assert.equal(sell.factors.crossMarketConfirmation, -.45);
});

test('missing news and calendar are explicit rather than fabricated', () => {
  const missing = input();
  missing.row.newsDirectionalScore = undefined;
  missing.row.newsQuality = 'missing';
  missing.row.calendarQuality = 'missing';
  const snapshot = buildUnifiedFactorSnapshot(missing) as any;
  assert.equal(snapshot.factors.newsSupport, 0);
  assert.equal(snapshot.factors.calendarRisk, .5);
  assert.equal(snapshot.context.newsQuality, 'missing');
});

test('missing evidence lowers reliability and remains neutral instead of inventing a trap', () => {
  const complete = buildUnifiedFactorSnapshot(input()) as any;
  const missing = input();
  missing.row.crossMarketContext = undefined;
  missing.row.marketStructureContext = undefined;
  missing.row.validTimeframes = undefined;
  missing.regimeTransition = undefined;
  const removable = /_(?:volume_acceleration_3_20|spread_acceleration_1_20)$/;
  const pairs = missing.featureNames.map((name, index) => ({ name, value: missing.features[index] }))
    .filter(({ name }) => !removable.test(name));
  missing.featureNames = pairs.map(({ name }) => name);
  missing.features = pairs.map(({ value }) => value);

  const snapshot = buildUnifiedFactorSnapshot(missing) as any;
  assert.ok(snapshot.factors.evidenceReliability < complete.factors.evidenceReliability);
  assert.equal(snapshot.factors.marketTrapRiskProxy, 0);
  assert.ok(snapshot.context.evidenceMissingInputs.includes('market_structure'));
  assert.ok(snapshot.context.evidenceMissingInputs.includes('cross_market'));
  assert.ok(snapshot.context.evidenceMissingInputs.includes('volume_acceleration'));
  assert.equal(snapshot.context.evidenceStatus, 'insufficient');
});

test('conflicting point-in-time evidence raises only an observable trap-risk proxy', () => {
  const baseline = buildUnifiedFactorSnapshot(input()) as any;
  const conflicted = input();
  (conflicted.row.crossMarketContext as any).targetDirectionalSupport = -.9;
  (conflicted.row.crossMarketContext as any).dispersion = .9;
  const frames = (conflicted.row.marketStructureContext as any).timeframes;
  frames.M1.upperSweepReclaimAtr = 1.5;
  frames.M5.upperSweepReclaimAtr = 1;
  conflicted.regimeTransition = {
    ...conflicted.regimeTransition!,
    riskScore: .9,
    level: 'high'
  };
  const snapshot = buildUnifiedFactorSnapshot(conflicted) as any;

  assert.ok(snapshot.factors.evidenceConflictRisk > baseline.factors.evidenceConflictRisk);
  assert.ok(snapshot.factors.marketTrapRiskProxy > baseline.factors.marketTrapRiskProxy);
  assert.ok(snapshot.factors.evidenceReliability < baseline.factors.evidenceReliability);
  assert.equal(snapshot.contract.stateVersion, baseline.contract.stateVersion);
});

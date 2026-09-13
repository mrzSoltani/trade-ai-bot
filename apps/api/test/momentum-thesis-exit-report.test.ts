import 'reflect-metadata';
import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluateMomentumThesisExitShadow } from '../src/execution/momentum-thesis-exit-shadow';
import { PaperTradingService } from '../src/paper/paper-trading.module';

const input = {
  direction: 'buy' as const,
  currentR: -.2,
  maxFavorableR: .1,
  givebackR: .3,
  currentStopR: -.8,
  executionCostR: .08,
  transactionCostEstimateComplete: true,
  consecutiveWeakBars: 3,
  momentumEwmaR: -.08,
  momentumAccelerationR: -.04,
  directionalCloseDeltaR: -.06,
  directionalCloseLocation: -.5,
  directionalVolumeImpulse: -.2,
  liquiditySweepAgainstPosition: 1,
  liquiditySweepWithPosition: 0,
  volumeMomentumDivergence: 1,
  microstructureWeaknessScore: 3,
  marketFeatureQuality: .9,
  entryTrendSupport: .4,
  entryMomentumSupport: .4,
  currentTrendSupport: -.4,
  currentMomentumSupport: -.5,
  currentStateAvailable: true,
  currentStateAgeSeconds: 60,
  tickDynamicsAvailable: true,
  tickSignedMoveImbalance: -.5,
  tickMidReturn: -.0002
};

test('report gates only prospective persisted decisions and keeps retro projections diagnostic', async () => {
  const observedAt = '2026-08-21T10:00:00.000Z';
  const prospective = evaluateMomentumThesisExitShadow(input, {
    mode: 'prospective_at_observation', observedAt
  });
  const rows = [{
    positionId: 'prospective-position', symbol: 'XAUUSD', direction: 'buy',
    observedAt: new Date(observedAt), maturedAt: new Date('2026-08-21T10:10:00.000Z'),
    hypotheticalExitR: -.2, finalR: -.8,
    transactionCostEstimateComplete: true,
    momentumThesisExitShadow: prospective
  }, {
    positionId: 'legacy-position', symbol: 'XAUUSD', direction: 'buy',
    observedAt: new Date('2026-08-20T10:00:00.000Z'),
    maturedAt: new Date('2026-08-20T10:10:00.000Z'),
    hypotheticalExitR: -.1, finalR: -.7,
    transactionCostEstimateComplete: true,
    momentumThesisExitShadow: null
  }];
  const exitLearning = {
    find: () => ({
      sort: () => ({
        limit: () => ({ select: () => ({ lean: async () => rows }) })
      })
    })
  };
  const positions = {
    find: () => ({ sort: () => ({ select: () => ({ lean: async () => [] }) }) })
  };
  const service = new PaperTradingService(
    {} as never,
    {} as never,
    positions as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    exitLearning as never
  );

  const report = await service.momentumThesisExitShadowReport() as Record<string, any>;
  assert.equal(report.ready, true);
  assert.equal(report.overall.rowsEvaluated, 1);
  assert.equal(report.bySymbol.XAUUSD.rowsEvaluated, 1);
  assert.equal(report.retrospectiveDiagnostic.rowsEvaluated, 1);
  assert.equal(report.retrospectiveDiagnostic.researchGatePassed, false);
  assert.ok(report.retrospectiveDiagnostic.researchGateReasons.includes(
    'RETROSPECTIVE_PROJECTION_HAS_NO_PROMOTION_AUTHORITY'
  ));
  assert.equal(report.lineage.persistedDecisionRows, 1);
  assert.equal(report.lineage.retroProjectedRows, 1);
});

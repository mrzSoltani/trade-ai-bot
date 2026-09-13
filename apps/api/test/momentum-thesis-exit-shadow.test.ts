import assert from 'node:assert/strict';
import test from 'node:test';
import {
  evaluateMomentumThesisExitShadow,
  isMomentumThesisExitShadowDecision,
  summarizeMomentumThesisExitShadow,
  type MomentumThesisExitShadowInput
} from '../src/execution/momentum-thesis-exit-shadow';

const baseline = (
  overrides: Partial<MomentumThesisExitShadowInput> = {}
): MomentumThesisExitShadowInput => ({
  direction: 'buy',
  currentR: .55,
  maxFavorableR: .60,
  givebackR: .05,
  currentStopR: -.75,
  executionCostR: .08,
  transactionCostEstimateComplete: true,
  consecutiveWeakBars: 0,
  momentumEwmaR: .05,
  momentumAccelerationR: .02,
  directionalCloseDeltaR: .04,
  directionalCloseLocation: .5,
  directionalVolumeImpulse: .3,
  liquiditySweepAgainstPosition: 0,
  liquiditySweepWithPosition: 0,
  volumeMomentumDivergence: 0,
  microstructureWeaknessScore: 0,
  marketFeatureQuality: .9,
  entryTrendSupport: .4,
  entryMomentumSupport: .4,
  currentTrendSupport: .35,
  currentMomentumSupport: .35,
  currentStateAvailable: true,
  currentStateAgeSeconds: 60,
  tickDynamicsAvailable: true,
  tickSignedMoveImbalance: .4,
  tickMidReturn: .0002,
  ...overrides
});

test('healthy momentum keeps the incumbent trade and never grants authority', () => {
  const result = evaluateMomentumThesisExitShadow(baseline());
  assert.equal(isMomentumThesisExitShadowDecision(result), true);
  assert.equal(result.action, 'hold');
  assert.equal(result.health, 'healthy');
  assert.ok(result.reasons.includes('HEALTHY_MOMENTUM_DELAY_TRAIL_HYPOTHESIS'));
  assert.equal(result.executionAuthority, false);
  assert.equal(result.changesBrokerStop, false);
  assert.equal(result.canWidenStop, false);
  assert.equal(result.canReversePosition, false);
  assert.equal(result.evaluationMode, 'retrospective_projection');
  assert.equal(result.decisionObservedAt, null);
});

test('prospective lineage is explicit and requires a valid observation clock', () => {
  const observedAt = '2026-08-21T12:34:00.000Z';
  const prospective = evaluateMomentumThesisExitShadow(baseline(), {
    mode: 'prospective_at_observation', observedAt
  });
  assert.equal(prospective.evaluationMode, 'prospective_at_observation');
  assert.equal(prospective.decisionObservedAt, observedAt);
  assert.equal(isMomentumThesisExitShadowDecision(prospective), true);

  const invalidClock = evaluateMomentumThesisExitShadow(baseline(), {
    mode: 'prospective_at_observation', observedAt: 'invalid'
  });
  assert.equal(invalidClock.evaluationMode, 'retrospective_projection');
  assert.equal(invalidClock.decisionObservedAt, null);
});

test('persisted decision guard rejects any authority or malformed stop evidence', () => {
  const result = evaluateMomentumThesisExitShadow(baseline());
  assert.equal(isMomentumThesisExitShadowDecision({
    ...result,
    executionAuthority: true
  }), false);
  assert.equal(isMomentumThesisExitShadowDecision({
    ...result,
    suggestedStopR: Number.NaN
  }), false);
});

test('small protected profit does not become a close without material giveback', () => {
  const result = evaluateMomentumThesisExitShadow(baseline({
    currentR: .12,
    maxFavorableR: .55,
    givebackR: .43,
    momentumEwmaR: -.05,
    momentumAccelerationR: -.03,
    directionalCloseDeltaR: -.05,
    consecutiveWeakBars: 3
  }));
  assert.notEqual(result.action, 'close');
  assert.ok(result.netProfitFloorR > .12 || result.action === 'tighten');
});

test('material profitable giveback plus independent weakness proposes close shadow', () => {
  const result = evaluateMomentumThesisExitShadow(baseline({
    currentR: .32,
    maxFavorableR: 1.05,
    givebackR: .73,
    momentumEwmaR: -.07,
    momentumAccelerationR: -.04,
    directionalCloseDeltaR: -.06,
    liquiditySweepAgainstPosition: 1,
    microstructureWeaknessScore: 3,
    currentMomentumSupport: -.5,
    tickSignedMoveImbalance: -.5,
    tickMidReturn: -.0003
  }));
  assert.equal(result.action, 'close');
  assert.equal(result.health, 'failing');
  assert.ok(result.independentAdverseGroups.length >= 2);
  assert.ok(result.reasons.includes('MOMENTUM_FAILURE_PROFIT_CAPTURE_HYPOTHESIS'));
});

test('losing trade needs fresh Unified state and three cross-group witnesses', () => {
  const weak = baseline({
    currentR: -.35,
    maxFavorableR: .08,
    givebackR: .43,
    momentumEwmaR: -.05,
    momentumAccelerationR: -.04,
    directionalCloseDeltaR: -.05,
    liquiditySweepAgainstPosition: 1,
    currentMomentumSupport: -.5,
    currentTrendSupport: -.4
  });
  const fresh = evaluateMomentumThesisExitShadow(weak);
  assert.equal(fresh.action, 'close');
  assert.ok(fresh.reasons.includes('EARLY_THESIS_FAILURE_CLOSE_HYPOTHESIS'));

  const stale = evaluateMomentumThesisExitShadow({
    ...weak,
    currentStateAgeSeconds: 121
  });
  assert.notEqual(stale.action, 'close');
});

test('sell tick evidence is transformed into position direction', () => {
  const result = evaluateMomentumThesisExitShadow(baseline({
    direction: 'sell',
    currentR: -.25,
    maxFavorableR: .05,
    momentumEwmaR: -.05,
    momentumAccelerationR: -.03,
    directionalCloseDeltaR: -.04,
    currentMomentumSupport: -.4,
    currentTrendSupport: -.3,
    // Price rising is adverse for a sell.
    tickSignedMoveImbalance: .5,
    tickMidReturn: .0002
  }));
  assert.ok(result.adverseWitnesses.includes('TICK_FLOW_ADVERSE'));
});

test('tighten suggestion is never below the incumbent stop or above current mark', () => {
  const input = baseline({
    currentR: .70,
    maxFavorableR: .90,
    givebackR: .20,
    currentStopR: .05,
    momentumEwmaR: -.04,
    momentumAccelerationR: -.03,
    directionalCloseDeltaR: .01,
    consecutiveWeakBars: 2,
    currentMomentumSupport: .05,
    tickDynamicsAvailable: false
  });
  const result = evaluateMomentumThesisExitShadow(input);
  assert.equal(result.action, 'tighten');
  assert.notEqual(result.suggestedStopR, null);
  assert.ok(result.suggestedStopR! > input.currentStopR);
  assert.ok(result.suggestedStopR! <= input.currentR - .05);
});

test('missing cost or low feature quality fails closed to hold', () => {
  for (const input of [
    baseline({ transactionCostEstimateComplete: false }),
    baseline({ marketFeatureQuality: .69 })
  ]) {
    const result = evaluateMomentumThesisExitShadow({
      ...input,
      momentumEwmaR: -.1,
      directionalCloseDeltaR: -.1,
      liquiditySweepAgainstPosition: 1
    });
    assert.equal(result.action, 'hold');
    assert.equal(result.health, 'unavailable');
    assert.ok(result.reasons.includes('SHADOW_EVIDENCE_INCOMPLETE'));
  }
});

test('historical summary uses only the first close opinion per position', () => {
  const close = evaluateMomentumThesisExitShadow(baseline({
    currentR: -.3,
    maxFavorableR: .05,
    momentumEwmaR: -.1,
    momentumAccelerationR: -.05,
    directionalCloseDeltaR: -.08,
    liquiditySweepAgainstPosition: 1,
    currentTrendSupport: -.5,
    currentMomentumSupport: -.5
  }));
  assert.equal(close.action, 'close');
  const summary = summarizeMomentumThesisExitShadow([
    {
      positionId: 'p1', symbol: 'XAUUSD',
      observedAt: '2026-08-01T10:00:00.000Z',
      availableAt: '2026-08-01T10:10:00.000Z',
      exitAdvantageR: .20, decision: close
    },
    {
      positionId: 'p1', symbol: 'XAUUSD',
      observedAt: '2026-08-01T10:01:00.000Z',
      availableAt: '2026-08-01T10:10:00.000Z',
      exitAdvantageR: -.40, decision: close
    },
    {
      positionId: 'p2', symbol: 'XAUUSD',
      observedAt: '2026-08-02T10:00:00.000Z',
      availableAt: '2026-08-02T10:10:00.000Z',
      exitAdvantageR: -.10, decision: close
    }
  ]);
  assert.equal(summary.firstCloseRecommendations, 2);
  assert.equal(summary.firstCloseIndependentDays, 2);
  assert.equal(summary.beneficialCloseRecommendations, 1);
  assert.equal(summary.harmfulCloseRecommendations, 1);
  assert.equal(summary.meanExitAdvantageR, .05);
  assert.equal(summary.researchGatePassed, false);
  assert.equal(summary.executionAllowed, false);
});

test('historical summary rejects rows available before their observation', () => {
  const decision = evaluateMomentumThesisExitShadow(baseline());
  const summary = summarizeMomentumThesisExitShadow([{
    positionId: 'future-leak', symbol: 'XAUUSD',
    observedAt: '2026-08-02T10:00:00.000Z',
    availableAt: '2026-08-02T09:59:00.000Z',
    exitAdvantageR: 1, decision
  }]);
  assert.equal(summary.rowsEvaluated, 0);
});

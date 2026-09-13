import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEMO_PROFIT_PROTECTION_POLICY_VERSION,
  buildExitMicrostructure,
  evaluateAdaptiveProfitProtection,
  updateBrokerExitMomentum,
  updateBrokerPositionLearning
} from '../src/execution/demo-position-learning';

test('minute weakness uses the last sampled R instead of the latest broker mark', () => {
  const firstWeakMinute = updateBrokerExitMomentum({
    currentR: .48,
    lastObservedR: .62,
    consecutiveWeakBars: 0,
    momentumEwmaR: 0,
    weakMoveThresholdR: .03,
    newObservation: true
  });
  assert.equal(firstWeakMinute.directionalDeltaR, -.14);
  assert.equal(firstWeakMinute.consecutiveWeakBars, 1);
  assert.ok(firstWeakMinute.momentumEwmaR < 0);

  const intraminuteMark = updateBrokerExitMomentum({
    currentR: .46,
    lastObservedR: .48,
    consecutiveWeakBars: firstWeakMinute.consecutiveWeakBars,
    momentumEwmaR: firstWeakMinute.momentumEwmaR,
    weakMoveThresholdR: .03,
    newObservation: false
  });
  assert.equal(intraminuteMark.directionalDeltaR, 0);
  assert.equal(intraminuteMark.consecutiveWeakBars, 1);

  const secondWeakMinute = updateBrokerExitMomentum({
    currentR: .31,
    lastObservedR: .48,
    consecutiveWeakBars: intraminuteMark.consecutiveWeakBars,
    momentumEwmaR: intraminuteMark.momentumEwmaR,
    weakMoveThresholdR: .03,
    newObservation: true
  });
  assert.ok(Math.abs(secondWeakMinute.directionalDeltaR + .17) < 1e-12);
  assert.equal(secondWeakMinute.consecutiveWeakBars, 2);
});

test('a neutral closed minute resets the consecutive weakness streak', () => {
  const result = updateBrokerExitMomentum({
    currentR: .49,
    lastObservedR: .50,
    consecutiveWeakBars: 2,
    momentumEwmaR: -.04,
    weakMoveThresholdR: .03,
    newObservation: true
  });
  assert.equal(result.consecutiveWeakBars, 0);
});

test('M1 microstructure detects a volume-backed upper sweep for a long', () => {
  const candles = Array.from({ length: 20 }, (_, index) => ({
    open: 100 + (index * .01),
    high: 100.30 + (index * .01),
    low: 99.80 + (index * .01),
    close: 100.05 + (index * .01),
    tickVolume: 100 + (index % 3)
  }));
  candles.push({
    open: 100.25,
    high: 100.70,
    low: 100.10,
    close: 100.20,
    tickVolume: 180
  });
  const result = buildExitMicrostructure(candles, 'buy', 1);
  assert.ok(result.featureQuality >= .99);
  assert.ok(result.liquiditySweepAgainstPosition > 0);
  assert.ok(result.volumeAcceleration > 1);
  assert.ok(result.weaknessScore >= 2);
});

test('fresh multi-signal microstructure can protect profit without two weak minutes', () => {
  const decision = evaluateAdaptiveProfitProtection({
    direction: 'buy',
    entryPrice: 100,
    currentPrice: 100.25,
    initialStopLoss: 99,
    currentStopLoss: 100.05,
    currentR: .25,
    maxFavorableR: 1.1,
    givebackR: .85,
    weakBars: 0,
    executionCostR: .02,
    transactionCostEstimateComplete: true,
    microstructureWeaknessScore: 3,
    liquiditySweepAgainstPosition: .15,
    volumeMomentumDivergence: .20,
    microstructureFeatureQuality: .95
  });
  assert.equal(decision.action, 'close_profit');
  assert.ok(decision.reasons.includes('M1_MICROSTRUCTURE_WEAKNESS_CONFIRMED'));
});

test('broker Demo path records MFE, MAE and profit giveback in R', () => {
  const favorable = updateBrokerPositionLearning({ initialRisk: 10 }, 8);
  assert.equal(favorable.currentR, .8);
  assert.equal(favorable.maxFavorableR, .8);
  assert.equal(favorable.maxAdverseR, 0);
  assert.equal(favorable.givebackR, 0);

  const pullback = updateBrokerPositionLearning({
    initialRisk: 10,
    ...favorable
  }, 3);
  assert.equal(pullback.currentR, .3);
  assert.equal(pullback.maxFavorableR, .8);
  assert.equal(pullback.givebackR, .5);

  const adverse = updateBrokerPositionLearning({
    initialRisk: 10,
    ...pullback
  }, -4);
  assert.equal(adverse.maxAdverseR, -.4);
  assert.equal(adverse.troughUnrealizedPnl, -4);
  assert.equal(adverse.maxFavorableR, .8);
});

test('missing risk fails closed without producing non-finite R values', () => {
  const result = updateBrokerPositionLearning({ initialRisk: 0 }, 25);
  assert.equal(result.currentR, 0);
  assert.equal(result.maxFavorableR, 0);
  assert.equal(result.givebackR, 0);
  assert.ok(Object.values(result).every(Number.isFinite));
});

test('Demo profit guard moves a profitable position to a positive server-side floor', () => {
  const decision = evaluateAdaptiveProfitProtection({
    direction: 'buy',
    entryPrice: 100,
    currentPrice: 100.8,
    initialStopLoss: 99,
    currentStopLoss: 99,
    currentR: .75,
    maxFavorableR: .8,
    givebackR: .05,
    weakBars: 0
  });
  assert.equal(decision.action, 'tighten_stop');
  assert.equal(decision.policyVersion, DEMO_PROFIT_PROTECTION_POLICY_VERSION);
  assert.equal(decision.lockedR, .05);
  assert.equal(decision.desiredStopLoss, 100.05);
  assert.ok(decision.reasons.includes('BREAKEVEN_PROTECTION_ACTIVATED'));
});

test('staged Demo policy can install the first broker floor at half an R', () => {
  const decision = evaluateAdaptiveProfitProtection(
    {
      direction: 'buy',
      entryPrice: 100,
      currentPrice: 100.55,
      initialStopLoss: 99,
      currentStopLoss: 99,
      currentR: .55,
      maxFavorableR: .55,
      givebackR: 0,
      executionCostR: .02,
      transactionCostEstimateComplete: true
    },
    { activationR: .50 }
  );
  assert.equal(decision.action, 'tighten_stop');
  assert.ok(Math.abs(Number(decision.desiredStopLoss) - 100.07) < 1e-12);
  assert.equal(decision.lockedR, .05);
});

test('adaptive trailing is symmetric and never loosens an existing stop', () => {
  const sell = evaluateAdaptiveProfitProtection({
    direction: 'sell',
    entryPrice: 100,
    currentPrice: 98.9,
    initialStopLoss: 101,
    currentStopLoss: 100.2,
    currentR: 1.05,
    maxFavorableR: 1.2,
    givebackR: .15,
    weakBars: 0
  });
  assert.equal(sell.action, 'tighten_stop');
  assert.ok(Math.abs(Number(sell.desiredStopLoss) - 99.25) < 1e-12);
  assert.ok(Math.abs(sell.lockedR - .75) < 1e-12);

  const alreadyProtected = evaluateAdaptiveProfitProtection({
    direction: 'sell',
    entryPrice: 100,
    currentPrice: 98.9,
    initialStopLoss: 101,
    currentStopLoss: 99.1,
    currentR: 1.05,
    maxFavorableR: 1.2,
    givebackR: .15,
    weakBars: 0
  });
  assert.equal(alreadyProtected.action, 'hold');
  assert.equal(alreadyProtected.desiredStopLoss, null);
});

test('confirmed profit giveback exits while the trade is still positive', () => {
  const decision = evaluateAdaptiveProfitProtection({
    direction: 'buy',
    entryPrice: 100,
    currentPrice: 100.25,
    initialStopLoss: 99,
    currentStopLoss: 100.70,
    currentR: .20,
    maxFavorableR: 1.1,
    givebackR: .9,
    weakBars: 2
  });
  assert.equal(decision.action, 'close_profit');
  assert.ok(decision.reasons.includes('MULTI_MINUTE_WEAKNESS_CONFIRMED'));
});

test('profit floor adds known execution friction before converting R to price', () => {
  const decision = evaluateAdaptiveProfitProtection({
    direction: 'buy',
    entryPrice: 100,
    currentPrice: 100.8,
    initialStopLoss: 99,
    currentStopLoss: 99,
    currentR: .8,
    maxFavorableR: .8,
    givebackR: 0,
    weakBars: 0,
    executionCostR: .20,
    transactionCostEstimateComplete: true
  });
  assert.equal(decision.action, 'tighten_stop');
  assert.equal(decision.lockedR, .05);
  assert.equal(decision.grossStopFloorR, .25);
  assert.equal(decision.desiredStopLoss, 100.25);
});

test('incomplete cost evidence never triggers a market profit close', () => {
  const decision = evaluateAdaptiveProfitProtection({
    direction: 'buy',
    entryPrice: 100,
    currentPrice: 100.25,
    initialStopLoss: 99,
    currentStopLoss: 100.70,
    currentR: .20,
    maxFavorableR: 1.1,
    givebackR: .9,
    weakBars: 2,
    transactionCostEstimateComplete: false
  });
  assert.equal(decision.action, 'hold');
  assert.ok(decision.reasons.includes('EXISTING_STOP_ALREADY_AT_OR_ABOVE_PROTECTION_FLOOR'));
});

test('profit guard fails closed when original stop geometry is unavailable', () => {
  const decision = evaluateAdaptiveProfitProtection({
    direction: 'buy',
    entryPrice: 100,
    currentPrice: 101,
    initialStopLoss: 0,
    currentR: 1,
    maxFavorableR: 1
  });
  assert.equal(decision.action, 'hold');
  assert.equal(decision.desiredStopLoss, null);
  assert.ok(decision.reasons.includes('PROFIT_PROTECTION_INPUT_INCOMPLETE'));
});

test('critical pre-activation giveback exits only after confirmed minute weakness', () => {
  const decision = evaluateAdaptiveProfitProtection({
    direction: 'buy',
    entryPrice: 100,
    currentPrice: 100.2,
    initialStopLoss: 99,
    currentStopLoss: 99,
    currentR: .20,
    maxFavorableR: .58,
    givebackR: .38,
    weakBars: 2,
    executionCostR: .02,
    transactionCostEstimateComplete: true
  });
  assert.equal(decision.action, 'close_profit');
  assert.ok(decision.reasons.includes('EARLY_MFE_GIVEBACK_CRITICAL'));
  assert.ok((decision.desiredStopLoss ?? 0) > 100);
});

test('critical pre-activation giveback ignores a single weak minute', () => {
  const decision = evaluateAdaptiveProfitProtection({
    direction: 'buy',
    entryPrice: 100,
    currentPrice: 100.2,
    initialStopLoss: 99,
    currentStopLoss: 99,
    currentR: .20,
    maxFavorableR: .58,
    givebackR: .38,
    weakBars: 1,
    executionCostR: .02,
    transactionCostEstimateComplete: true
  });
  assert.equal(decision.action, 'hold');
});

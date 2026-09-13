import assert from 'node:assert/strict';
import test from 'node:test';
import { classifyFastImpulse, costAwareTargetDistance, labelFirstPassage } from '../src/research/execution-labels';

test('first-passage label honors 2R target and 1R stop', () => {
  const result = labelFirstPassage(100, 1, [
    { open: 100, high: 100.5, low: 99.5, close: 100.2 },
    { open: 100.2, high: 102.4, low: 100, close: 102.35 }
  ], 2, .001);
  assert.equal(result.label, 1);
  assert.equal(result.labelEndIndex, 1);
  assert.equal(result.outcome, 'long_target');
  assert.ok(result.executableReturn > 0);
  assert.ok(result.executableReturnNet < result.executableReturn);
  const costDistance = 100 * .001;
  assert.ok(((result.targetDistance - costDistance) / (result.riskDistance + costDistance)) >= 2);
});

test('ambiguous OHLC barrier is not counted as a win', () => {
  const result = labelFirstPassage(100, 1, [{ open: 100, high: 102.1, low: 99, close: 100 }], 1);
  assert.equal(result.label, 0);
  assert.equal(result.quality, 'm1_ohlc_worst_case');
  assert.equal(result.outcome, 'ambiguous');
  assert.equal(result.executableReturn, 0);
});

test('cost-aware target preserves the requested net reward-to-risk ratio', () => {
  const target = costAwareTargetDistance(100, 1, .001, 2);
  const costDistance = .1;
  assert.ok(Math.abs(target - 2.3) < 1e-12);
  assert.ok(Math.abs(((target - costDistance) / (1 + costDistance)) - 2) < 1e-12);
});

test('first-passage starts at the next executable open instead of charging a pre-fill gap', () => {
  const result = labelFirstPassage(100, 1, [
    { open: 96, high: 97, low: 95, close: 96 }
  ], 1, 0, 2);
  assert.equal(result.entryPrice, 96);
  assert.ok(Math.abs(result.executableLongReturn - (-1 / 96)) < 1e-12);
  assert.ok(Math.abs(result.executableShortReturn - (-1 / 96)) < 1e-12);
});

test('a favorable gap before fill is never labeled as captured profit', () => {
  const result = labelFirstPassage(100, 1, [
    { open: 103, high: 103, low: 103, close: 103 }
  ], 1, 0, 2);
  assert.equal(result.entryPrice, 103);
  assert.equal(result.label, 0);
  assert.equal(result.executableLongReturn, 0);
  assert.equal(result.executableShortReturn, 0);
});

test('ambiguous OHLC is an adverse directional return, not a free zero-return trade', () => {
  const result = labelFirstPassage(100, 1, [
    { open: 100, high: 103, low: 98, close: 100 }
  ], 1, 0, 2);
  assert.equal(result.label, 0);
  assert.equal(result.executableLongReturn, -.01);
  assert.equal(result.executableShortReturn, -.01);
});

test('fast impulse label tiers conservative cost-aware 1R, 1.5R and 2R moves within five future bars', () => {
  const fastBars = [
    { open: 100, high: 100.5, low: 99.5, close: 100.2 },
    { open: 100.2, high: 102.5, low: 100, close: 102.4 },
    { open: 102.4, high: 102.6, low: 102, close: 102.5 },
    { open: 102.5, high: 102.6, low: 102.3, close: 102.4 },
    { open: 102.4, high: 102.5, low: 102.2, close: 102.3 }
  ];
  const fast = labelFirstPassage(100, 1, fastBars, 5, 0, 2);
  const fastImpulse = classifyFastImpulse(fast, fastBars);
  assert.equal(fastImpulse.label, 1);
  assert.equal(fastImpulse.direction, 1);
  assert.equal(fastImpulse.barsToTarget, 2);
  assert.equal(fastImpulse.tier, 'exceptional');
  assert.equal(fastImpulse.strength, 3);
  assert.equal(fastImpulse.targetRiskReward, 2);
  assert.equal(fastImpulse.barsTo1R, 2);
  assert.equal(fastImpulse.barsTo1p5R, 2);
  assert.equal(fastImpulse.barsTo2R, 2);
  assert.equal(fastImpulse.fastProfitBucket, 'immediate_1_2');
  assert.ok(fastImpulse.targetRPerBar >= 1);

  const mediumBars = [
    { open: 100, high: 100.4, low: 99.6, close: 100.1 },
    { open: 100.1, high: 100.6, low: 99.8, close: 100.2 },
    { open: 100.2, high: 100.8, low: 100, close: 100.5 },
    { open: 100.5, high: 101.2, low: 100.4, close: 101.1 },
    { open: 101.1, high: 101.3, low: 100.9, close: 101.2 }
  ];
  const medium = labelFirstPassage(100, 1, mediumBars, 5, 0, 2);
  assert.equal(classifyFastImpulse(medium, mediumBars).label, 1);
  assert.equal(classifyFastImpulse(medium, mediumBars).tier, 'medium');
  assert.equal(classifyFastImpulse(medium, mediumBars).targetRiskReward, 1);

  const strongBars = [
    { open: 100, high: 100.5, low: 99.5, close: 100.2 },
    { open: 100.2, high: 100.9, low: 100, close: 100.7 },
    { open: 100.7, high: 101.7, low: 100.6, close: 101.6 },
    { open: 101.6, high: 101.7, low: 101.4, close: 101.5 },
    { open: 101.5, high: 101.6, low: 101.3, close: 101.4 }
  ];
  const strong = labelFirstPassage(100, 1, strongBars, 5, 0, 2);
  assert.equal(classifyFastImpulse(strong, strongBars).tier, 'strong');
  assert.equal(classifyFastImpulse(strong, strongBars).targetRiskReward, 1.5);

  const tooSlowBars = [
    { open: 100, high: 100.3, low: 99.7, close: 100.1 },
    { open: 100.1, high: 100.4, low: 99.8, close: 100.2 },
    { open: 100.2, high: 100.5, low: 99.9, close: 100.3 },
    { open: 100.3, high: 100.7, low: 100, close: 100.4 },
    { open: 100.4, high: 100.9, low: 100.1, close: 100.6 },
    { open: 100.6, high: 102.2, low: 100.5, close: 102.1 }
  ];
  const tooSlow = labelFirstPassage(100, 1, tooSlowBars, 6, 0, 2);
  assert.equal(classifyFastImpulse(tooSlow, tooSlowBars).label, 0);
  assert.equal(classifyFastImpulse(tooSlow, tooSlowBars).tier, 'quiet');

  const ambiguousBars = [
    { open: 100, high: 103, low: 98, close: 100 },
    { open: 100, high: 100.2, low: 99.8, close: 100 },
    { open: 100, high: 100.2, low: 99.8, close: 100 },
    { open: 100, high: 100.2, low: 99.8, close: 100 },
    { open: 100, high: 100.2, low: 99.8, close: 100 }
  ];
  const ambiguous = labelFirstPassage(100, 1, ambiguousBars, 5, 0, 2);
  assert.equal(classifyFastImpulse(ambiguous, ambiguousBars).label, 0);
  assert.equal(classifyFastImpulse(ambiguous, ambiguousBars).strength, 0);
});

test('0.5R timing remains available for a quiet label and rejects equal-bar two-sided ambiguity', () => {
  const oneSidedBars = [
    { open: 100, high: 100.6, low: 99.8, close: 100.4 },
    { open: 100.4, high: 100.7, low: 100.1, close: 100.5 },
    { open: 100.5, high: 100.8, low: 100.2, close: 100.6 },
    { open: 100.6, high: 100.8, low: 100.3, close: 100.5 },
    { open: 100.5, high: 100.7, low: 100.2, close: 100.4 }
  ];
  const quiet = labelFirstPassage(100, 1, oneSidedBars, 5, 0, 2);
  const quietImpulse = classifyFastImpulse(quiet, oneSidedBars);
  assert.equal(quietImpulse.label, 0);
  assert.equal(quietImpulse.barsTo0p5R, 1);
  assert.equal(quietImpulse.barsTo1R, null);

  const ambiguousHalfR = [
    { open: 100, high: 100.6, low: 99.4, close: 100 },
    { open: 100, high: 100.2, low: 99.8, close: 100 },
    { open: 100, high: 100.2, low: 99.8, close: 100 },
    { open: 100, high: 100.2, low: 99.8, close: 100 },
    { open: 100, high: 100.2, low: 99.8, close: 100 }
  ];
  const ambiguous = labelFirstPassage(100, 1, ambiguousHalfR, 5, 0, 2);
  assert.equal(classifyFastImpulse(ambiguous, ambiguousHalfR).barsTo0p5R, null);
});

test('fast-profit timing distinguishes first 1R from a later highest tier', () => {
  const bars = [
    { open: 100, high: 101.2, low: 99.4, close: 101 },
    { open: 101, high: 101.3, low: 100.8, close: 101.1 },
    { open: 101.1, high: 101.5, low: 100.9, close: 101.3 },
    { open: 101.3, high: 101.7, low: 101.1, close: 101.5 },
    { open: 101.5, high: 102.1, low: 101.4, close: 102 }
  ];
  const result = labelFirstPassage(100, 1, bars, 5, 0, 2);
  const impulse = classifyFastImpulse(result, bars);
  assert.equal(impulse.barsToTarget, 5);
  assert.equal(impulse.barsTo1R, 1);
  assert.equal(impulse.barsTo1p5R, 3);
  assert.equal(impulse.barsTo2R, 5);
  assert.equal(impulse.fastProfitBucket, 'immediate_1_2');
});

test('five-bar excursion keeps scanning after an early 2R first passage', () => {
  const bars = [
    { open: 100, high: 102.1, low: 99.8, close: 102 },
    { open: 102, high: 104, low: 101.8, close: 103.8 },
    { open: 103.8, high: 103.9, low: 103.2, close: 103.5 },
    { open: 103.5, high: 103.7, low: 103.1, close: 103.4 },
    { open: 103.4, high: 103.6, low: 103, close: 103.2 }
  ];
  const result = labelFirstPassage(100, 1, bars, 5, 0, 2);
  const impulse = classifyFastImpulse(result, bars);

  assert.equal(impulse.barsTo2R, 1);
  assert.equal(impulse.maxFavorableMove5mPrice, 4);
  assert.equal(impulse.maxFavorableMove5mR, 4);
});

test('XAUUSD six-dollar auxiliary target is exact, five-bar bounded and symbol-local', () => {
  const exact = [
    { open: 2000, high: 2002, low: 1999, close: 2001 },
    { open: 2001, high: 2004, low: 2000.5, close: 2003 },
    { open: 2003, high: 2006, low: 2002.5, close: 2005.5 },
    { open: 2005.5, high: 2005.8, low: 2005, close: 2005.4 },
    { open: 2005.4, high: 2005.7, low: 2005, close: 2005.2 }
  ];
  const result = labelFirstPassage(2000, 2, exact, 5, 0, 2);
  const xau = classifyFastImpulse(result, exact, 0, 'XAUUSD');
  assert.equal(xau.xauSixDollarLabel, 1);
  assert.equal(xau.xauSixDollarDirection, 1);
  assert.equal(xau.xauSixDollarBarsToTarget, 3);
  assert.equal(xau.xauSixDollarThresholdPrice, 6);
  assert.equal(
    classifyFastImpulse(result, exact, 0, 'EURUSD').xauSixDollarLabel,
    null
  );

  const fiveNinetyNine = exact.map((bar, index) => index === 2
    ? { ...bar, high: 2005.99 }
    : bar);
  const below = labelFirstPassage(2000, 2, fiveNinetyNine, 5, 0, 2);
  assert.equal(
    classifyFastImpulse(below, fiveNinetyNine, 0, 'XAUUSD')
      .xauSixDollarLabel,
    0
  );

  const arrivesOnBarSix = [
    ...fiveNinetyNine,
    { open: 2005.2, high: 2006.5, low: 2005, close: 2006.2 }
  ];
  const late = labelFirstPassage(2000, 2, arrivesOnBarSix, 6, 0, 2);
  assert.equal(
    classifyFastImpulse(late, arrivesOnBarSix, 0, 'XAUUSD')
      .xauSixDollarLabel,
    0
  );
});

test('XAUUSD same-bar six-dollar target and stop is conservative', () => {
  const bars = [
    { open: 2000, high: 2006.2, low: 1998, close: 2003 },
    { open: 2003, high: 2004, low: 2002, close: 2003 },
    { open: 2003, high: 2004, low: 2002, close: 2003 },
    { open: 2003, high: 2004, low: 2002, close: 2003 },
    { open: 2003, high: 2004, low: 2002, close: 2003 }
  ];
  const result = labelFirstPassage(2000, 2, bars, 5, 0, 2);
  const impulse = classifyFastImpulse(result, bars, 0, 'XAUUSD');
  assert.equal(impulse.xauSixDollarLabel, 0);
  assert.equal(impulse.xauSixDollarDirection, 0);
  assert.equal(impulse.xauSixDollarBarsToTarget, null);
});

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildAtomicBrokerClosePipeline,
  buildAtomicBrokerMarkPipeline,
  mergeBrokerPathExtrema
} from '../src/execution/broker-position-atomic-state';

test('an out-of-order favorable mark improves MFE without regressing current state clock', () => {
  const currentClock = new Date('2026-08-24T10:10:45.000Z');
  const originalFavorableAt = new Date('2026-08-24T10:08:00.000Z');
  const result = mergeBrokerPathExtrema({
    currentR: .2,
    maxFavorableR: .8,
    maxAdverseR: -.3,
    maxFavorableAt: originalFavorableAt,
    maxAdverseAt: new Date('2026-08-24T10:02:00.000Z'),
    peakUnrealizedPnl: 8,
    troughUnrealizedPnl: -3,
    lastBrokerMarkAt: currentClock,
    lastExitRecommendationAt: currentClock
  }, {
    currentR: 1.2,
    pnl: 12,
    observedAt: new Date('2026-08-24T10:09:00.000Z')
  });

  assert.equal(result.currentR, .2);
  assert.equal(result.maxFavorableR, 1.2);
  assert.equal(result.maxFavorableAt?.toISOString(), '2026-08-24T10:09:00.000Z');
  assert.equal(result.maxAdverseR, -.3);
  assert.equal(result.peakUnrealizedPnl, 12);
  assert.equal(result.givebackR, 1);
  assert.equal(result.lastBrokerMarkAt.getTime(), currentClock.getTime());
});

test('an out-of-order adverse mark improves MAE without erasing MFE', () => {
  const result = mergeBrokerPathExtrema({
    currentR: .25,
    maxFavorableR: 1.1,
    maxAdverseR: -.2,
    maxFavorableAt: new Date('2026-08-24T10:08:00.000Z'),
    maxAdverseAt: new Date('2026-08-24T10:03:00.000Z'),
    peakUnrealizedPnl: 11,
    troughUnrealizedPnl: -2,
    lastBrokerMarkAt: new Date('2026-08-24T10:10:00.000Z'),
    lastExitRecommendationAt: new Date('2026-08-24T10:10:00.000Z')
  }, {
    currentR: -.7,
    pnl: -7,
    observedAt: new Date('2026-08-24T10:06:00.000Z')
  });

  assert.equal(result.currentR, .25);
  assert.equal(result.maxFavorableR, 1.1);
  assert.equal(result.maxAdverseR, -.7);
  assert.equal(result.maxAdverseAt?.toISOString(), '2026-08-24T10:06:00.000Z');
  assert.equal(result.peakUnrealizedPnl, 11);
  assert.equal(result.troughUnrealizedPnl, -7);
});

test('equal extrema retain the timestamp of the first strict extreme', () => {
  const firstFavorableAt = new Date('2026-08-24T10:04:00.000Z');
  const firstAdverseAt = new Date('2026-08-24T10:02:00.000Z');
  const equalHigh = mergeBrokerPathExtrema({
    currentR: .4,
    maxFavorableR: 1,
    maxAdverseR: -.5,
    maxFavorableAt: firstFavorableAt,
    maxAdverseAt: firstAdverseAt,
    peakUnrealizedPnl: 10,
    troughUnrealizedPnl: -5,
    lastBrokerMarkAt: new Date('2026-08-24T10:05:00.000Z'),
    lastExitRecommendationAt: new Date('2026-08-24T10:05:00.000Z')
  }, {
    currentR: 1,
    pnl: 10,
    observedAt: new Date('2026-08-24T10:06:00.000Z')
  });
  const equalLow = mergeBrokerPathExtrema(equalHigh, {
    currentR: -.5,
    pnl: -5,
    observedAt: new Date('2026-08-24T10:07:00.000Z')
  });

  assert.equal(equalHigh.maxFavorableAt?.getTime(), firstFavorableAt.getTime());
  assert.equal(equalLow.maxAdverseAt?.getTime(), firstAdverseAt.getTime());
});

test('atomic mark pipeline guards latest fields while merging extrema independently', () => {
  const observedAt = new Date('2026-08-24T10:09:30.000Z');
  const pipeline = buildAtomicBrokerMarkPipeline({
    observedAt,
    observedMinute: new Date('2026-08-24T10:09:00.000Z'),
    currentR: 1.2,
    unrealizedPnl: 12,
    latestFields: {
      pnl: 12,
      lastPrice: 3450,
      maxFavorableR: -99,
      lastBrokerMarkAt: new Date(0)
    }
  });
  const firstSet = pipeline[0]?.$set as Record<string, any>;

  assert.equal(pipeline.length, 2);
  assert.ok(firstSet.maxFavorableR.$max);
  assert.ok(firstSet.maxAdverseR.$min);
  assert.ok(firstSet.maxFavorableAt.$cond);
  assert.ok(firstSet.maxAdverseAt.$cond);
  assert.ok(firstSet.pnl.$cond, 'current PnL must be guarded by the latest-clock expression');
  assert.ok(firstSet.lastPrice.$cond);
  assert.ok(firstSet.lastBrokerMarkAt.$max);
  assert.notEqual(firstSet.maxFavorableR?.$literal, -99);
  assert.ok((pipeline[1]?.$set as Record<string, any>).givebackR.$max);
});

test('atomic close pipeline force-sets the immutable result and retains max/min operators', () => {
  const closedAt = new Date('2026-08-24T10:12:00.000Z');
  const pipeline = buildAtomicBrokerClosePipeline({
    closedAt,
    currentR: .2,
    realizedPnl: 2,
    closeFields: {
      status: 'closed',
      closedAt,
      pnl: 2,
      maxAdverseR: 999
    }
  });
  const firstSet = pipeline[0]?.$set as Record<string, any>;

  assert.equal(firstSet.status.$literal, 'closed');
  assert.equal(firstSet.closedAt.$literal, closedAt);
  assert.equal(firstSet.currentR.$literal, .2);
  assert.ok(firstSet.maxFavorableR.$max);
  assert.ok(firstSet.maxAdverseR.$min);
  assert.notEqual(firstSet.maxAdverseR?.$literal, 999);
  assert.ok(firstSet.lastBrokerMarkAt.$max);
});

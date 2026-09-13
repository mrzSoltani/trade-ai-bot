import assert from 'node:assert/strict';
import test from 'node:test';
import { headLevelProgress, recordedRuntimeSeconds } from '../lib/agent-progress';

test('sequence challenger progress is completed-head progress, not epoch progress', () => {
  assert.deepEqual(headLevelProgress({
    metrics: { completedHeads: 0, totalHeads: 3, epochs: 48 }
  }), {
    completedHeads: 0,
    totalHeads: 3,
    completionPercent: 0
  });
  assert.equal(headLevelProgress({ metrics: { completedHeads: 4, totalHeads: 3 } }), null);
  assert.equal(headLevelProgress({ metrics: { completedHeads: 0 } }), null);
});

test('runtime uses only a valid recorded start timestamp', () => {
  assert.equal(recordedRuntimeSeconds('2026-08-09T10:00:00.000Z', Date.parse('2026-08-09T13:00:12.900Z')), 10_812);
  assert.equal(recordedRuntimeSeconds('invalid', Date.now()), null);
  assert.equal(recordedRuntimeSeconds('2026-08-10T10:00:00.000Z', Date.parse('2026-08-09T13:00:00.000Z')), null);
});

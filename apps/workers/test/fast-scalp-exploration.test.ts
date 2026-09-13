import test from 'node:test';
import assert from 'node:assert/strict';
import { selectFastScalpDemoExplorationAction, shouldSampleFastScalpDemoExploration } from '../src/fast-scalp';
import { mt5ExecutionComment } from '../src/trading-execution';

test('fast scalp demo exploration sampling is deterministic across restarts', () => {
  const key = 'model-1:EURUSD:1784600000';
  const first = shouldSampleFastScalpDemoExploration(key, .35);
  assert.equal(shouldSampleFastScalpDemoExploration(key, .35), first);
});

test('fast scalp demo exploration respects disabled and full sampling rates', () => {
  assert.equal(shouldSampleFastScalpDemoExploration('same-key', 0), false);
  assert.equal(shouldSampleFastScalpDemoExploration('same-key', 1), true);
  assert.equal(shouldSampleFastScalpDemoExploration('same-key', Number.NaN), false);
});

test('uncertainty exploration uses the strongest directional probability above its demo floor', () => {
  assert.equal(selectFastScalpDemoExplorationAction(0, .51, .06, .45), 1);
  assert.equal(selectFastScalpDemoExplorationAction(0, .08, .49, .45), -1);
  assert.equal(selectFastScalpDemoExplorationAction(0, .30, .29, .45), 0);
  assert.equal(selectFastScalpDemoExplorationAction(-1, .70, .20, .45), -1);
});

test('MT5 execution comment stays short, ASCII and keeps the exit-manager prefix', () => {
  const comment = mt5ExecutionComment('fast_scalp', 'fscalp_9064c554-be57-4b65-9a40-e0db44eae0a6');
  assert.equal(comment, 'fs-e0db44eae0a6');
  assert.ok(comment.startsWith('fs-'));
  assert.ok(comment.length <= 16);
  assert.match(comment, /^[a-zA-Z0-9-]+$/);
});

test('Unified Candidate MT5 comment is identifiable in terminal History', () => {
  const comment = mt5ExecutionComment('unified_candidate', 'exec_v1_0123456789abcdef0123456789abcdef');
  assert.equal(comment, 'u5-456789abcdef');
  assert.ok(comment.length <= 16);
  assert.match(comment, /^[a-zA-Z0-9-]+$/);
});

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  unifiedContextQueryLimit,
  unifiedEffectiveHistoryBars,
  unifiedHistoryWindowOffsets,
  unifiedNonOverlappingHistoryWindowOffsets,
  unifiedTemporalWindowTargets,
  unifiedUniformSamplingStride
} from '../src/research/research.module';

test('bounded unified sampling spans history without exceeding the worker row budget', () => {
  const candidateRows = 18_670;
  const targetRows = 1_250;
  const stride = unifiedUniformSamplingStride(candidateRows, targetRows);

  assert.equal(stride, 15);
  assert.ok(Math.ceil(candidateRows / stride) <= targetRows);
  assert.equal(unifiedUniformSamplingStride(800, targetRows), 1);
});

test('historical windows span the configured backfill without overlapping memory-heavy loads', () => {
  const offsets = unifiedHistoryWindowOffsets(20_000, 428, 4);
  assert.deepEqual(offsets, [0, 6_524, 13_048, 19_572]);
  assert.equal(unifiedHistoryWindowOffsets(300, 500, 4).length, 1);
});

test('historical windows use the deepest bars actually stored while backfill grows', () => {
  assert.equal(unifiedEffectiveHistoryBars(500_000, 113_972), 113_972);
  assert.equal(unifiedEffectiveHistoryBars(500_000, 9_168), 9_168);
  assert.equal(unifiedEffectiveHistoryBars(100_000, 500_000), 100_000);
  assert.equal(unifiedEffectiveHistoryBars(500_000, 0), 1);
});

test('shallow symbol history never creates overlapping replay windows', () => {
  const sizes = [4_590, ...Array.from({ length: 15 }, () => 785)];
  const offsets = unifiedNonOverlappingHistoryWindowOffsets(12_497, sizes);

  assert.equal(offsets.length, 11);
  assert.equal(offsets[0], 0);
  assert.equal(offsets.at(-1)! + sizes[offsets.length - 1]!, 12_497);
  for (let index = 1; index < offsets.length; index += 1) {
    assert.ok(
      offsets[index]! >= offsets[index - 1]! + sizes[index - 1]!,
      `windows ${index - 1} and ${index} must not overlap`
    );
  }
});

test('deep history retains every configured replay window and spans its range', () => {
  const sizes = [4_590, ...Array.from({ length: 15 }, () => 785)];
  const offsets = unifiedNonOverlappingHistoryWindowOffsets(500_000, sizes);

  assert.equal(offsets.length, 16);
  assert.equal(offsets[0], 0);
  assert.equal(offsets.at(-1)! + sizes.at(-1)!, 500_000);
});

test('temporal budget gives the current regime a bounded share and preserves historical replay', () => {
  const targets = unifiedTemporalWindowTargets(2_400, 16, .30);
  assert.equal(targets.length, 16);
  assert.equal(targets.reduce((sum, value) => sum + value, 0), 2_400);
  assert.equal(targets[0], 720);
  assert.ok(targets.slice(1).every((value) => value >= 112 && value <= 112));
  assert.ok(targets[0]! < 2_400 * .5 + 1);
  assert.deepEqual(unifiedTemporalWindowTargets(25, 1, .30), [25]);
  assert.equal(
    unifiedTemporalWindowTargets(1_000, 10, .95)[0],
    500,
    'recent replay share must stay capped even under a bad configuration'
  );
});

test('higher-timeframe context is bounded per sampled window', () => {
  const start = Date.parse('2026-07-01T00:00:00.000Z');
  const end = start + 5_000 * 60_000;

  assert.equal(unifiedContextQueryLimit('M5', start, end), 1_098);
  assert.equal(unifiedContextQueryLimit('M15', start, end), 432);
  assert.equal(unifiedContextQueryLimit('D1', start, end), 102);
  assert.equal(unifiedContextQueryLimit('H1', Number.NaN, end), 98);
  assert.ok(unifiedContextQueryLimit('M5', start, start + 100_000_000_000) <= 6_000);
});

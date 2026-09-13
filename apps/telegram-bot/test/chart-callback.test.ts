import assert from 'node:assert/strict';
import test from 'node:test';
import { dispatchChartCallback } from '../src/chart-callback';

test('every advertised paper chart callback reaches the paper renderer', async () => {
  const calls: string[] = [];
  for (const kind of ['performance', 'equity', 'outcomes', 'risk', 'exit'] as const) {
    const result = await dispatchChartCallback(kind, {
      paper: (value) => {
        calls.push(value);
        return `paper:${value}`;
      },
      operational: () => 'operational',
      learning: () => 'learning'
    });
    assert.equal(result, `paper:${kind}`);
  }
  assert.deepEqual(calls, ['performance', 'equity', 'outcomes', 'risk', 'exit']);
});

test('ops callback reaches only the operational renderer', async () => {
  let paperCalls = 0;
  let operationalCalls = 0;
  const result = await dispatchChartCallback('ops', {
    paper: () => {
      paperCalls += 1;
      return 'paper';
    },
    operational: () => {
      operationalCalls += 1;
      return 'operational';
    },
    learning: () => 'learning'
  });
  assert.equal(result, 'operational');
  assert.equal(paperCalls, 0);
  assert.equal(operationalCalls, 1);
});

test('learning callback reaches only the raw-feature learning renderer', async () => {
  let learningCalls = 0;
  const result = await dispatchChartCallback('learning', {
    paper: () => 'paper',
    operational: () => 'operational',
    learning: () => {
      learningCalls += 1;
      return 'learning';
    }
  });
  assert.equal(result, 'learning');
  assert.equal(learningCalls, 1);
});

test('unknown chart callback fails closed instead of showing unrelated data', async () => {
  await assert.rejects(
    dispatchChartCallback('made-up', {
      paper: () => 'paper',
      operational: () => 'operational',
      learning: () => 'learning'
    }),
    /UNKNOWN_TELEGRAM_CHART_CALLBACK/
  );
});

import assert from 'node:assert/strict';
import test from 'node:test';
import { createCoalescedAsyncTask } from '../src/coalesced-task';

test('coalesced task shares one in-flight poll and starts a new poll after settlement', async () => {
  let calls = 0;
  let release: (() => void) | undefined;
  const task = createCoalescedAsyncTask(async () => {
    calls += 1;
    if (calls === 1) {
      await new Promise<void>((resolve) => { release = resolve; });
    }
    return calls;
  });
  const first = task();
  const second = task();
  assert.equal(first, second);
  await Promise.resolve();
  assert.equal(calls, 1);
  release?.();
  assert.equal(await first, 1);
  assert.equal(await task(), 2);
  assert.equal(calls, 2);
});

test('coalesced task propagates errors and permits a later retry', async () => {
  let calls = 0;
  const task = createCoalescedAsyncTask(async () => {
    calls += 1;
    if (calls === 1) throw new Error('API_TIMEOUT');
    return 'ok';
  });
  await assert.rejects(task(), /API_TIMEOUT/);
  assert.equal(await task(), 'ok');
});

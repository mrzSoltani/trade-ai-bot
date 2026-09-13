import assert from 'node:assert/strict';
import test from 'node:test';
import {
  yieldUnifiedDatasetConstructionRow
} from '../src/research/research.module';

test('unified dataset construction yields to timer and heartbeat I/O every row', async () => {
  let heartbeatDispatched = false;
  const heartbeat = new Promise<void>((resolve) => {
    setImmediate(() => {
      heartbeatDispatched = true;
      resolve();
    }, 0);
  });

  for (let row = 0; row < 32; row += 1) {
    await yieldUnifiedDatasetConstructionRow();
    if (row === 0) {
      assert.equal(
        heartbeatDispatched,
        true,
        'the first CPU-heavy row must not retain the event loop ahead of heartbeat I/O'
      );
    }
  }
  await heartbeat;
});

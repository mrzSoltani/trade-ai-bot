import assert from 'node:assert/strict';
import test from 'node:test';
import {
  JsonChildProcessError,
  runJsonChildProcess
} from '../src/json-child-process';

test('JSON child process exchanges one complete request and response', async () => {
  const result = await runJsonChildProcess({
    command: process.execPath,
    args: [
      '-e',
      [
        "let raw = '';",
        "process.stdin.setEncoding('utf8');",
        "process.stdin.on('data', (chunk) => { raw += chunk; });",
        "process.stdin.on('end', () => process.stdout.write(JSON.stringify(JSON.parse(raw))));"
      ].join('')
    ],
    payload: { horizon: 5, symbol: 'XAUUSD' },
    timeoutMs: 30_000
  });

  assert.equal(result.timedOut, false);
  assert.equal(result.code, 0);
  assert.deepEqual(JSON.parse(result.stdout), { horizon: 5, symbol: 'XAUUSD' });
});

test('early child stdin close/write EOF is contained by the owning promise', async () => {
  const startedAt = Date.now();
  await assert.rejects(
    runJsonChildProcess({
      command: process.execPath,
      args: [
        '-e',
        "process.stdin.destroy(); setTimeout(() => process.exit(23), 500);"
      ],
      // Keep the pipe under backpressure so the deliberately closed read end
      // deterministically emits EPIPE/EOF on the parent stdin Socket.
      payload: { body: 'x'.repeat(8 * 1024 * 1024) },
      timeoutMs: 30_000
    }),
    (error: unknown) => {
      assert.ok(error instanceof JsonChildProcessError);
      assert.equal(error.phase, 'stdin');
      assert.match(error.message, /^JSON_CHILD_PROCESS_STDIN_(?:EPIPE|EOF|UNKNOWN)$/);
      return true;
    }
  );
  assert.ok(Date.now() - startedAt < 25_000);
});

test('missing child executable rejects once and cannot hang without close', async () => {
  const startedAt = Date.now();
  await assert.rejects(
    runJsonChildProcess({
      command: `worker-child-that-does-not-exist-${process.pid}.exe`,
      args: [],
      payload: {},
      timeoutMs: 5_000
    }),
    (error: unknown) => {
      assert.ok(error instanceof JsonChildProcessError);
      assert.equal(error.phase, 'spawn');
      return true;
    }
  );
  assert.ok(Date.now() - startedAt < 3_000);
});

test('timeout terminates the child before returning control to the owner', async () => {
  const startedAt = Date.now();
  const result = await runJsonChildProcess({
    command: process.execPath,
    args: [
      '-e',
      "process.stdin.resume(); process.stdin.on('end', () => setInterval(() => {}, 1000));"
    ],
    payload: { wait: true },
    timeoutMs: 100
  });

  const elapsed = Date.now() - startedAt;
  assert.equal(result.timedOut, true);
  assert.ok(elapsed >= 75);
  assert.ok(elapsed < 3_000);
  assert.ok(result.code !== 0 || result.signal !== null);
});

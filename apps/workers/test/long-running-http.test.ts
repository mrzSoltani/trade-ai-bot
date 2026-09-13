import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import test from 'node:test';
import { postLongRunningJson } from '../src/long-running-http';

test('long-running JSON client waits for one terminal response', async () => {
  let requests = 0;
  const server = createServer((request, response) => {
    requests += 1;
    const chunks: Buffer[] = [];
    request.on('data', (chunk: Buffer) => chunks.push(chunk));
    request.on('end', () => {
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
        horizon: number;
      };
      setTimeout(() => {
        response.writeHead(200, { 'content-type': 'application/json' });
        response.end(JSON.stringify({ status: 'rejected', ...body }));
      }, 40);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  try {
    const address = server.address();
    assert.ok(address && typeof address === 'object');
    const result = await postLongRunningJson<{
      status: string;
      horizon: number;
    }>(
      `http://127.0.0.1:${address.port}/train`,
      { horizon: 30 },
      5_000
    );
    assert.equal(result.statusCode, 200);
    assert.deepEqual(result.body, { status: 'rejected', horizon: 30 });
    assert.equal(requests, 1);
  } finally {
    await new Promise<void>((resolve, reject) =>
      server.close((error) => error ? reject(error) : resolve()));
  }
});

test('long-running JSON client contains peer reset while request body is writing', async () => {
  const server = createServer((request) => {
    // Reproduce the Windows write EOF/connection-reset family: accept the
    // headers, then close the peer before the large request body is consumed.
    request.socket.destroy();
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  try {
    const address = server.address();
    assert.ok(address && typeof address === 'object');
    const startedAt = Date.now();
    await assert.rejects(
      postLongRunningJson(
        `http://127.0.0.1:${address.port}/train`,
        { body: 'x'.repeat(8 * 1024 * 1024) },
        5_000
      ),
      (error: unknown) => error instanceof Error
    );
    assert.ok(Date.now() - startedAt < 4_000);
  } finally {
    await new Promise<void>((resolve, reject) =>
      server.close((error) => error ? reject(error) : resolve()));
  }
});

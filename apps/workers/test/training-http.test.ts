import assert from 'node:assert/strict';
import { createServer, type Server } from 'node:http';
import test from 'node:test';
import { getLongRunningJson } from '../src/long-running-http';
import { normalizeNewsLanguageTrainingForce } from '../src/news-language-training';
import {
  isRetryableTrainingTransportError,
  isTrainingDeferredError,
  postModelTrainingJson,
  trainingErrorDetail,
  TrainingDeferredError
} from '../src/training-http';

const listen = async (server: Server): Promise<number> => {
  await new Promise<void>((resolve) =>
    server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  assert.ok(address && typeof address === 'object');
  return address.port;
};

const close = async (server: Server): Promise<void> => {
  await new Promise<void>((resolve, reject) =>
    server.close((error) => error ? reject(error) : resolve()));
};

test('long-running GET waits for delayed response headers and forwards auth', async () => {
  let secret = '';
  const server = createServer((request, response) => {
    secret = String(request.headers['x-internal-secret'] ?? '');
    setTimeout(() => {
      response.setHeader('content-type', 'application/json');
      response.end(JSON.stringify({ success: true, rows: [1, 2, 3] }));
    }, 150);
  });
  const port = await listen(server);
  try {
    const response = await getLongRunningJson<{
      success: boolean;
      rows: number[];
    }>(`http://127.0.0.1:${port}/large-dataset`, {
      timeoutMs: 1_000,
      headers: { 'x-internal-secret': 'secret-value' }
    });
    assert.equal(response.statusCode, 200);
    assert.deepEqual(response.body.rows, [1, 2, 3]);
    assert.equal(secret, 'secret-value');
  } finally {
    await close(server);
  }
});

test('structured FastAPI validation details remain actionable text', () => {
  const detail = trainingErrorDetail({
    detail: [{
      type: 'bool_type',
      loc: ['body', 'force'],
      msg: 'Input should be a valid boolean'
    }]
  });
  assert.doesNotMatch(detail, /\[object Object\]/);
  assert.match(detail, /bool_type/);
  assert.match(detail, /force/);
});

test('abrupt long-running HTTP socket and response closure remains retryable', () => {
  for (const code of [
    'LONG_HTTP_SOCKET_ERROR',
    'LONG_HTTP_REQUEST_CLOSED_EARLY',
    'LONG_HTTP_RESPONSE_ABORTED',
    'LONG_HTTP_RESPONSE_CLOSED_EARLY'
  ]) {
    assert.equal(
      isRetryableTrainingTransportError(Object.assign(new Error(code), { code })),
      true,
      code
    );
  }
});

test('news-language force accepts only an explicit boolean true', () => {
  assert.equal(normalizeNewsLanguageTrainingForce(true), true);
  assert.equal(normalizeNewsLanguageTrainingForce(false), false);
  assert.equal(normalizeNewsLanguageTrainingForce(undefined), false);
  assert.equal(normalizeNewsLanguageTrainingForce({ taskName: 'scheduler' }), false);
});

test('model-training client defers before POST when the shared lock is busy', async () => {
  let trainRequests = 0;
  const server = createServer((request, response) => {
    response.setHeader('content-type', 'application/json');
    if (request.url === '/health') {
      response.end(JSON.stringify({ trainingBusy: true }));
      return;
    }
    trainRequests += 1;
    response.end(JSON.stringify({ status: 'trained' }));
  });
  const port = await listen(server);
  try {
    await assert.rejects(
      postModelTrainingJson(
        `http://127.0.0.1:${port}/train`,
        { run_id: 'stable-run' },
        {
          timeoutMs: 1_000,
          idempotent: true,
          waitForBusy: false
        }
      ),
      (error: unknown) => {
        assert.equal(isTrainingDeferredError(error), true);
        assert.match(
          (error as Error).message,
          /TRAINING_ALREADY_RUNNING/
        );
        return true;
      }
    );
    assert.equal(trainRequests, 0);
  } finally {
    await close(server);
  }
});

test('model-training client turns a raced 409 into deferred scheduling state', async () => {
  let trainRequests = 0;
  const server = createServer((request, response) => {
    response.setHeader('content-type', 'application/json');
    if (request.url === '/health') {
      response.end(JSON.stringify({ trainingBusy: false }));
      return;
    }
    trainRequests += 1;
    response.writeHead(409);
    response.end(JSON.stringify({ detail: 'TRAINING_ALREADY_RUNNING' }));
  });
  const port = await listen(server);
  try {
    await assert.rejects(
      postModelTrainingJson(
        `http://127.0.0.1:${port}/train`,
        { run_id: 'stable-run' },
        {
          timeoutMs: 1_000,
          idempotent: true,
          waitForBusy: false
        }
      ),
      TrainingDeferredError
    );
    assert.equal(trainRequests, 1);
  } finally {
    await close(server);
  }
});

test('idempotent model fit recovers its terminal result after a lost socket', async () => {
  let trainRequests = 0;
  let busy = false;
  const server = createServer((request, response) => {
    response.setHeader('content-type', 'application/json');
    if (request.url === '/health') {
      response.end(JSON.stringify({ trainingBusy: busy }));
      return;
    }
    trainRequests += 1;
    if (trainRequests === 1) {
      busy = true;
      setTimeout(() => { busy = false; }, 20);
      request.socket.destroy();
      return;
    }
    response.end(JSON.stringify({
      run_id: 'stable-run',
      status: 'rejected'
    }));
  });
  const port = await listen(server);
  try {
    const result = await postModelTrainingJson<{
      run_id: string;
      status: string;
    }>(
      `http://127.0.0.1:${port}/train`,
      { run_id: 'stable-run' },
      {
        timeoutMs: 1_000,
        idempotent: true,
        transportRetries: 1,
        waitForBusy: false,
        busyWaitMs: 1_000,
        busyPollMs: 10
      }
    );
    assert.equal(result.statusCode, 200);
    assert.deepEqual(result.body, {
      run_id: 'stable-run',
      status: 'rejected'
    });
    assert.equal(trainRequests, 2);
  } finally {
    await close(server);
  }
});

test('memory admission guard is deferred rather than reported as fit failure', async () => {
  const server = createServer((request, response) => {
    response.setHeader('content-type', 'application/json');
    if (request.url === '/health') {
      response.end(JSON.stringify({ trainingBusy: false }));
      return;
    }
    response.writeHead(503);
    response.end(JSON.stringify({
      detail: 'TRAINING_RESOURCE_GUARD:AVAILABLE_MEMORY_700MB_BELOW_768MB'
    }));
  });
  const port = await listen(server);
  try {
    await assert.rejects(
      postModelTrainingJson(
        `http://127.0.0.1:${port}/train`,
        { run_id: 'stable-run' },
        {
          timeoutMs: 1_000,
          idempotent: true
        }
      ),
      (error: unknown) => {
        assert.equal(isTrainingDeferredError(error), true);
        assert.match((error as Error).message, /TRAINING_RESOURCE_GUARD/);
        return true;
      }
    );
  } finally {
    await close(server);
  }
});

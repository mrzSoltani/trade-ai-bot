import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTrainingLifecycle,
  publishTrainingNotification,
  safeTrainingDetail,
  trainingNotificationKey
} from '../src/training-notifications';

test('training lifecycle keys remain stable for retries and differ by stage', () => {
  const lifecycle = createTrainingLifecycle(
    'unified_training',
    new Date('2026-07-25T12:00:00.000Z'),
    'fixed-nonce'
  );
  assert.equal(
    trainingNotificationKey(lifecycle, 'started'),
    trainingNotificationKey(lifecycle, 'started')
  );
  assert.notEqual(
    trainingNotificationKey(lifecycle, 'started'),
    trainingNotificationKey(lifecycle, 'completed')
  );
});

test('Stage-A opportunity training has its own notification identity', () => {
  const lifecycle = createTrainingLifecycle(
    'impulse_precursor_training',
    new Date('2026-08-07T01:00:00.000Z'),
    'stage-a'
  );
  assert.equal(lifecycle.source, 'impulse_precursor_training');
  assert.match(
    trainingNotificationKey(lifecycle, 'started'),
    /^impulse_precursor_training:/
  );
  assert.doesNotMatch(
    trainingNotificationKey(lifecycle, 'started'),
    /^unified_training:/
  );
});

test('publishing a retry reuses the same API idempotency key', async () => {
  const requests: Array<Record<string, unknown>> = [];
  const fakeFetch = async (_input: string | URL | Request, init?: RequestInit): Promise<Pick<Response, 'ok' | 'status'>> => {
    requests.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
    return { ok: true, status: 201 };
  };
  const lifecycle = createTrainingLifecycle('rl_training', new Date('2026-07-25T12:00:00.000Z'), 'fixed-nonce');

  assert.equal(await publishTrainingNotification(lifecycle, 'rejected', { samples: 10 }, fakeFetch), true);
  assert.equal(await publishTrainingNotification(lifecycle, 'rejected', { samples: 10 }, fakeFetch), true);
  assert.equal(requests.length, 2);
  assert.equal(requests[0].eventKey, requests[1].eventKey);
});

test('training error detail is bounded and does not expose a credential', () => {
  const detail = safeTrainingDetail('RL failed token=top-secret');
  assert.equal(detail.includes('top-secret'), false);
  assert.match(detail, /\[REDACTED\]/);
});

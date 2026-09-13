import assert from 'node:assert/strict';
import test from 'node:test';
import { OperationalNotificationSchema } from '../src/database/schemas';
import { operationalNotificationRecord, sanitizeOperationalPayload, upsertOperationalNotification } from '../src/reports/operational-notification';

test('operational notification has a unique idempotency key', () => {
  const eventIndex = OperationalNotificationSchema.indexes().find(([keys]) => keys.eventKey === 1);
  assert.ok(eventIndex);
  assert.equal(eventIndex[1].unique, true);
  const source = OperationalNotificationSchema.path('source') as { enumValues?: string[] };
  assert.ok(source.enumValues?.includes('news_language_training'));
  assert.ok(source.enumValues?.includes('impulse_precursor_training'));
});

test('operational notification payload redacts credentials and non-finite values', () => {
  const payload = sanitizeOperationalPayload({
    status: 'failed',
    password: 'do-not-store',
    nested: { apiKey: 'do-not-store', detail: 'Bearer private-token', metric: Number.NaN }
  });

  assert.equal(payload.password, '[REDACTED]');
  assert.deepEqual(payload.nested, {
    apiKey: '[REDACTED]',
    detail: 'Bearer [REDACTED]',
    metric: null
  });
});

test('operational event record preserves the deterministic key and valid clock', () => {
  const record = operationalNotificationRecord({
    eventKey: 'rl_training:run-1:completed',
    source: 'rl_training',
    stage: 'completed',
    runId: 'run-1',
    occurredAt: '2026-07-25T12:00:00.000Z',
    payload: { samples: 14_872 }
  });

  assert.equal(record.eventKey, 'rl_training:run-1:completed');
  assert.equal((record.occurredAt as Date).toISOString(), '2026-07-25T12:00:00.000Z');
});

test('operational notification upsert creates one record across retries and restarts', async () => {
  const stored = new Map<string, Record<string, unknown>>();
  const store = {
    async updateOne(
      filter: Record<string, unknown>,
      update: Record<string, any>
    ): Promise<{ upsertedCount: number }> {
      const key = String(filter.eventKey);
      if (stored.has(key)) return { upsertedCount: 0 };
      stored.set(key, update.$setOnInsert as Record<string, unknown>);
      return { upsertedCount: 1 };
    }
  };
  const input = {
    eventKey: 'unified_training:run-1:started',
    source: 'unified_training' as const,
    stage: 'started' as const,
    runId: 'run-1',
    occurredAt: '2026-07-25T12:00:00.000Z',
    payload: { horizonsMinutes: [5, 15, 30] }
  };

  assert.deepEqual(await upsertOperationalNotification(store, input), { eventKey: input.eventKey, created: true });
  assert.deepEqual(await upsertOperationalNotification(store, input), { eventKey: input.eventKey, created: false });
  assert.equal(stored.size, 1);
});

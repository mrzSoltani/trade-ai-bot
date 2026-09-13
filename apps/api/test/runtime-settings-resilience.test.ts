import test from 'node:test';
import assert from 'node:assert/strict';
import { RuntimeSettingsService } from '../src/settings/runtime-settings.service';

test('background runtime-settings sync absorbs a temporary MongoDB outage', async () => {
  const unavailableQuery = {
    lean: async () => {
      throw new Error('connect ECONNREFUSED 127.0.0.1:27017');
    }
  };
  const settings = {
    find: () => unavailableQuery,
    findOne: () => unavailableQuery
  };
  const config = {
    get: <T>(_key: string, fallback?: T): T | undefined => fallback,
    getOrThrow: () => 'test-secret'
  };
  const service = new RuntimeSettingsService(
    settings as never,
    {} as never,
    config as never
  );

  await assert.doesNotReject(service.syncTradingEngine());
  assert.equal(
    (service as unknown as {
      engineStatus: { status: string; error: string | null };
    }).engineStatus.status,
    'error'
  );
});

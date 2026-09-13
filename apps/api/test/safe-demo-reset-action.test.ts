import assert from 'node:assert/strict';
import test from 'node:test';
import { RuntimeSettingsService } from '../src/settings/runtime-settings.service';

function serviceFor(mode: string, live: boolean) {
  const created: Array<Record<string, unknown>> = [];
  const updates: Array<Record<string, unknown>> = [];
  const settings = {
    findOne: () => ({
      sort: () => ({ lean: async () => null })
    }),
    create: async (value: Record<string, unknown>) => {
      created.push(value);
      return value;
    },
    updateOne: async (_filter: Record<string, unknown>, update: Record<string, unknown>) => {
      updates.push(update);
      return { modifiedCount: 1 };
    }
  };
  const config = {
    get: (key: string, fallback?: unknown) => key === 'TRADING_MODE'
      ? mode
      : key === 'LIVE_TRADING_ENABLED'
        ? live
        : fallback,
    getOrThrow: () => 'test-secret'
  };
  return {
    service: new RuntimeSettingsService(settings as never, {} as never, config as never),
    created,
    updates
  };
}

test('API refuses a safe Demo reset action if Live is enabled', async () => {
  const { service, created } = serviceFor('demo', true);
  await assert.rejects(
    service.requestAction({
      action: 'demo_session_reset',
      actor: 'test',
      channel: 'internal'
    }),
    /SAFE_DEMO_RESET_REQUIRES_DEMO_MODE_AND_LIVE_DISABLED/
  );
  assert.equal(created.length, 0);
});

test('API queues and audits the bounded safe Demo reset result', async () => {
  const { service, created, updates } = serviceFor('demo', false);
  const action = await service.requestAction({
    action: 'demo_session_reset',
    actor: 'telegram:42',
    channel: 'telegram',
    reason: 'operator requested retry'
  });
  assert.equal(action.action, 'demo_session_reset');
  assert.equal(action.status, 'pending');
  assert.equal(created.length, 1);

  await service.completeAction(
    String(action.id),
    'completed',
    'DEMO_SESSION_RESET_COMPLETED_GUARDS_PRESERVED',
    {
      contractVersion: 'safe-demo-reset-v2',
      effectiveTradesTodayReset: true,
      effectiveTradesTodayAfterReset: 0,
      effectiveConsecutiveLossesReset: true,
      effectiveConsecutiveLossesAfterReset: 0,
      rawBrokerHistoryPreserved: true,
      drawdownEvidencePreserved: true,
      dailyDrawdownReset: false,
      totalDrawdownReset: false,
      sessionEpoch: {
        epochId: 'demo_epoch_test',
        startedAt: '2026-08-03T16:00:00.000Z',
        chainValid: true,
        persisted: true
      }
    }
  );
  const set = (updates[0] as { $set?: Record<string, unknown> }).$set ?? {};
  assert.deepEqual(set['value.result'], {
    contractVersion: 'safe-demo-reset-v2',
    effectiveTradesTodayReset: true,
    effectiveTradesTodayAfterReset: 0,
    effectiveConsecutiveLossesReset: true,
    effectiveConsecutiveLossesAfterReset: 0,
    rawBrokerHistoryPreserved: true,
    drawdownEvidencePreserved: true,
    dailyDrawdownReset: false,
    totalDrawdownReset: false,
    sessionEpoch: {
      epochId: 'demo_epoch_test',
      startedAt: '2026-08-03T16:00:00.000Z',
      chainValid: true,
      persisted: true
    }
  });
});

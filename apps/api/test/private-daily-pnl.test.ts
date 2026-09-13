import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import {
  nextBrokerAccountDay,
  normalizeBrokerDailyPnl,
  privateDailyDeliverySettingKey,
  privateDailyReportId
} from '../src/reports/private-daily-pnl';
import { ReportsController, ReportsService } from '../src/reports/reports.module';

const literalEnginePayload = JSON.parse(readFileSync(
  new URL('../../telegram-bot/test/fixtures/mt5-account-daily-pnl.json', import.meta.url),
  'utf8'
)) as Record<string, any>;

function reportFor(day: string, accountKey = 'b2b3091a54533dac3c23afef'): Record<string, any> {
  const report = structuredClone(literalEnginePayload);
  const start = new Date(`${day}T00:00:00.000Z`);
  const end = new Date(start.getTime() + 24 * 60 * 60 * 1_000);
  report.account.accountKey = accountKey;
  report.accountDay.key = day;
  report.accountDay.startUtc = start.toISOString();
  report.accountDay.endUtcExclusive = end.toISOString();
  report.accountDay.durationHours = 24;
  return report;
}

type Stored = { key: string; value: Record<string, unknown> };

class FakeSettings {
  readonly docs = new Map<string, Stored>();

  seed(value: Record<string, unknown>): void {
    const reportId = String(value.reportId);
    this.docs.set(privateDailyDeliverySettingKey(reportId)!, {
      key: privateDailyDeliverySettingKey(reportId)!,
      value
    });
  }

  findOne(filter: Record<string, unknown>) {
    const resolve = (): Stored | null => {
      if (typeof filter.key === 'string') return this.docs.get(filter.key) ?? null;
      const values = [...this.docs.values()].filter((item) => (
        item.value.schemaVersion === filter['value.schemaVersion']
        && item.value.destination === filter['value.destination']
        && item.value.accountKey === filter['value.accountKey']
      ));
      return values.sort((left, right) => String(right.value.accountDayKey).localeCompare(String(left.value.accountDayKey)))[0] ?? null;
    };
    return {
      lean: async () => resolve(),
      sort: () => ({ lean: async () => resolve() })
    };
  }

  async updateOne(
    filter: { key: string },
    update: { $setOnInsert: Stored },
    options: { upsert?: boolean }
  ): Promise<{ upsertedCount: number }> {
    if (!this.docs.has(filter.key) && options.upsert) {
      this.docs.set(filter.key, structuredClone(update.$setOnInsert));
      return { upsertedCount: 1 };
    }
    return { upsertedCount: 0 };
  }
}

function marker(accountKey: string, accountDayKey: string, messageId: number): Record<string, unknown> {
  const reportId = privateDailyReportId(accountKey, accountDayKey);
  return {
    schemaVersion: 'telegram-private-daily-pnl-delivery-v1',
    destination: 'telegram_admin_private',
    accountKey,
    accountDayKey,
    reportId,
    messageId,
    deliveredAt: '2026-08-11T00:00:00.000Z'
  };
}

function service(settings: FakeSettings): ReportsService {
  const unused = {} as never;
  const config = {
    get: (key: string, fallback?: unknown) => ({
      TRADING_ENGINE_URL: 'http://engine.test',
      API_INTERNAL_SECRET: 'internal-secret'
    } as Record<string, unknown>)[key] ?? fallback
  };
  return new ReportsService(
    unused, unused, unused, unused, unused, unused, unused,
    unused, unused, unused, unused, unused, unused,
    settings as never,
    config as never,
    unused,
    undefined
  );
}

test('MT5 daily helper accepts the literal engine payload and derives strict identities', () => {
  const normalized = normalizeBrokerDailyPnl(literalEnginePayload);
  assert.equal(normalized.available, true);
  assert.equal(nextBrokerAccountDay('2026-02-28'), '2026-03-01');
  assert.equal(nextBrokerAccountDay('2026-02-30'), null);
  const reportId = privateDailyReportId('b2b3091a54533dac3c23afef', '2026-03-08');
  assert.match(reportId, /^[a-f0-9]{64}$/);
  assert.equal(privateDailyDeliverySettingKey('../bad'), null);
});

test('first enable offers only latest broker day and delivery marker is atomic and idempotent', async (context) => {
  const settings = new FakeSettings();
  const originalFetch = globalThis.fetch;
  context.after(() => { globalThis.fetch = originalFetch; });
  globalThis.fetch = async (input, init) => {
    assert.equal(String(input), 'http://engine.test/account/daily-pnl');
    assert.equal((init?.headers as Record<string, string>)['x-execution-secret'], 'internal-secret');
    return new Response(JSON.stringify(reportFor('2026-08-10')), { status: 200 });
  };
  const reports = service(settings);
  const expected = privateDailyReportId('b2b3091a54533dac3c23afef', '2026-08-10');
  const pending = await reports.privateDailyPnlPending();
  assert.equal(pending.reportId, expected);
  assert.equal((pending.delivery as Record<string, unknown>).delivered, false);
  assert.deepEqual(await reports.markPrivateDailyPnlDelivered(expected, 77), { updated: true, idempotent: false });
  assert.deepEqual(await reports.markPrivateDailyPnlDelivered(expected, 77), { updated: true, idempotent: true });
  assert.deepEqual(await reports.markPrivateDailyPnlDelivered(expected, 78), {
    updated: false,
    reason: 'PRIVATE_DAILY_PNL_ALREADY_DELIVERED'
  });
  assert.equal(settings.docs.size, 1);
});

test('three-day outage catches up one day per poll and never crosses account identity', async (context) => {
  const accountKey = 'b2b3091a54533dac3c23afef';
  const settings = new FakeSettings();
  settings.seed(marker(accountKey, '2026-08-07', 70));
  settings.seed(marker('aaaaaaaaaaaaaaaaaaaaaaaa', '2026-08-09', 90));
  const requested: string[] = [];
  const originalFetch = globalThis.fetch;
  context.after(() => { globalThis.fetch = originalFetch; });
  globalThis.fetch = async (input) => {
    const url = String(input);
    requested.push(url);
    const day = new URL(url).searchParams.get('account_day');
    return new Response(JSON.stringify(reportFor(day ?? '2026-08-10', accountKey)), { status: 200 });
  };
  const reports = service(settings);
  const first = await reports.privateDailyPnlPending();
  assert.equal((first.report as Record<string, any>).accountDay.key, '2026-08-08');
  assert.ok(requested.some((url) => url.endsWith('?account_day=2026-08-08')));
  const firstId = String(first.reportId);
  assert.equal((await reports.markPrivateDailyPnlDelivered(firstId, 71)).updated, true);
  const second = await reports.privateDailyPnlPending();
  assert.equal((second.report as Record<string, any>).accountDay.key, '2026-08-09');
  assert.ok(requested.some((url) => url.endsWith('?account_day=2026-08-09')));
});

test('controller protects both private daily endpoints with the internal secret', () => {
  const reports = {
    privateDailyPnlPending: async () => ({ available: false }),
    markPrivateDailyPnlDelivered: async () => ({ updated: true })
  };
  const config = { getOrThrow: () => 'internal-secret' };
  const controller = new ReportsController(reports as never, config as never);
  assert.throws(() => controller.privateDailyPnlPending(undefined), /INTERNAL_SECRET_REQUIRED/);
  assert.throws(() => controller.privateDailyPnlDelivered('a'.repeat(64), { messageId: 1 }, 'wrong'), /INTERNAL_SECRET_REQUIRED/);
  assert.doesNotThrow(() => controller.privateDailyPnlPending('internal-secret'));
});

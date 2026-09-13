import assert from 'node:assert/strict';
import test from 'node:test';
import {
  collectNews,
  gdeltBackoffDelayMs,
  newsSourceSkipReason,
  parseRetryAfterMs
} from '../src/news-collector';
import { classifyForexFactoryError } from '../src/forex-factory-calendar';

test('empty and disabled RSS configurations are explicit skips', () => {
  assert.equal(newsSourceSkipReason(false, 'https://example.test/feed.xml'), 'SOURCE_DISABLED');
  assert.equal(newsSourceSkipReason(true, ''), 'SOURCE_NOT_CONFIGURED');
  assert.equal(newsSourceSkipReason(true, '   '), 'SOURCE_NOT_CONFIGURED');
  assert.equal(newsSourceSkipReason(true, 'https://example.test/feed.xml'), undefined);
});

test('Retry-After and exponential GDELT backoff are bounded and deterministic', () => {
  const now = Date.parse('2026-08-01T00:00:00.000Z');
  assert.equal(parseRetryAfterMs('120', now), 120_000);
  assert.equal(parseRetryAfterMs('Sat, 01 Aug 2026 00:03:00 GMT', now), 180_000);
  assert.equal(parseRetryAfterMs('invalid', now), null);
  assert.equal(gdeltBackoffDelayMs(1, null, 300_000, 3_600_000, () => 0), 300_000);
  assert.equal(gdeltBackoffDelayMs(3, null, 300_000, 3_600_000, () => 0), 1_200_000);
  assert.equal(gdeltBackoffDelayMs(20, null, 300_000, 3_600_000, () => 0), 3_600_000);
  assert.equal(gdeltBackoffDelayMs(1, 7_200_000, 300_000, 3_600_000, () => 0), 7_200_000);
});

test('a GDELT 429 opens the backoff gate and the next cycle does not hit the provider', async () => {
  const keys = [
    'GDELT_ENABLED',
    'GDELT_BACKOFF_BASE_SECONDS',
    'GDELT_BACKOFF_MAX_SECONDS',
    'FED_RSS_ENABLED',
    'BOE_RSS_ENABLED',
    'ECB_RSS_ENABLED',
    'AI_NEWS_ANALYSIS_ENABLED',
    'WEB_SCRAPING_ENABLED'
  ] as const;
  const previous = Object.fromEntries(keys.map((key) => [key, process.env[key]]));
  const originalFetch = globalThis.fetch;
  let calls = 0;
  try {
    Object.assign(process.env, {
      GDELT_ENABLED: 'true',
      GDELT_BACKOFF_BASE_SECONDS: '300',
      GDELT_BACKOFF_MAX_SECONDS: '3600',
      FED_RSS_ENABLED: 'false',
      BOE_RSS_ENABLED: 'false',
      ECB_RSS_ENABLED: 'false',
      AI_NEWS_ANALYSIS_ENABLED: 'false',
      WEB_SCRAPING_ENABLED: 'false'
    });
    globalThis.fetch = async () => {
      calls += 1;
      return new Response('', { status: 429, headers: { 'retry-after': '900' } });
    };

    const first = await collectNews();
    assert.equal(calls, 1);
    assert.match(first.find((item) => item.source === 'GDELT')?.errors[0] ?? '', /^GDELT_HTTP_429_BACKOFF_UNTIL_/);

    const second = await collectNews();
    assert.equal(calls, 1);
    assert.match(second.find((item) => item.source === 'GDELT')?.skipped ?? '', /^SOURCE_BACKOFF_UNTIL_/);
    assert.equal(second.find((item) => item.source === 'BOE_RSS')?.skipped, 'SOURCE_DISABLED');
  } finally {
    globalThis.fetch = originalFetch;
    for (const key of keys) {
      const value = previous[key];
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
});

test('Forex Factory errors identify upstream fetch versus internal ingest timeouts', () => {
  const timeout = new Error('The operation was aborted due to timeout');
  timeout.name = 'TimeoutError';
  assert.equal(classifyForexFactoryError('fetch', timeout), 'FOREX_FACTORY_FETCH_TIMEOUT');
  assert.equal(classifyForexFactoryError('internal_ingest', timeout), 'FOREX_FACTORY_INTERNAL_INGEST_TIMEOUT');
  assert.equal(classifyForexFactoryError('fetch', new Error('FOREX_FACTORY_HTTP_503')), 'FOREX_FACTORY_HTTP_503');
  assert.equal(
    classifyForexFactoryError('internal_ingest', new Error('EVENT_INGEST_HTTP_503')),
    'FOREX_FACTORY_INTERNAL_INGEST_EVENT_INGEST_HTTP_503'
  );
});

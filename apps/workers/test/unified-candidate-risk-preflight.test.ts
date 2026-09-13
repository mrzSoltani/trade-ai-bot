import assert from 'node:assert/strict';
import test from 'node:test';
import { preflightUnifiedCandidateSignal } from '../src/trading-execution';

const jsonResponse = (data: unknown, status = 200): Response => new Response(
  JSON.stringify(data),
  { status, headers: { 'content-type': 'application/json' } }
);

test('exhausted Unified daily quota is rejected by the read-only preflight before signal/order persistence', async () => {
  const originalFetch = globalThis.fetch;
  const calls: Array<{ url: string; method: string; body?: Record<string, unknown> }> = [];
  let signalWrites = 0;
  let orderWrites = 0;
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    const method = String(init?.method ?? 'GET').toUpperCase();
    const body = typeof init?.body === 'string'
      ? JSON.parse(init.body) as Record<string, unknown>
      : undefined;
    calls.push({ url, method, body });
    if (url.includes('/signals/generate')) signalWrites += 1;
    if (url.includes('/order/plan') || url.includes('/execution/record')) orderWrites += 1;

    if (url.endsWith('/tick?symbol=EURUSD')) {
      return jsonResponse({
        available: true,
        bid: 1.1,
        ask: 1.1001,
        spreadPoints: 1,
        timestamp: new Date().toISOString()
      });
    }
    if (url.endsWith('/risk-snapshot?strategy=unified_candidate')) {
      return jsonResponse({
        available: true,
        dailyDrawdown: .01,
        totalDrawdown: .02,
        openPositions: 0,
        tradesToday: 200,
        consecutiveLosses: 6,
        effectiveConsecutiveLosses: 0,
        timestamp: new Date().toISOString()
      });
    }
    if (url.endsWith('/v1/risk/check')) {
      assert.equal(body?.strategy, 'unified_candidate');
      assert.equal(body?.tradesToday, 200);
      // The trading engine is the single owner of loss-streak cooldown state;
      // the worker forwards the effective value instead of reproducing it.
      assert.equal(body?.consecutiveLosses, 0);
      return jsonResponse({
        success: true,
        data: {
          allowed: false,
          reasons: ['MAX_TRADES_PER_DAY_REACHED'],
          severity: 'critical',
          recommended_action: 'block'
        },
        error: null
      });
    }
    throw new Error(`UNEXPECTED_MUTATING_REQUEST:${method}:${url}`);
  }) as typeof fetch;

  try {
    const result = await preflightUnifiedCandidateSignal({
      symbol: 'EURUSD',
      direction: 'buy',
      confidence: .72,
      prediction: 1,
      atr: .001,
      riskDistance: .00075,
      targetDistance: .0015,
      signalTimestamp: new Date().toISOString(),
      modelVersion: 'unified-test',
      modelStatus: 'rejected_exploration',
      isNewsBlackout: false,
      strategy: 'unified_candidate'
    });

    assert.deepEqual(result, {
      allowed: false,
      reasons: ['MAX_TRADES_PER_DAY_REACHED']
    });
    assert.equal(signalWrites, 0);
    assert.equal(orderWrites, 0);
    assert.deepEqual(
      calls.map(({ url, method }) => ({
        path: new URL(url).pathname,
        method
      })),
      [
        { path: '/tick', method: 'GET' },
        { path: '/risk-snapshot', method: 'GET' },
        { path: '/v1/risk/check', method: 'POST' }
      ]
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('preflight fails closed when the analytical risk service is unavailable', async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (async (input: string | URL | Request) => {
    const url = String(input);
    if (url.includes('/tick?')) {
      return jsonResponse({
        available: true,
        bid: 1.1,
        ask: 1.1001,
        spreadPoints: 1,
        timestamp: new Date().toISOString()
      });
    }
    if (url.includes('/risk-snapshot?')) {
      return jsonResponse({
        available: true,
        tradesToday: 0,
        effectiveConsecutiveLosses: 0,
        timestamp: new Date().toISOString()
      });
    }
    throw new Error('API_DOWN');
  }) as typeof fetch;

  try {
    const result = await preflightUnifiedCandidateSignal({
      symbol: 'EURUSD',
      direction: 'sell',
      confidence: .72,
      prediction: -1,
      atr: .001,
      riskDistance: .00075,
      targetDistance: .0015,
      signalTimestamp: new Date().toISOString(),
      modelVersion: 'unified-test',
      modelStatus: 'trained_demo_candidate',
      isNewsBlackout: false,
      strategy: 'unified_candidate'
    });
    assert.equal(result.allowed, false);
    assert.match(result.reasons[0] ?? '', /^RISK_PREFLIGHT_UNAVAILABLE:/);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

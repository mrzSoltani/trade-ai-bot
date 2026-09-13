import assert from 'node:assert/strict';
import test from 'node:test';
import {
  runSafeDemoTradingReset,
  safeDemoResetEnvironmentReasons
} from '../src/safe-demo-reset';

const demoEnv = (): NodeJS.ProcessEnv => ({
  TRADING_MODE: 'demo',
  LIVE_TRADING_ENABLED: 'false',
  TRADING_ENGINE_URL: 'http://trading.test',
  API_INTERNAL_SECRET: 'test-secret'
});

const researchReset = (): Record<string, unknown> => ({
  contractVersion: 'unified-demo-research-session-v1',
  sessionEpoch: {
    epochId: 'demo_epoch_test',
    startedAt: '2026-08-03T16:00:00.000Z',
    auditHead: 'a'.repeat(64),
    chainValid: true,
    persisted: true
  },
  effectiveTradesTodayReset: true,
  effectiveTradesTodayBeforeReset: 17,
  effectiveTradesTodayAfterReset: 0,
  effectiveConsecutiveLossesReset: true,
  effectiveConsecutiveLossesBeforeReset: 4,
  effectiveConsecutiveLossesAfterReset: 0,
  rawBrokerHistoryPreserved: true,
  drawdownEvidencePreserved: true,
  dailyDrawdownReset: false,
  totalDrawdownReset: false,
  hardRiskGatesPreserved: true
});

const boundaryFetch = (
  account: unknown,
  positions: unknown = [],
  statuses: { account?: number; positions?: number; reset?: number } = {},
  reset: unknown = researchReset()
): typeof fetch => (async (input: string | URL | Request) => {
  const url = String(input);
  const isPositions = url.endsWith('/positions');
  const isReset = url.endsWith('/research/demo-session/reset');
  const payload = isReset ? reset : isPositions ? positions : account;
  const status = isReset
    ? statuses.reset ?? 200
    : isPositions ? statuses.positions ?? 200 : statuses.account ?? 200;
  return new Response(JSON.stringify(payload), {
    status,
    headers: { 'content-type': 'application/json' }
  });
}) as typeof fetch;

test('safe Demo reset fails closed before touching state outside Demo mode', async () => {
  let fetches = 0;
  let resets = 0;
  const env = { ...demoEnv(), LIVE_TRADING_ENABLED: 'true' };
  assert.deepEqual(safeDemoResetEnvironmentReasons(env), [
    'SAFE_DEMO_RESET_REQUIRES_LIVE_DISABLED'
  ]);
  await assert.rejects(
    runSafeDemoTradingReset({
      env,
      fetchFn: (async () => {
        fetches += 1;
        throw new Error('must not fetch');
      }) as typeof fetch,
      resetFastScalp: () => {
        resets += 1;
        throw new Error('must not reset');
      }
    }),
    /SAFE_DEMO_RESET_REQUIRES_LIVE_DISABLED/
  );
  assert.equal(fetches, 0);
  assert.equal(resets, 0);
});

test('safe Demo reset requires the connected and configured broker modes to be Demo', async () => {
  let resets = 0;
  await assert.rejects(
    runSafeDemoTradingReset({
      env: demoEnv(),
      fetchFn: boundaryFetch({
        available: true,
        trade_mode: 'live',
        configured_mode: 'demo'
      }),
      resetFastScalp: () => {
        resets += 1;
        throw new Error('must not reset');
      }
    }),
    /SAFE_DEMO_RESET_ACTUAL_MT5_DEMO_REQUIRED/
  );
  assert.equal(resets, 0);
});

test('safe Demo reset clears only process-local retry markers and reports preserved evidence', async () => {
  const called: string[] = [];
  const underlyingFetch = boundaryFetch({
    available: true,
    trade_mode: 'demo',
    configured_mode: 'demo'
  });
  const fetchFn = (async (
    input: string | URL | Request,
    init?: RequestInit
  ) => {
    if (String(input).endsWith('/research/demo-session/reset')) {
      assert.equal(init?.method, 'POST');
      assert.deepEqual(JSON.parse(String(init?.body)), {
        action: 'demo_session_reset'
      });
      assert.equal(
        new Headers(init?.headers).get('x-execution-secret'),
        'test-secret'
      );
      called.push('epoch');
    }
    return underlyingFetch(input, init);
  }) as typeof fetch;
  const result = await runSafeDemoTradingReset({
    env: demoEnv(),
    fetchFn,
    resetFastScalp: () => {
      called.push('fast');
      return {
        applied: true,
        processedMinuteMarkersCleared: 2,
        modelCacheCleared: true,
        notificationThrottlesCleared: 1,
        activeCyclePreserved: false
      };
    },
    resetUnifiedCandidate: () => {
      called.push('unified');
      return {
        candidateDemoAttemptMarkersCleared: 3,
        paperAndShadowMarkersPreserved: 4,
        newsFreshnessEvidencePreserved: true
      };
    },
    resetRlDemo: () => {
      called.push('rl');
      return {
        applied: true,
        processedTimestampCleared: true,
        activeCyclePreserved: false
      };
    },
    resetExitManager: () => {
      called.push('exit');
      return {
        reconciliationThrottleCleared: true,
        inFlightCloseTicketsPreserved: 1
      };
    }
  });
  assert.deepEqual(called, ['epoch', 'fast', 'unified', 'rl', 'exit']);
  assert.equal(result.contractVersion, 'safe-demo-reset-v2');
  assert.equal(result.sessionEpoch.epochId, 'demo_epoch_test');
  assert.equal(result.sessionEpoch.persisted, true);
  assert.equal(result.effectiveTradesTodayBeforeReset, 17);
  assert.equal(result.effectiveTradesTodayAfterReset, 0);
  assert.equal(result.effectiveConsecutiveLossesBeforeReset, 4);
  assert.equal(result.effectiveConsecutiveLossesAfterReset, 0);
  assert.equal(result.rawBrokerHistoryPreserved, true);
  assert.equal(result.drawdownEvidencePreserved, true);
  assert.equal(result.dailyDrawdownReset, false);
  assert.equal(result.totalDrawdownReset, false);
  assert.equal(result.hardRiskGatesPreserved, true);
  assert.equal(result.resetRiskCounters, false);
  assert.equal(result.resetDurableIdempotency, false);
  assert.ok(result.preserved.includes('model_quality_and_core_risk_gates'));
  assert.ok(result.preserved.includes('execution_ledger_execution_ids_and_audit_chain'));
  assert.equal(result.cleared.unifiedCandidate.candidateDemoAttemptMarkersCleared, 3);
  assert.equal(result.cleared.rlDemo.processedTimestampCleared, true);
});

test('safe Demo reset refuses unavailable or malformed account and positions payloads', async () => {
  const cases: Array<{ name: string; fetchFn: typeof fetch; error: RegExp }> = [
    {
      name: 'account unavailable',
      fetchFn: boundaryFetch({ available: false, reason: 'MT5_OFFLINE' }),
      error: /SAFE_DEMO_RESET_ACCOUNT_UNAVAILABLE:MT5_OFFLINE/
    },
    {
      name: 'account malformed',
      fetchFn: boundaryFetch([]),
      error: /SAFE_DEMO_RESET_ACCOUNT_MALFORMED/
    },
    {
      name: 'positions unavailable',
      fetchFn: boundaryFetch(
        { available: true, trade_mode: 'demo', configured_mode: 'demo' },
        { detail: 'MT5_OFFLINE' },
        { positions: 503 }
      ),
      error: /SAFE_DEMO_RESET_POSITIONS_CHECK_FAILED:MT5_OFFLINE/
    },
    {
      name: 'positions malformed',
      fetchFn: boundaryFetch(
        { available: true, trade_mode: 'demo', configured_mode: 'demo' },
        { positions: [] }
      ),
      error: /SAFE_DEMO_RESET_POSITIONS_MALFORMED/
    },
    {
      name: 'position open',
      fetchFn: boundaryFetch(
        { available: true, trade_mode: 'demo', configured_mode: 'demo' },
        [{ ticket: 123 }]
      ),
      error: /SAFE_DEMO_RESET_REQUIRES_NO_OPEN_POSITIONS:1/
    }
  ];
  for (const item of cases) {
    let resets = 0;
    await assert.rejects(
      runSafeDemoTradingReset({
        env: demoEnv(),
        fetchFn: item.fetchFn,
        resetFastScalp: () => {
          resets += 1;
          throw new Error('must not reset');
        }
      }),
      item.error,
      item.name
    );
    assert.equal(resets, 0, item.name);
  }
});

test('safe Demo reset fails closed when the durable epoch is rejected or malformed', async () => {
  const account = {
    available: true,
    trade_mode: 'demo',
    configured_mode: 'demo'
  };
  const cases: Array<{ fetchFn: typeof fetch; error: RegExp }> = [
    {
      fetchFn: boundaryFetch(
        account,
        [],
        { reset: 409 },
        { detail: 'SAFE_DEMO_RESET_REQUIRES_NO_OPEN_POSITIONS:1' }
      ),
      error: /SAFE_DEMO_RESET_RESEARCH_SESSION_FAILED:SAFE_DEMO_RESET_REQUIRES_NO_OPEN_POSITIONS:1/
    },
    {
      fetchFn: boundaryFetch(account, [], {}, { contractVersion: 'wrong' }),
      error: /SAFE_DEMO_RESET_RESEARCH_SESSION_MALFORMED/
    }
  ];
  for (const item of cases) {
    let resets = 0;
    await assert.rejects(
      runSafeDemoTradingReset({
        env: demoEnv(),
        fetchFn: item.fetchFn,
        resetFastScalp: () => {
          resets += 1;
          throw new Error('must not reset');
        }
      }),
      item.error
    );
    assert.equal(resets, 0);
  }
});

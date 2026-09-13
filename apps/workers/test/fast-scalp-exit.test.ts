import test from 'node:test';
import assert from 'node:assert/strict';
import {
  magicForStrategy,
  managedPositionMagicMatches,
  managedPositionStrategy,
  missingFastScalpTickets,
  missingUnifiedCandidateTickets,
  resetDemoExitTransientState,
  runFastScalpExitManager
} from '../src/fast-scalp-exit';

const workerExitEnv = {
  AUTO_TRADE_ENABLED: 'true',
  SIGNAL_ONLY_MODE: 'false',
  LEGACY_EXECUTION_LOCK: 'true',
  FAST_SCALP_ENABLED: 'true',
  UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED: 'true',
  TRADING_MODE: 'demo',
  LIVE_TRADING_ENABLED: 'false',
  MT5_MAGIC: '115001',
  UNIFIED_CANDIDATE_MT5_MAGIC: '115101',
  FAST_SCALP_RECONCILE_INTERVAL_SECONDS: '3600'
};

async function withExitEnv(
  overrides: Record<string, string>,
  run: () => Promise<void>
): Promise<void> {
  const values = { ...workerExitEnv, ...overrides };
  const previous = new Map<string, string | undefined>();
  for (const [key, value] of Object.entries(values)) {
    previous.set(key, process.env[key]);
    process.env[key] = value;
  }
  try {
    await run();
  } finally {
    for (const [key, value] of previous.entries()) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
}

test('broker exit reconciliation selects only missing tracked fast-scalp tickets', () => {
  const tickets = missingFastScalpTickets(
    [
      { brokerPositionTicket: 101, strategy: 'fast_scalp', source: 'demo' },
      { brokerPositionTicket: 102, strategy: 'fast_scalp', source: 'demo' },
      { brokerPositionTicket: 103, strategy: 'standard', source: 'demo' },
      { strategy: 'fast_scalp', source: 'demo' }
    ],
    [{ ticket: 101, magic: 115001, comment: 'fast-scalp-active' }]
  );
  assert.deepEqual(tickets, [102]);
});

test('broker exit reconciliation independently selects Unified Candidate Demo tickets', () => {
  const tickets = missingUnifiedCandidateTickets(
    [
      { brokerPositionTicket: 201, strategy: 'unified_candidate', source: 'demo' },
      { brokerPositionTicket: 202, strategy: 'unified_candidate', source: 'demo' },
      { brokerPositionTicket: 203, strategy: 'unified_candidate', source: 'live' },
      { brokerPositionTicket: 204, strategy: 'fast_scalp', source: 'demo' }
    ],
    [{ ticket: 201, magic: 115101, comment: 'unified-demo-active' }]
  );
  assert.deepEqual(tickets, [202]);
});

test('broker exit reconciliation forwards exact MT5 exit clocks to the close recorder', async () => {
  const originalFetch = globalThis.fetch;
  let closeBody: Record<string, any> | null = null;
  resetDemoExitTransientState();
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith('/positions')) {
      return new Response('[]', { status: 200 });
    }
    if (url.endsWith('/v1/execution/status')) {
      return new Response(JSON.stringify({
        success: true,
        data: {
          openPositions: [{
            brokerPositionTicket: 2201,
            strategy: 'unified_candidate',
            source: 'demo'
          }]
        }
      }), { status: 200 });
    }
    if (url.includes('/position/outcome?position_ticket=2201')) {
      return new Response(JSON.stringify({
        available: true,
        position_open: false,
        realized_pnl: 12.5,
        exit_price: 1.108,
        exit_deal_count: 1,
        exit_time_msc: 1_723_286_400_123,
        exit_time: 1_723_286_400,
        last_exit_reason_code: 5,
        exit_reason_codes: [5]
      }), { status: 200 });
    }
    if (url.endsWith('/v1/execution/close')) {
      closeBody = JSON.parse(String(init?.body)) as Record<string, any>;
      return new Response(JSON.stringify({
        success: true,
        data: { recorded: true }
      }), { status: 200 });
    }
    throw new Error(`unexpected request: ${url}`);
  }) as typeof fetch;
  try {
    await withExitEnv({}, async () => {
      const result = await runFastScalpExitManager();
      assert.equal(result.reconciled, 1);
      assert.equal(result.errors, 0);
      assert.equal(closeBody?.response?.mt5_response?.exit_time_msc, 1_723_286_400_123);
      assert.equal(closeBody?.response?.mt5_response?.exit_time, 1_723_286_400);
      assert.equal(closeBody?.response?.mt5_response?.last_exit_reason_code, 5);
      assert.deepEqual(closeBody?.response?.mt5_response?.exit_reason_codes, [5]);
    });
  } finally {
    resetDemoExitTransientState();
    globalThis.fetch = originalFetch;
  }
});

test('Unified Candidate exit manager accepts its isolated magic and an open legacy migration position only', () => {
  assert.equal(magicForStrategy('unified_candidate'), 115101);
  assert.equal(managedPositionMagicMatches('unified_candidate', 115101), true);
  assert.equal(managedPositionMagicMatches('unified_candidate', 115001), false);
  assert.equal(managedPositionMagicMatches('unified_candidate', 115001, 'unified-demo-migration'), true);
  assert.equal(managedPositionMagicMatches('unified_candidate', 9115001), false);
  assert.equal(managedPositionMagicMatches('fast_scalp', 115101), false);
  assert.equal(managedPositionMagicMatches('fast_scalp', 115001, 'fast-scalp-owned'), true);
});

test('dedicated Unified magic proves ownership despite a truncated comment, while legacy magic still requires its comment', () => {
  assert.equal(
    managedPositionStrategy({ magic: 115101, comment: 'u' }, false, true),
    'unified_candidate'
  );
  assert.equal(
    managedPositionStrategy({ magic: 115001, comment: 'u' }, false, true),
    null
  );
  assert.equal(
    managedPositionStrategy({ magic: 115001, comment: 'unified-demo-owned' }, false, true),
    'unified_candidate'
  );
  assert.equal(
    managedPositionStrategy({ magic: 115001, comment: 'some-other-strategy' }, true, true),
    null
  );
});

test('a misconfigured Unified magic equal to the legacy magic cannot bypass comment ownership', async () => {
  await withExitEnv({ UNIFIED_CANDIDATE_MT5_MAGIC: '115001' }, async () => {
    assert.equal(
      managedPositionStrategy({ magic: 115001, comment: 'u' }, false, true),
      null
    );
    assert.equal(
      managedPositionStrategy({ magic: 115001, comment: 'unified-demo-owned' }, false, true),
      'unified_candidate'
    );
  });
});

test('legacy fast-scalp management is disabled outside Demo or when live trading is enabled', async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (async () => {
    throw new Error('network must not be called');
  }) as typeof fetch;
  try {
    await withExitEnv({
      LEGACY_EXECUTION_LOCK: 'false',
      UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED: 'false',
      TRADING_MODE: 'live',
      LIVE_TRADING_ENABLED: 'true'
    }, async () => {
      const result = await runFastScalpExitManager();
      assert.deepEqual(result, {
        inspected: 0,
        marked: 0,
        protected: 0,
        closed: 0,
        profitProtectedExits: 0,
        reconciled: 0,
        skipped: 0,
        errors: 0
      });
    });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('close-profit installs the broker stop first and records net liquidation profit', async () => {
  const originalFetch = globalThis.fetch;
  const calls: string[] = [];
  let markBody: Record<string, unknown> = {};
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    calls.push(url);
    if (url.endsWith('/positions')) {
      return new Response(JSON.stringify([{
        ticket: 9001,
        magic: 115101,
        comment: 'u',
        price_current: 1.105,
        price_open: 1.1,
        profit: 99,
        net_liquidation_profit: 12.5,
        sl: 1.099
      }]), { status: 200 });
    }
    if (url.endsWith('/v1/execution/status')) {
      return new Response(JSON.stringify({ success: true, data: { openPositions: [] } }), { status: 200 });
    }
    if (url.endsWith('/v1/execution/mark')) {
      markBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
      return new Response(JSON.stringify({
        success: true,
        data: {
          recorded: true,
          protection: {
            action: 'close_profit',
            desiredStopLoss: 1.102,
            policyVersion: 'test-profit-floor',
            reasons: ['GIVEBACK']
          }
        }
      }), { status: 200 });
    }
    if (url.endsWith('/position/protect')) {
      return new Response(JSON.stringify({
        accepted: true,
        blocked: false,
        mt5_response: { modified: true }
      }), { status: 200 });
    }
    if (url.includes('/order/close')) {
      return new Response(JSON.stringify({
        accepted: false,
        blocked: true,
        block_reasons: ['TEST_CLOSE_REJECTED']
      }), { status: 200 });
    }
    if (url.endsWith('/v1/execution/close')) {
      return new Response(JSON.stringify({
        success: true,
        data: { recorded: true }
      }), { status: 200 });
    }
    throw new Error(`unexpected request: ${url}`);
  }) as typeof fetch;
  try {
    await withExitEnv({}, async () => {
      const result = await runFastScalpExitManager();
      assert.equal(markBody.unrealizedPnl, 12.5);
      assert.ok(
        calls.findIndex((url) => url.endsWith('/position/protect'))
        < calls.findIndex((url) => url.includes('/order/close'))
      );
      assert.equal(result.protected, 1);
      assert.equal(result.closed, 0);
      assert.equal(result.errors, 1);
    });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('overlapping exit-manager invocation is skipped instead of starting a second cycle', async () => {
  const originalFetch = globalThis.fetch;
  let positionRequests = 0;
  let releasePositions: (() => void) | undefined;
  const positionsReleased = new Promise<void>((resolve) => {
    releasePositions = resolve;
  });
  globalThis.fetch = (async (input: string | URL | Request) => {
    const url = String(input);
    if (url.endsWith('/positions')) {
      positionRequests += 1;
      await positionsReleased;
      return new Response('[]', { status: 200 });
    }
    if (url.endsWith('/v1/execution/status')) {
      return new Response(JSON.stringify({ success: true, data: { openPositions: [] } }), { status: 200 });
    }
    throw new Error(`unexpected request: ${url}`);
  }) as typeof fetch;
  try {
    await withExitEnv({}, async () => {
      const first = runFastScalpExitManager();
      await new Promise((resolve) => setTimeout(resolve, 0));
      const overlapping = await runFastScalpExitManager();
      assert.equal(overlapping.skipped, 1);
      assert.equal(overlapping.inspected, 0);
      assert.equal(positionRequests, 1);
      releasePositions?.();
      await first;
    });
  } finally {
    releasePositions?.();
    globalThis.fetch = originalFetch;
  }
});

test('MT5 positions availability sentinel fails the manager cycle instead of looking healthy', async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (async (input: string | URL | Request) => {
    const url = String(input);
    if (url.endsWith('/positions')) {
      return new Response(JSON.stringify([{
        available: false,
        reason: 'MT5_NOT_CONNECTED'
      }]), { status: 200 });
    }
    throw new Error(`unexpected request: ${url}`);
  }) as typeof fetch;
  try {
    await withExitEnv({}, async () => {
      await assert.rejects(
        runFastScalpExitManager(),
        /MT5_POSITIONS_UNAVAILABLE:MT5_NOT_CONNECTED/
      );
    });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('a failed mark is counted as an exit-manager error', async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (async (input: string | URL | Request) => {
    const url = String(input);
    if (url.endsWith('/positions')) {
      return new Response(JSON.stringify([{
        ticket: 9010,
        magic: 115101,
        comment: 'u',
        price_current: 1.105,
        price_open: 1.1,
        profit: 2,
        time: Math.floor(Date.now() / 1000)
      }]), { status: 200 });
    }
    if (url.endsWith('/v1/execution/status')) {
      return new Response(JSON.stringify({ success: true, data: { openPositions: [] } }), { status: 200 });
    }
    if (url.endsWith('/v1/execution/mark')) {
      return new Response(JSON.stringify({
        success: false,
        data: null,
        error: 'MARK_STORAGE_UNAVAILABLE'
      }), { status: 200 });
    }
    throw new Error(`unexpected request: ${url}`);
  }) as typeof fetch;
  try {
    await withExitEnv({}, async () => {
      const result = await runFastScalpExitManager();
      assert.equal(result.marked, 0);
      assert.equal(result.errors, 1);
    });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

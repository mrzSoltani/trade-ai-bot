import assert from 'node:assert/strict';
import test from 'node:test';
import { executeTradingSignal, executionIdForSignal } from '../src/trading-execution';

const jsonResponse = (data: unknown): Response => new Response(
  JSON.stringify(data),
  { status: 200, headers: { 'content-type': 'application/json' } }
);

test('exact plan metadata survives check/send and is written to the API audit record', async () => {
  const originalFetch = globalThis.fetch;
  const envKeys = [
    'AUTO_TRADE_ENABLED', 'SIGNAL_ONLY_MODE',
    'UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED',
    'UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED',
    'TRADING_MODE', 'LIVE_TRADING_ENABLED'
  ] as const;
  const previousEnv = Object.fromEntries(envKeys.map((key) => [key, process.env[key]]));
  Object.assign(process.env, {
    AUTO_TRADE_ENABLED: 'true',
    SIGNAL_ONLY_MODE: 'false',
    UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED: 'true',
    UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED: 'true',
    TRADING_MODE: 'demo',
    LIVE_TRADING_ENABLED: 'false'
  });
  const signalId = 'broker-lineage-execution-test';
  const executionId = executionIdForSignal(signalId);
  const observedAt = new Date(Date.now() - 1_000).toISOString();
  let recordBody: Record<string, unknown> | null = null;
  let checked = false;
  let sent = false;
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    const body = typeof init?.body === 'string'
      ? JSON.parse(init.body) as Record<string, unknown>
      : {};
    if (url.endsWith('/account')) return jsonResponse({
      available: true, trade_mode: 'demo', configured_mode: 'demo'
    });
    if (url.endsWith('/tick?symbol=XAUUSD')) return jsonResponse({
      available: true, bid: 2500, ask: 2500.1, spreadPoints: 10,
      timestamp: new Date().toISOString()
    });
    if (url.endsWith('/risk-snapshot?strategy=unified_candidate')) return jsonResponse({
      available: true, dailyDrawdown: 0, totalDrawdown: 0,
      openPositions: 0, tradesToday: 0, consecutiveLosses: 0,
      effectiveConsecutiveLosses: 0, timestamp: new Date().toISOString()
    });
    if (url.endsWith('/order/plan')) return jsonResponse({
      accepted: true, blocked: false, block_reasons: [],
      signal_id: signalId, symbol: 'XAUUSD', broker_symbol: 'XAUUSD',
      direction: 'buy', lot: .01, entry_price: 2500.1,
      stop_loss: 2499.1, take_profit: 2502.1, spread_points: 10,
      risk_budget: 10, estimated_stop_risk: 1, effective_risk_reward: 2,
      model_version: 'bundle-v1', model_status: 'trained_demo_candidate',
      confidence: .8, strategy: 'unified_candidate',
      broker_minimum_distance_lineage: {
        contract_version: 'broker-minimum-distance-lineage-v1',
        broker_symbol: 'XAUUSD', stops_level: 25, point: .01,
        broker_minimum_distance_price: .25, observed_at: observedAt,
        metadata_version: 'mt5-symbol-info-runtime-v1',
        provenance: 'MetaTrader5.symbol_info.trade_stops_level_x_point'
      }
    });
    if (url.endsWith('/v1/risk/authorize')) return jsonResponse({
      success: true,
      data: {
        allowed: true, reasons: [],
        authorization: {
          token: 'x'.repeat(80), executionId, riskDecisionId: 'risk-v1',
          policyVersion: 'policy-v1', issuedAt: new Date().toISOString(),
          expiresAt: new Date(Date.now() + 60_000).toISOString(),
          requestHash: 'a'.repeat(64)
        }
      },
      error: null
    });
    if (url.endsWith('/order/check')) {
      checked = true;
      assert.equal(body.execution_id, executionId);
      return jsonResponse({ accepted: true, blocked: false, block_reasons: [] });
    }
    if (url.endsWith('/order/send')) {
      sent = true;
      assert.equal(checked, true);
      return jsonResponse({
        accepted: true, blocked: false, block_reasons: [],
        execution_id: executionId, reconciliation_status: 'confirmed'
      });
    }
    if (url.endsWith('/v1/execution/record')) {
      recordBody = body;
      return jsonResponse({
        success: true, data: { recorded: true }, error: null
      });
    }
    throw new Error(`UNEXPECTED_REQUEST:${url}`);
  }) as typeof fetch;

  try {
    const result = await executeTradingSignal({
      signalId, symbol: 'XAUUSD', direction: 'buy', confidence: .8,
      prediction: 1, atr: 1, signalTimestamp: new Date().toISOString(),
      modelVersion: 'bundle-v1', modelStatus: 'trained_demo_candidate',
      isNewsBlackout: false, strategy: 'unified_candidate'
    });
    assert.deepEqual(result, { status: 'filled', reasons: [] });
    assert.equal(checked, true);
    assert.equal(sent, true);
    assert.deepEqual(recordBody?.brokerMinimumDistanceLineage, {
      contractVersion: 'broker-minimum-distance-lineage-v1',
      brokerSymbol: 'XAUUSD', stopsLevel: 25, point: .01,
      brokerMinimumDistancePrice: .25, observedAt,
      metadataVersion: 'mt5-symbol-info-runtime-v1',
      provenance: 'MetaTrader5.symbol_info.trade_stops_level_x_point'
    });
  } finally {
    globalThis.fetch = originalFetch;
    for (const key of envKeys) {
      const previous = previousEnv[key];
      if (previous === undefined) delete process.env[key];
      else process.env[key] = previous;
    }
  }
});

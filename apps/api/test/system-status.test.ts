import test from 'node:test';
import assert from 'node:assert/strict';
import { SystemController } from '../src/platform/platform.modules';

const controller = (values: Record<string, unknown>): SystemController => new SystemController({
  get: (key: string, fallback?: unknown) => key in values ? values[key] : fallback
} as never, {
  values: async () => ({
    unifiedCandidateDemoExecutionEnabled: true,
    unifiedCandidateDemoAllowRejectedExploration: false
  })
} as never);

test('system status presents Unified Candidate as a verified-demo-only broker lane', async () => {
  const previous = {
    legacy: process.env.LEGACY_EXECUTION_LOCK,
    direct: process.env.UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED,
    demo: process.env.UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED
  };
  process.env.LEGACY_EXECUTION_LOCK = 'true';
  process.env.UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED = 'true';
  process.env.UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED = 'true';
  try {
    const status = controller({
      AUTO_TRADE_ENABLED: true,
      SIGNAL_ONLY_MODE: false,
      TRADING_MODE: 'demo',
      LIVE_TRADING_ENABLED: false
    }).status() as Promise<Record<string, unknown>>;
    const resolved = await status;

    assert.equal(resolved.candidateDemoOrderExecutionConfigured, true);
    assert.equal(resolved.brokerOrderExecutionEnabled, true);
    assert.equal(resolved.brokerExecutionScope, 'verified_demo_unified_candidate_only');
    assert.equal(resolved.actualDemoAccountVerification, 'required_before_every_order');
    assert.equal(resolved.liveTradingSupported, false);
  } finally {
    if (previous.legacy === undefined) delete process.env.LEGACY_EXECUTION_LOCK; else process.env.LEGACY_EXECUTION_LOCK = previous.legacy;
    if (previous.direct === undefined) delete process.env.UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED; else process.env.UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED = previous.direct;
    if (previous.demo === undefined) delete process.env.UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED; else process.env.UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED = previous.demo;
  }
});

test('candidate Demo lane fails closed when configured mode is live', async () => {
  const previous = {
    legacy: process.env.LEGACY_EXECUTION_LOCK,
    direct: process.env.UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED,
    demo: process.env.UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED
  };
  process.env.LEGACY_EXECUTION_LOCK = 'true';
  process.env.UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED = 'true';
  process.env.UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED = 'true';
  try {
    const status = controller({
      AUTO_TRADE_ENABLED: true,
      SIGNAL_ONLY_MODE: false,
      TRADING_MODE: 'live',
      LIVE_TRADING_ENABLED: true
    }).status() as Promise<Record<string, unknown>>;
    const resolved = await status;

    assert.equal(resolved.candidateDemoOrderExecutionConfigured, false);
    assert.equal(resolved.brokerOrderExecutionEnabled, false);
    assert.equal(resolved.brokerExecutionScope, 'blocked');
  } finally {
    if (previous.legacy === undefined) delete process.env.LEGACY_EXECUTION_LOCK; else process.env.LEGACY_EXECUTION_LOCK = previous.legacy;
    if (previous.direct === undefined) delete process.env.UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED; else process.env.UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED = previous.direct;
    if (previous.demo === undefined) delete process.env.UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED; else process.env.UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED = previous.demo;
  }
});

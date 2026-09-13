import 'reflect-metadata';
import test from 'node:test';
import assert from 'node:assert/strict';
import { SignalService } from '../src/signals/signal.module';

const config = {
  get: (key: string, fallback?: unknown): unknown => ({
    TRADING_MODE: 'demo',
    LIVE_TRADING_ENABLED: false,
    FAST_SCALP_DEMO_MIN_SIGNAL_CONFIDENCE: .4
  } as Record<string, unknown>)[key] ?? fallback
};
const runtime = (unrestricted = false) => ({ values: async () => ({
  fastScalpDemoExplorationEnabled: true,
  demoUnrestrictedExecutionEnabled: unrestricted
}) });

const input = (newsScore: number) => ({
  symbol: 'XAUUSD', timeframe: 'M1', strategy: 'fast_scalp' as const,
  technicalScore: .5, newsScore, macroScore: 0, regimeScore: -1, riskScore: 0,
  modelPredictionScore: -.6, confidence: .6, demoExploration: true,
  aiTradePermission: 'eligible_after_risk_check' as const,
  reasons: ['DEMO_ONLY_CANDIDATE_EXPLORATION'], sourceModelVersions: { fastScalp: 'candidate-1' }
});

test('demo candidate can sample a technical disagreement while preserving the model direction', async () => {
  const service = new SignalService({ create: async () => undefined } as never, config as never, runtime() as never);
  const signal = await service.generate(input(0));
  assert.equal(signal.direction, 'sell');
  assert.ok(signal.reason.includes('DEMO_TECHNICAL_DISAGREEMENT_EXPLORATION'));
});

test('demo candidate still waits when fresh news strongly opposes the model', async () => {
  const service = new SignalService({ create: async () => undefined } as never, config as never, runtime() as never);
  const signal = await service.generate(input(.5));
  assert.equal(signal.direction, 'wait');
  assert.ok(signal.reason.includes('DIRECTIONAL_COMPONENTS_CONFLICT'));
});

test('demo unrestricted mode cannot override a news permission or confidence gate', async () => {
  const service = new SignalService({ create: async () => undefined } as never, config as never, runtime(true) as never);
  const signal = await service.generate({ ...input(.5), confidence: 0, aiTradePermission: 'wait_for_confirmation' });
  assert.equal(signal.direction, 'no_trade');
  assert.ok(signal.reason.includes('AI_CONFIRMATION_REQUIRED'));
  assert.ok(signal.reason.includes('SIGNAL_CONFIDENCE_TOO_LOW'));
});

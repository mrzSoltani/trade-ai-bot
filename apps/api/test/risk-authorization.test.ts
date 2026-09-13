import test from 'node:test';
import assert from 'node:assert/strict';
import { createHmac } from 'node:crypto';
import { ConfigService } from '@nestjs/config';
import { RiskService } from '../src/risk/risk.module';
import { createRiskAuthorization } from '../src/risk/risk-authorization';
import type { AuthorizeRiskDto } from '../src/risk/risk.dto';
import { runtimeSettingDefaults } from '../src/settings/runtime-settings.registry';
import type { RuntimeSettingsService } from '../src/settings/runtime-settings.service';

const secret = 'unit-test-internal-secret-long-enough';
const runtime = {
  values: async () => runtimeSettingDefaults
} as RuntimeSettingsService;
const service = new RiskService(new ConfigService({
  API_INTERNAL_SECRET: secret,
  AUTO_TRADE_ENABLED: true,
  TRADING_MODE: 'demo',
  LIVE_TRADING_ENABLED: false,
  REQUIRE_TAKE_PROFIT: true,
  MINIMUM_EFFECTIVE_RISK_REWARD: 2,
  MIN_SIGNAL_CONFIDENCE: .65,
  MIN_TRADE_CONFIDENCE: .72,
  MAX_SPREAD_EURUSD_POINTS: 25,
  MAX_SPREAD_XAUUSD_POINTS: 80,
  STALE_MARKET_DATA_MAX_SECONDS: 120,
  STALE_NEWS_DATA_MAX_SECONDS: 1800,
  RISK_SNAPSHOT_MAX_AGE_SECONDS: 15,
  EXECUTION_AUTH_TTL_SECONDS: 30
}), runtime);

const request = (): AuthorizeRiskDto => ({
  executionId: 'exec_v1_0123456789abcdef0123456789abcdef',
  signalId: 'signal:test:1',
  symbol: 'EURUSD',
  direction: 'buy',
  strategy: 'standard',
  modelStatus: 'approved',
  modelVersion: 'model-v1',
  accountMode: 'demo',
  executionComment: 'forex-ai-01234567',
  riskSnapshotTimestamp: new Date().toISOString(),
  lot: .01,
  confidence: .8,
  aiConfidence: .8,
  spreadPoints: 10,
  entryPrice: 1.1,
  stopLoss: 1.099,
  takeProfit: 1.102,
  dailyDrawdown: 0,
  totalDrawdown: 0,
  openPositions: 0,
  tradesToday: 0,
  consecutiveLosses: 0,
  marketDataAgeSeconds: 1,
  newsDataAgeSeconds: 1,
  isNewsBlackout: false,
  newsRequired: false,
  isMartingale: false,
  isGrid: false
});

test('authorized risk decision is short-lived, signed, and bound to the order', async () => {
  const decision = await service.authorize(request());
  assert.equal(decision.allowed, true);
  assert.ok(decision.authorization);
  const [payload, signature] = decision.authorization.token.split('.');
  assert.equal(
    signature,
    createHmac('sha256', secret).update(payload).digest('base64url')
  );
  const claims = JSON.parse(Buffer.from(payload, 'base64url').toString('utf8')) as Record<string, unknown>;
  assert.equal(claims.nonce, request().executionId);
  assert.equal(claims.signalId, request().signalId);
  assert.equal(claims.policyVersion, 'pretrade-risk-v3');
  assert.equal(claims.allowed, true);
  assert.equal(Number(claims.expiresAt) - Number(claims.issuedAt), 30);
});

test('authorization fails closed for stale snapshots or account-mode mismatch', async () => {
  const stale = await service.authorize({
    ...request(),
    riskSnapshotTimestamp: new Date(Date.now() - 20_000).toISOString()
  });
  assert.equal(stale.allowed, false);
  assert.ok(stale.reasons.includes('RISK_SNAPSHOT_STALE'));
  assert.equal(stale.authorization, undefined);

  const mismatched = await service.authorize({ ...request(), accountMode: 'live' });
  assert.equal(mismatched.allowed, false);
  assert.ok(mismatched.reasons.includes('EXECUTION_ACCOUNT_MODE_MISMATCH'));
  assert.equal(mismatched.authorization, undefined);
});

test('authorization signature binds broker Demo evidence', () => {
  const actualDemo = createRiskAuthorization(
    { ...request(), actualIsDemo: true },
    secret
  );
  const actualLive = createRiskAuthorization(
    { ...request(), actualIsDemo: false },
    secret
  );

  assert.equal(actualDemo.claims.actualIsDemo, true);
  assert.equal(actualLive.claims.actualIsDemo, false);
  assert.notEqual(
    actualDemo.authorization.requestHash,
    actualLive.authorization.requestHash
  );
});

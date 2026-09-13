import 'reflect-metadata';
import assert from 'node:assert/strict';
import test from 'node:test';
import { SignalService } from '../src/signals/signal.module';

const configValues: Record<string, unknown> = {
  TRADING_MODE: 'demo',
  LIVE_TRADING_ENABLED: false,
  AUTO_TRADE_ENABLED: true,
  SIGNAL_ONLY_MODE: false,
  UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED: true,
  UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED: true,
  UNIFIED_CANDIDATE_PAPER_MIN_DIRECTIONAL_MASS: .20,
  UNIFIED_CANDIDATE_PAPER_MIN_CONDITIONAL_CONFIDENCE: .56,
  UNIFIED_CANDIDATE_PAPER_MIN_DIRECTIONAL_MARGIN: .03
};

const input = {
  symbol: 'XAUUSD',
  timeframe: 'M1',
  strategy: 'unified_candidate' as const,
  decisionKey: 'unified:unified-market-v6:bundle-1:XAUUSD:2026-07-27T12:00:00.000Z:candidate_demo',
  technicalScore: 0,
  newsScore: 0,
  macroScore: 0,
  regimeScore: 0,
  riskScore: 0,
  modelPredictionScore: -.24,
  confidence: .24,
  demoExploration: true,
  directionalMass: .40,
  conditionalConfidence: .60,
  unconditionalDirectionProbability: .24,
  confidenceBasis: 'unconditional_direction_probability' as const,
  aiTradePermission: 'eligible_after_risk_check' as const,
  reasons: ['UNIFIED_CANDIDATE_DEMO_DIRECT'],
  sourceModelVersions: { unified5m: 'candidate-5m' },
  factorSnapshot: {
    schemaVersion: 'trade-factor-snapshot-v1',
    direction: 'sell',
    factors: { trendSupport: .4, liquidityCostR: .1 },
    policy: { minProbability: .2, minimumRiskReward: 2 },
    context: {
      session: 'london',
      newsQuality: 'complete',
      calendarQuality: 'complete',
      newsBlackout: false
    },
    contract: {
      stateVersion: 'unified-market-v6',
      labelContractVersion: 'labels-v3',
      bundleId: 'bundle-1'
    }
  }
};

test('Unified Candidate signal id is deterministic across worker restarts', async () => {
  const writes: Array<Record<string, unknown>> = [];
  const model = {
    updateOne: async (filter: Record<string, unknown>, update: Record<string, unknown>, options: Record<string, unknown>) => {
      writes.push({ filter, update, options });
      return { upsertedCount: writes.length === 1 ? 1 : 0 };
    }
  };
  const config = { get: (key: string, fallback?: unknown) => configValues[key] ?? fallback };
  const runtime = { values: async () => ({ fastScalpDemoExplorationEnabled: false }) };
  const service = new SignalService(model as never, config as never, runtime as never);

  const first = await service.generate(input);
  const second = await service.generate(input);

  assert.equal(first.direction, 'sell');
  assert.equal(first.signal_id, second.signal_id);
  assert.match(first.signal_id, /^ucand_[a-f0-9]{32}$/);
  assert.equal(writes.length, 2);
  assert.deepEqual(writes[0]?.filter, writes[1]?.filter);
  assert.equal((writes[0]?.options as Record<string, unknown>).upsert, true);
  const document = ((writes[0]?.update as any).$setOnInsert ?? {}) as any;
  assert.equal(document.auditLineage.decisionKey, input.decisionKey);
  assert.equal(document.auditLineage.factorSnapshot.direction, 'sell');
  assert.equal(document.auditLineage.factorSnapshot.factors.trendSupport, .4);
});

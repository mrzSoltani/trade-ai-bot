import {
  resetFastScalpDemoTransientState,
  type FastScalpDemoTransientReset
} from './fast-scalp';
import {
  resetUnifiedCandidateDemoTransientState,
  type UnifiedCandidateDemoTransientReset
} from './unified-market-inference';
import {
  resetDemoExitTransientState,
  type DemoExitTransientReset
} from './fast-scalp-exit';
import {
  resetRlDemoTransientState,
  type RlDemoTransientReset
} from './rl-demo';

type TradingAccount = {
  available?: boolean;
  trade_mode?: string;
  configured_mode?: string;
  reason?: string;
};

type ResearchSessionEpoch = {
  epochId: string;
  startedAt: string;
  auditHead: string;
  chainValid: true;
  persisted: true;
  [key: string]: unknown;
};

type DemoResearchSessionReset = {
  contractVersion: 'unified-demo-research-session-v1';
  sessionEpoch: ResearchSessionEpoch;
  effectiveTradesTodayReset: true;
  effectiveTradesTodayBeforeReset: number;
  effectiveTradesTodayAfterReset: 0;
  effectiveConsecutiveLossesReset: true;
  effectiveConsecutiveLossesBeforeReset: number;
  effectiveConsecutiveLossesAfterReset: 0;
  rawBrokerHistoryPreserved: true;
  drawdownEvidencePreserved: true;
  dailyDrawdownReset: false;
  totalDrawdownReset: false;
  hardRiskGatesPreserved: true;
  [key: string]: unknown;
};

export type SafeDemoResetResult = {
  contractVersion: 'safe-demo-reset-v2';
  verifiedBoundary: {
    workerConfiguredMode: 'demo';
    workerLiveTradingEnabled: false;
    brokerConfiguredMode: 'demo';
    actualBrokerMode: 'demo';
  };
  cleared: {
    fastScalp: FastScalpDemoTransientReset;
    unifiedCandidate: UnifiedCandidateDemoTransientReset;
    rlDemo: RlDemoTransientReset;
    exitManager: DemoExitTransientReset;
  };
  researchSession: DemoResearchSessionReset;
  sessionEpoch: ResearchSessionEpoch;
  effectiveTradesTodayReset: true;
  effectiveTradesTodayBeforeReset: number;
  effectiveTradesTodayAfterReset: 0;
  effectiveConsecutiveLossesReset: true;
  effectiveConsecutiveLossesBeforeReset: number;
  effectiveConsecutiveLossesAfterReset: 0;
  rawBrokerHistoryPreserved: true;
  drawdownEvidencePreserved: true;
  dailyDrawdownReset: false;
  totalDrawdownReset: false;
  hardRiskGatesPreserved: true;
  /** Raw broker/account risk history was not erased or mutated. */
  resetRiskCounters: false;
  resetDurableIdempotency: false;
  preserved: string[];
};

export type SafeDemoResetDependencies = {
  env?: NodeJS.ProcessEnv;
  fetchFn?: typeof fetch;
  resetFastScalp?: () => FastScalpDemoTransientReset;
  resetUnifiedCandidate?: () => UnifiedCandidateDemoTransientReset;
  resetRlDemo?: () => RlDemoTransientReset;
  resetExitManager?: () => DemoExitTransientReset;
};

const explicitTrue = (value: unknown): boolean =>
  String(value ?? '').trim().toLowerCase() === 'true';

export function safeDemoResetEnvironmentReasons(
  env: NodeJS.ProcessEnv = process.env
): string[] {
  const reasons: string[] = [];
  if (String(env.TRADING_MODE ?? 'demo').trim().toLowerCase() !== 'demo') {
    reasons.push('SAFE_DEMO_RESET_CONFIGURED_DEMO_MODE_REQUIRED');
  }
  if (explicitTrue(env.LIVE_TRADING_ENABLED)) {
    reasons.push('SAFE_DEMO_RESET_REQUIRES_LIVE_DISABLED');
  }
  return reasons;
}

async function readTradingJson(
  env: NodeJS.ProcessEnv,
  fetchFn: typeof fetch,
  path: string,
  label: 'ACCOUNT' | 'POSITIONS'
): Promise<unknown> {
  const base = (env.TRADING_ENGINE_URL ?? 'http://localhost:5002').replace(/\/$/, '');
  const response = await fetchFn(`${base}${path}`, {
    headers: env.API_INTERNAL_SECRET
      ? { 'x-execution-secret': env.API_INTERNAL_SECRET }
      : undefined,
    signal: AbortSignal.timeout(8_000)
  });
  const payload = await response.json().catch(() => null) as unknown;
  if (!response.ok || payload === null) {
    const detail = payload && typeof payload === 'object' && 'detail' in payload
      ? String((payload as { detail?: unknown }).detail)
      : `HTTP_${response.status}`;
    throw new Error(`SAFE_DEMO_RESET_${label}_CHECK_FAILED:${detail}`);
  }
  return payload;
}

async function startDemoResearchSession(
  env: NodeJS.ProcessEnv,
  fetchFn: typeof fetch
): Promise<DemoResearchSessionReset> {
  const base = (env.TRADING_ENGINE_URL ?? 'http://localhost:5002').replace(/\/$/, '');
  const response = await fetchFn(`${base}/research/demo-session/reset`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      ...(env.API_INTERNAL_SECRET
        ? { 'x-execution-secret': env.API_INTERNAL_SECRET }
        : {})
    },
    body: JSON.stringify({ action: 'demo_session_reset' }),
    signal: AbortSignal.timeout(15_000)
  });
  const payload = await response.json().catch(() => null) as unknown;
  if (!response.ok || payload === null) {
    const detail = payload && typeof payload === 'object' && 'detail' in payload
      ? String((payload as { detail?: unknown }).detail)
      : `HTTP_${response.status}`;
    throw new Error(`SAFE_DEMO_RESET_RESEARCH_SESSION_FAILED:${detail}`);
  }
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    throw new Error('SAFE_DEMO_RESET_RESEARCH_SESSION_MALFORMED');
  }
  const value = payload as Record<string, unknown>;
  const epoch = value.sessionEpoch;
  const validEpoch = epoch && typeof epoch === 'object' && !Array.isArray(epoch)
    ? epoch as Record<string, unknown>
    : null;
  const validCounter = (candidate: unknown): candidate is number =>
    typeof candidate === 'number' && Number.isInteger(candidate) && candidate >= 0;
  if (
    value.contractVersion !== 'unified-demo-research-session-v1'
    || value.effectiveTradesTodayReset !== true
    || !validCounter(value.effectiveTradesTodayBeforeReset)
    || value.effectiveTradesTodayAfterReset !== 0
    || value.effectiveConsecutiveLossesReset !== true
    || !validCounter(value.effectiveConsecutiveLossesBeforeReset)
    || value.effectiveConsecutiveLossesAfterReset !== 0
    || value.rawBrokerHistoryPreserved !== true
    || value.drawdownEvidencePreserved !== true
    || value.dailyDrawdownReset !== false
    || value.totalDrawdownReset !== false
    || value.hardRiskGatesPreserved !== true
    || !validEpoch
    || typeof validEpoch.epochId !== 'string'
    || typeof validEpoch.startedAt !== 'string'
    || typeof validEpoch.auditHead !== 'string'
    || validEpoch.chainValid !== true
    || validEpoch.persisted !== true
  ) {
    throw new Error('SAFE_DEMO_RESET_RESEARCH_SESSION_MALFORMED');
  }
  return value as DemoResearchSessionReset;
}

/**
 * Start a durable Demo research epoch, then clear process-local retry state.
 *
 * This function deliberately cannot change runtime switches, erase broker or
 * database history, clear the execution ledger, alter a model status, or
 * manufacture fresh market/news data.  A new evaluation therefore passes
 * through every normal freshness, session, quality and risk gate again.
 */
export async function runSafeDemoTradingReset(
  dependencies: SafeDemoResetDependencies = {}
): Promise<SafeDemoResetResult> {
  const env = dependencies.env ?? process.env;
  const environmentReasons = safeDemoResetEnvironmentReasons(env);
  if (environmentReasons.length) throw new Error(environmentReasons.join(','));

  const fetchFn = dependencies.fetchFn ?? fetch;
  const [rawAccount, rawPositions] = await Promise.all([
    readTradingJson(env, fetchFn, '/account', 'ACCOUNT'),
    readTradingJson(env, fetchFn, '/positions', 'POSITIONS')
  ]);
  if (!rawAccount || typeof rawAccount !== 'object' || Array.isArray(rawAccount)) {
    throw new Error('SAFE_DEMO_RESET_ACCOUNT_MALFORMED');
  }
  const account = rawAccount as TradingAccount;
  if (account.available !== true) {
    throw new Error(`SAFE_DEMO_RESET_ACCOUNT_UNAVAILABLE:${account.reason ?? 'UNKNOWN'}`);
  }
  if (
    String(account.configured_mode ?? '').toLowerCase() !== 'demo'
    || String(account.trade_mode ?? '').toLowerCase() !== 'demo'
  ) {
    throw new Error('SAFE_DEMO_RESET_ACTUAL_MT5_DEMO_REQUIRED');
  }
  if (!Array.isArray(rawPositions)) {
    throw new Error('SAFE_DEMO_RESET_POSITIONS_MALFORMED');
  }
  if (rawPositions.length > 0) {
    throw new Error(`SAFE_DEMO_RESET_REQUIRES_NO_OPEN_POSITIONS:${rawPositions.length}`);
  }

  // The trading-engine endpoint is the authoritative mutation boundary.  It
  // repeats the configured/actual Demo and no-position checks under MT5's
  // process lock, then appends the hash-chained epoch to the durable ledger.
  const researchSession = await startDemoResearchSession(env, fetchFn);

  const fastScalp = (dependencies.resetFastScalp
    ?? resetFastScalpDemoTransientState)();
  const unifiedCandidate = (dependencies.resetUnifiedCandidate
    ?? resetUnifiedCandidateDemoTransientState)();
  const rlDemo = (dependencies.resetRlDemo
    ?? resetRlDemoTransientState)();
  const exitManager = (dependencies.resetExitManager
    ?? resetDemoExitTransientState)();

  return {
    contractVersion: 'safe-demo-reset-v2',
    verifiedBoundary: {
      workerConfiguredMode: 'demo',
      workerLiveTradingEnabled: false,
      brokerConfiguredMode: 'demo',
      actualBrokerMode: 'demo'
    },
    cleared: { fastScalp, unifiedCandidate, rlDemo, exitManager },
    researchSession,
    sessionEpoch: researchSession.sessionEpoch,
    effectiveTradesTodayReset: true,
    effectiveTradesTodayBeforeReset: researchSession.effectiveTradesTodayBeforeReset,
    effectiveTradesTodayAfterReset: 0,
    effectiveConsecutiveLossesReset: true,
    effectiveConsecutiveLossesBeforeReset:
      researchSession.effectiveConsecutiveLossesBeforeReset,
    effectiveConsecutiveLossesAfterReset: 0,
    rawBrokerHistoryPreserved: true,
    drawdownEvidencePreserved: true,
    dailyDrawdownReset: false,
    totalDrawdownReset: false,
    hardRiskGatesPreserved: true,
    resetRiskCounters: false,
    resetDurableIdempotency: false,
    preserved: [
      'broker_deals_positions_and_trade_history',
      'api_signals_orders_positions_trades_and_demo_experiences',
      'models_training_runs_predictions_feedback_and_quality_statuses',
      'execution_ledger_execution_ids_and_audit_chain',
      'raw_broker_trade_loss_and_drawdown_evidence',
      'research_session_epoch_append_only_hash_chain',
      'market_and_news_freshness_market_session_and_spread_gates',
      'model_quality_and_core_risk_gates',
      'live_trading_configuration_and_live_execution_block'
    ]
  };
}

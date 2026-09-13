import { createHash } from 'node:crypto';
import {
  brokerMinimumDistanceLineageFromPlan,
  type BrokerMinimumDistanceLineage
} from './broker-minimum-distance-lineage';

type Direction = 'buy' | 'sell';
type ModelStatus =
  | 'approved'
  | 'deployed'
  | 'evaluated'
  | 'approved_for_research'
  | 'trained_demo_candidate'
  | 'rejected_exploration'
  | 'rejected_learning_canary';

type TradingStrategy =
  | 'standard'
  | 'fast_scalp'
  | 'rl_demo'
  | 'unified_candidate'
  | 'unified_learning_canary';

type Tick = {
  available?: boolean;
  reason?: string;
  bid?: number;
  ask?: number;
  spreadPoints?: number;
  timestamp?: string;
};

type Account = {
  available?: boolean;
  trade_mode?: string;
  configured_mode?: string;
  reason?: string;
};

type RiskSnapshot = {
  available?: boolean;
  reason?: string;
  actualIsDemo?: boolean;
  dailyDrawdown?: number;
  totalDrawdown?: number;
  openPositions?: number;
  tradesToday?: number;
  consecutiveLosses?: number;
  rawConsecutiveLosses?: number;
  effectiveConsecutiveLosses?: number;
  timestamp?: string;
};

type OrderPlan = {
  accepted: boolean;
  blocked: boolean;
  block_reasons: string[];
  signal_id: string;
  symbol: string;
  broker_symbol?: string | null;
  direction: Direction;
  lot?: number | null;
  entry_price?: number | null;
  stop_loss?: number | null;
  take_profit?: number | null;
  spread_points?: number | null;
  risk_budget?: number | null;
  estimated_stop_risk?: number | null;
  effective_risk_reward?: number | null;
  execution_plan_contract_version?: string | null;
  planned_risk_distance?: number | null;
  planned_target_distance?: number | null;
  broker_minimum_distance_lineage?: Record<string, unknown> | null;
  model_version: string;
  model_status: ModelStatus;
  confidence: number;
  strategy?: TradingStrategy;
};

type RiskDecision = {
  allowed: boolean;
  reasons: string[];
  authorization?: {
    token: string;
    executionId: string;
    riskDecisionId: string;
    policyVersion: string;
    issuedAt: string;
    expiresAt: string;
    requestHash: string;
  };
};

type OrderResponse = {
  accepted: boolean;
  blocked: boolean;
  block_reasons: string[];
  mt5_response?: Record<string, unknown> | null;
  execution_id?: string | null;
  idempotent_replay?: boolean;
  reconciliation_status?: 'not_started' | 'confirmed' | 'recovered' | 'uncertain' | 'rejected';
  audit_lineage?: Record<string, unknown> | null;
};

type ExecutionLineage = {
  executionId: string;
  riskDecisionId?: string;
  riskPolicyVersion?: string;
  riskAuthorizationHash?: string;
  requestFingerprint?: string;
  brokerMinimumDistanceLineage?: BrokerMinimumDistanceLineage;
};

export type TradingExecutionInput = {
  signalId: string;
  symbol: string;
  direction: Direction;
  confidence: number;
  prediction: -1 | 0 | 1;
  atr: number;
  riskDistance?: number;
  targetDistance?: number;
  executionPlanContractVersion?: string;
  signalTimestamp: string;
  modelVersion: string;
  modelStatus: ModelStatus;
  isNewsBlackout: boolean;
  newsDataAgeSeconds?: number;
  strategy?: TradingStrategy;
  trainingSymbol?: string;
  coordinatorBundleId?: string;
  sourceModelVersions?: Record<string, string>;
  sourceModelVersionsHash?: string;
  decisionKey?: string;
  featureVectorHash?: string;
  stateVersion?: string;
  featureCount?: number;
  trainingScopeContract?: string;
  experienceUse?: 'explicit_tagged_experience_only';
};

export type TradingExecutionResult = {
  status: 'skipped' | 'blocked' | 'rejected' | 'filled';
  reasons: string[];
};

export type TradingRiskPreflightResult = {
  allowed: boolean;
  reasons: string[];
};

const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const tradingBase = (): string => (process.env.TRADING_ENGINE_URL ?? 'http://localhost:5002').replace(/\/$/, '');
const internalSecret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const enabled = (): boolean =>
  (process.env.AUTO_TRADE_ENABLED ?? 'false').toLowerCase() === 'true'
  && (process.env.SIGNAL_ONLY_MODE ?? 'true').toLowerCase() === 'false';
const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const unique = (values: string[]): string[] => [...new Set(values.filter(Boolean))];

export function mt5ExecutionComment(strategy: TradingExecutionInput['strategy'], signalId: string): string {
  const prefix = strategy === 'fast_scalp'
    ? 'fs'
    : strategy === 'rl_demo'
      ? 'rl'
      : strategy === 'unified_learning_canary'
        ? 'lc'
      : strategy === 'unified_candidate'
        ? 'u5'
        : 'ai';
  const suffix = signalId
    .replace(/[^a-zA-Z0-9]/g, '')
    .slice(-12) || 'unknown';
  // Some MT5 bridges persist only 16 characters even when a longer request
  // comment is accepted. Keep a compact strategy tag so 48 bits of the
  // execution digest survive instead of only three hexadecimal characters.
  return `${prefix}-${suffix}`.slice(0, 16);
}

export function canonicalUnifiedSourceModelVersions(
  value: Record<string, string> | undefined
): Record<'unified5m' | 'unified15m' | 'unified30m', string> | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const keys = Object.keys(value).sort();
  const expected = ['unified15m', 'unified30m', 'unified5m'];
  if (keys.join('\u001f') !== expected.join('\u001f')) return null;
  if (keys.some((key) => typeof value[key] !== 'string' || !value[key]!.trim() || value[key]!.length > 200)) return null;
  return Object.fromEntries(keys.map((key) => [key, value[key]!.trim()])) as Record<'unified5m' | 'unified15m' | 'unified30m', string>;
}

export function unifiedSourceModelVersionsHash(
  value: Record<string, string> | undefined
): string | null {
  const canonical = canonicalUnifiedSourceModelVersions(value);
  return canonical
    ? createHash('sha256').update(JSON.stringify(canonical)).digest('hex')
    : null;
}

export function unifiedLearningCanaryLineageReasons(
  input: Pick<TradingExecutionInput,
    | 'symbol'
    | 'modelVersion'
    | 'trainingSymbol'
    | 'coordinatorBundleId'
    | 'sourceModelVersions'
    | 'sourceModelVersionsHash'
    | 'decisionKey'
    | 'featureVectorHash'
    | 'stateVersion'
    | 'featureCount'
    | 'trainingScopeContract'
    | 'experienceUse'>
): string[] {
  const reasons: string[] = [];
  if (input.trainingSymbol !== input.symbol.toUpperCase()) reasons.push('UNIFIED_LEARNING_CANARY_TRAINING_SYMBOL_MISMATCH');
  if (!input.coordinatorBundleId || input.coordinatorBundleId !== input.modelVersion) reasons.push('UNIFIED_LEARNING_CANARY_BUNDLE_ALIAS_MISMATCH');
  const expectedSourceHash = unifiedSourceModelVersionsHash(input.sourceModelVersions);
  if (!expectedSourceHash) reasons.push('UNIFIED_LEARNING_CANARY_SOURCE_MODELS_INVALID');
  else if (input.sourceModelVersionsHash !== expectedSourceHash) reasons.push('UNIFIED_LEARNING_CANARY_SOURCE_MODELS_HASH_MISMATCH');
  if (!input.decisionKey) reasons.push('UNIFIED_LEARNING_CANARY_DECISION_KEY_REQUIRED');
  if (!/^[a-f0-9]{64}$/.test(input.featureVectorHash ?? '')) reasons.push('UNIFIED_LEARNING_CANARY_FEATURE_VECTOR_HASH_REQUIRED');
  if (input.stateVersion !== 'unified-market-v7') reasons.push('UNIFIED_LEARNING_CANARY_STATE_VERSION_MISMATCH');
  if (input.featureCount !== 242) reasons.push('UNIFIED_LEARNING_CANARY_FEATURE_COUNT_MISMATCH');
  if (input.trainingScopeContract !== 'single-symbol-supervised-v1') reasons.push('UNIFIED_LEARNING_CANARY_TRAINING_SCOPE_MISMATCH');
  if (input.experienceUse !== 'explicit_tagged_experience_only') reasons.push('UNIFIED_LEARNING_CANARY_EXPERIENCE_TAG_REQUIRED');
  return unique(reasons);
}

export function executionIdForSignal(signalId: string): string {
  const digest = createHash('sha256').update(`execution-v1\u0000${signalId}`, 'utf8').digest('hex');
  return `exec_v1_${digest.slice(0, 32)}`;
}

async function readJson<T>(response: Response): Promise<T> {
  const payload = await response.json().catch(() => null) as T | { detail?: unknown; error?: unknown } | null;
  if (!response.ok || payload === null) {
    const errorPayload = payload && typeof payload === 'object' ? payload as Record<string, unknown> : {};
    const detail = String(errorPayload.detail ?? errorPayload.error ?? `HTTP_${response.status}`);
    throw new Error(detail);
  }
  return payload as T;
}

async function getTrading<T>(path: string, protectedEndpoint = false): Promise<T> {
  const response = await fetch(`${tradingBase()}${path}`, {
    headers: protectedEndpoint ? { 'x-execution-secret': internalSecret() } : undefined,
    signal: AbortSignal.timeout(30_000)
  });
  return readJson<T>(response);
}

async function postTrading<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(`${tradingBase()}${path}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'x-execution-secret': internalSecret() },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(30_000)
  });
  return readJson<T>(response);
}

async function reconcileExecution(executionId: string): Promise<OrderResponse> {
  let response: OrderResponse | undefined;
  // A few MT5 bridges acknowledge TRADE_RETCODE_DONE before their position
  // table becomes readable.  Retry reconciliation only; never resend the
  // order.  The execution ledger keeps this path idempotent.
  for (const delayMs of [0, 150, 350, 750]) {
    if (delayMs > 0) await new Promise<void>((resolve) => setTimeout(resolve, delayMs));
    response = await postTrading<OrderResponse>(
      '/execution/reconcile',
      { execution_id: executionId }
    );
    if (response.reconciliation_status !== 'uncertain') return response;
  }
  return response as OrderResponse;
}

async function postApi<T>(path: string, body: unknown, internal = false): Promise<T> {
  const response = await fetch(`${apiBase()}/v1${path}`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      ...(internal ? { 'x-internal-secret': internalSecret() } : {})
    },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(30_000)
  });
  const payload = await readJson<{ success?: boolean; data?: T; error?: string | null }>(response);
  if (!payload.success || payload.data === undefined) throw new Error(payload.error ?? 'API_RESPONSE_INVALID');
  return payload.data;
}

async function recordExecution(
  input: TradingExecutionInput,
  status: 'blocked' | 'rejected' | 'filled',
  reasons: string[],
  plan: Record<string, unknown>,
  response?: Record<string, unknown>,
  lineage?: ExecutionLineage
): Promise<void> {
  await postApi('/execution/record', {
    signalId: input.signalId,
    symbol: input.symbol,
    direction: input.direction,
    accountMode: (process.env.TRADING_MODE ?? 'demo').toLowerCase() === 'live' ? 'live' : 'demo',
    status,
    modelVersion: input.modelVersion,
    modelStatus: input.modelStatus,
    strategy: input.strategy ?? 'standard',
    trainingSymbol: input.trainingSymbol,
    coordinatorBundleId: input.coordinatorBundleId,
    sourceModelVersions: input.sourceModelVersions,
    sourceModelVersionsHash: input.sourceModelVersionsHash,
    decisionKey: input.decisionKey,
    featureVectorHash: input.featureVectorHash,
    stateVersion: input.stateVersion,
    featureCount: input.featureCount,
    trainingScopeContract: input.trainingScopeContract,
    experienceUse: input.experienceUse,
    blockReasons: unique(reasons),
    plan,
    response,
    ...lineage
  }, true);
}

function timestampAgeSeconds(value: string | undefined): number {
  if (!value) return Number.POSITIVE_INFINITY;
  const timestamp = new Date(value).getTime();
  return Number.isFinite(timestamp) ? Math.max(0, (Date.now() - timestamp) / 1_000) : Number.POSITIVE_INFINITY;
}

/**
 * Read-only admission check for the Unified direct-Demo lane.
 *
 * The coordinator calls this before it creates a Signal or an Execution
 * record.  Policy remains owned by the API `/risk/check` endpoint; this
 * helper only supplies the current broker snapshot and the already-computed
 * candidate plan geometry.  The normal signed `/risk/authorize` and MT5
 * `/order/check` gates still run immediately before an order is sent, so this
 * is a noise-reduction preflight rather than an authorization (and cannot be
 * used to bypass a TOCTOU change in account/risk state).
 */
export async function preflightUnifiedCandidateSignal(
  input: Omit<TradingExecutionInput, 'signalId'>
): Promise<TradingRiskPreflightResult> {
  if (input.strategy !== 'unified_candidate' && input.strategy !== 'unified_learning_canary') {
    return { allowed: false, reasons: ['UNIFIED_CANDIDATE_PREFLIGHT_STRATEGY_REQUIRED'] };
  }
  if (input.strategy === 'unified_learning_canary') {
    const lineageReasons = unifiedLearningCanaryLineageReasons(input);
    if (lineageReasons.length) return { allowed: false, reasons: lineageReasons };
  }

  try {
    const [tick, snapshot] = await Promise.all([
      getTrading<Tick>(`/tick?symbol=${encodeURIComponent(input.symbol)}`),
      getTrading<RiskSnapshot>(`/risk-snapshot?strategy=${encodeURIComponent(input.strategy)}`, true)
    ]);
    const availabilityReasons: string[] = [];
    if (!tick.available) availabilityReasons.push(tick.reason ?? 'MARKET_TICK_UNAVAILABLE');
    if (!snapshot.available) availabilityReasons.push(snapshot.reason ?? 'RISK_SNAPSHOT_UNAVAILABLE');
    if (!snapshot.timestamp || !Number.isFinite(new Date(snapshot.timestamp).getTime())) {
      availabilityReasons.push('RISK_SNAPSHOT_TIMESTAMP_INVALID');
    }
    const marketDataAgeSeconds = timestampAgeSeconds(tick.timestamp);
    if (!Number.isFinite(marketDataAgeSeconds)) availabilityReasons.push('MARKET_TICK_TIMESTAMP_INVALID');

    const entryPrice = input.direction === 'buy'
      ? finite(tick.ask)
      : finite(tick.bid);
    const requestedRiskDistance = finite(input.riskDistance);
    const requestedTargetDistance = finite(input.targetDistance);
    const riskDistance = requestedRiskDistance > 0
      ? requestedRiskDistance
      : finite(input.atr) * .75;
    const targetDistance = requestedTargetDistance > 0
      ? requestedTargetDistance
      : finite(input.atr) * 1.5;
    if (entryPrice <= 0) availabilityReasons.push('MARKET_ENTRY_PRICE_UNAVAILABLE');
    if (riskDistance <= 0) availabilityReasons.push('RISK_DISTANCE_UNAVAILABLE');
    if (targetDistance <= 0) availabilityReasons.push('TARGET_DISTANCE_UNAVAILABLE');
    if (availabilityReasons.length) {
      return { allowed: false, reasons: unique(availabilityReasons) };
    }

    const stopLoss = input.direction === 'buy'
      ? entryPrice - riskDistance
      : entryPrice + riskDistance;
    const takeProfit = input.direction === 'buy'
      ? entryPrice + targetDistance
      : entryPrice - targetDistance;
    if (stopLoss <= 0 || takeProfit <= 0) {
      return { allowed: false, reasons: ['PREFLIGHT_ORDER_GEOMETRY_INVALID'] };
    }

    const newsRequired = (process.env.NEWS_REQUIRED_FOR_TRADING ?? 'false').toLowerCase() === 'true';
    const risk = await postApi<RiskDecision>('/risk/check', {
      symbol: input.symbol,
      direction: input.direction,
      strategy: input.strategy,
      modelStatus: input.modelStatus,
      trainingSymbol: input.trainingSymbol,
      coordinatorBundleId: input.coordinatorBundleId,
      sourceModelVersionsHash: input.sourceModelVersionsHash,
      decisionKey: input.decisionKey,
      featureVectorHash: input.featureVectorHash,
      stateVersion: input.stateVersion,
      featureCount: input.featureCount,
      trainingScopeContract: input.trainingScopeContract,
      confidence: input.confidence,
      aiConfidence: input.confidence,
      spreadPoints: Math.max(0, finite(tick.spreadPoints)),
      entryPrice,
      stopLoss,
      takeProfit,
      dailyDrawdown: finite(snapshot.dailyDrawdown),
      totalDrawdown: finite(snapshot.totalDrawdown),
      actualIsDemo: snapshot.actualIsDemo === true,
      openPositions: finite(snapshot.openPositions),
      tradesToday: finite(snapshot.tradesToday),
      // The broker snapshot owns the cooldown calculation. Supplying its
      // effective value keeps the preflight and final authorization on the
      // same existing API policy without reimplementing cooldown rules here.
      consecutiveLosses: finite(
        snapshot.effectiveConsecutiveLosses,
        finite(snapshot.consecutiveLosses)
      ),
      marketDataAgeSeconds,
      newsDataAgeSeconds: input.newsDataAgeSeconds,
      isNewsBlackout: input.isNewsBlackout,
      newsRequired,
      isMartingale: false,
      isGrid: false
    });
    return {
      allowed: risk.allowed === true,
      reasons: risk.allowed === true
        ? []
        : unique(risk.reasons?.length ? risk.reasons : ['API_RISK_PREFLIGHT_REJECTED'])
    };
  } catch (error) {
    return {
      allowed: false,
      reasons: [error instanceof Error
        ? `RISK_PREFLIGHT_UNAVAILABLE:${error.message}`
        : 'RISK_PREFLIGHT_UNAVAILABLE']
    };
  }
}

function orderBody(
  input: TradingExecutionInput,
  plan: OrderPlan,
  marketDataAgeSeconds: number,
  newsRequired: boolean,
  authorization: NonNullable<RiskDecision['authorization']>,
  executionComment: string
): Record<string, unknown> {
  return {
    execution_id: authorization.executionId,
    signal_id: input.signalId,
    symbol: input.symbol,
    direction: input.direction,
    lot: plan.lot,
    entry_type: 'market',
    stop_loss: plan.stop_loss,
    take_profit: plan.take_profit,
    risk_distance: plan.planned_risk_distance,
    target_distance: plan.planned_target_distance,
    execution_plan_contract_version:
      plan.execution_plan_contract_version,
    confidence: input.confidence,
    model_version: input.modelVersion,
    model_status: input.modelStatus,
    risk_check_passed: true,
    risk_authorization: authorization.token,
    is_news_blackout: input.isNewsBlackout,
    market_data_age_seconds: marketDataAgeSeconds,
    news_data_age_seconds: input.newsDataAgeSeconds,
    news_required: newsRequired,
    strategy: input.strategy ?? 'standard',
    training_symbol: input.trainingSymbol,
    coordinator_bundle_id: input.coordinatorBundleId,
    source_model_versions: input.sourceModelVersions,
    source_model_versions_hash: input.sourceModelVersionsHash,
    decision_key: input.decisionKey,
    feature_vector_hash: input.featureVectorHash,
    state_version: input.stateVersion,
    feature_count: input.featureCount,
    training_scope_contract: input.trainingScopeContract,
    experience_use: input.experienceUse,
    // Keep well below the broker/Python binding's comment boundary. The
    // strategy prefix is required by the exit worker; the suffix is auditable.
    comment: executionComment
  };
}

export async function executeTradingSignal(input: TradingExecutionInput): Promise<TradingExecutionResult> {
  const executionId = executionIdForSignal(input.signalId);
  const executionComment = mt5ExecutionComment(input.strategy, executionId);
  let lineage: ExecutionLineage = { executionId };
  if (!enabled()) return { status: 'skipped', reasons: ['AUTOMATED_EXECUTION_NOT_ENABLED'] };
  // The old Fast/Standard/RL callers do not share the unified market state
  // contract. Keep a non-runtime-editable lock so a dashboard setting cannot
  // accidentally resurrect those order loops during the redesign.
  if ((process.env.LEGACY_EXECUTION_LOCK ?? 'true').toLowerCase() === 'true'
    && input.strategy !== 'unified_candidate'
    && input.strategy !== 'unified_learning_canary') {
    return { status: 'skipped', reasons: ['LEGACY_EXECUTION_LOCKED_UNIFIED_COORDINATOR_REQUIRED'] };
  }
  if (input.strategy === 'fast_scalp' && (process.env.FAST_SCALP_ENABLED ?? 'true').toLowerCase() !== 'true') {
    return { status: 'skipped', reasons: ['FAST_SCALP_DISABLED'] };
  }
  if (input.strategy === 'fast_scalp' && (process.env.LEGACY_FAST_SCALP_EXECUTION_ENABLED ?? 'false').toLowerCase() !== 'true') {
    return { status: 'skipped', reasons: ['LEGACY_FAST_SCALP_EXECUTION_DISABLED_DURING_REDESIGN'] };
  }
  if ((!input.strategy || input.strategy === 'standard') && (process.env.LEGACY_STANDARD_EXECUTION_ENABLED ?? 'false').toLowerCase() !== 'true') {
    return { status: 'skipped', reasons: ['LEGACY_STANDARD_EXECUTION_DISABLED_DURING_REDESIGN'] };
  }
  if (input.strategy === 'rl_demo') {
    const reasons: string[] = [];
    if ((process.env.RL_DEMO_EXECUTION_ENABLED ?? 'false').toLowerCase() !== 'true') reasons.push('RL_DEMO_EXECUTION_DISABLED');
    if ((process.env.TRADING_MODE ?? 'demo').toLowerCase() !== 'demo') reasons.push('RL_DEMO_MODE_REQUIRED');
    if ((process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() === 'true') reasons.push('RL_DEMO_REQUIRES_LIVE_DISABLED');
    const explorationAllowed = (process.env.RL_DEMO_ALLOW_REJECTED_EXPLORATION ?? 'false').toLowerCase() === 'true';
    if (!['evaluated', 'approved_for_research'].includes(input.modelStatus) && !(explorationAllowed && input.modelStatus === 'rejected_exploration')) reasons.push('RL_POLICY_NOT_EVALUATED');
    if (reasons.length) return { status: 'blocked', reasons };
  }
  if (input.strategy === 'unified_learning_canary') {
    const reasons = unifiedLearningCanaryLineageReasons(input);
    if ((process.env.UNIFIED_LEARNING_CANARY_ENABLED ?? 'false').toLowerCase() !== 'true') reasons.push('UNIFIED_LEARNING_CANARY_DISABLED');
    if (input.modelStatus !== 'rejected_learning_canary') reasons.push('UNIFIED_LEARNING_CANARY_STATUS_REQUIRED');
    if ((process.env.TRADING_MODE ?? 'demo').toLowerCase() !== 'demo') reasons.push('UNIFIED_LEARNING_CANARY_DEMO_MODE_REQUIRED');
    if ((process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() === 'true') reasons.push('UNIFIED_LEARNING_CANARY_REQUIRES_LIVE_DISABLED');
    if (!reasons.length) {
      try {
        const account = await getTrading<Account>('/account');
        if (!account.available) reasons.push(account.reason ?? 'MT5_ACCOUNT_UNAVAILABLE');
        if (account.trade_mode !== 'demo' || account.configured_mode !== 'demo') reasons.push('MT5_DEMO_ACCOUNT_REQUIRED');
      } catch {
        reasons.push('MT5_DEMO_ACCOUNT_CHECK_FAILED');
      }
    }
    if (reasons.length) {
      await recordExecution(input, 'blocked', unique(reasons), {}, undefined, lineage).catch(() => undefined);
      return { status: 'blocked', reasons: unique(reasons) };
    }
  } else if (input.strategy === 'unified_candidate') {
    const reasons: string[] = [];
    if ((process.env.UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED ?? 'false').toLowerCase() !== 'true') reasons.push('UNIFIED_CANDIDATE_DEMO_DIRECT_DISABLED');
    if ((process.env.UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED ?? 'false').toLowerCase() !== 'true') reasons.push('UNIFIED_CANDIDATE_DEMO_EXECUTION_DISABLED');
    if (input.modelStatus === 'rejected_exploration') {
      reasons.push('UNIFIED_CANDIDATE_REJECTED_EXECUTION_FORBIDDEN');
    }
    if (input.modelStatus !== 'trained_demo_candidate') {
      reasons.push('UNIFIED_CANDIDATE_QUALITY_PASSED_STATUS_REQUIRED');
    }
    if ((process.env.TRADING_MODE ?? 'demo').toLowerCase() !== 'demo') reasons.push('UNIFIED_CANDIDATE_DEMO_MODE_REQUIRED');
    if ((process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() === 'true') reasons.push('UNIFIED_CANDIDATE_REQUIRES_LIVE_DISABLED');
    if (!reasons.length) {
      try {
        const account = await getTrading<Account>('/account');
        if (!account.available) reasons.push(account.reason ?? 'MT5_ACCOUNT_UNAVAILABLE');
        if (account.trade_mode !== 'demo' || account.configured_mode !== 'demo') reasons.push('MT5_DEMO_ACCOUNT_REQUIRED');
      } catch {
        reasons.push('MT5_DEMO_ACCOUNT_CHECK_FAILED');
      }
    }
    if (reasons.length) {
      await recordExecution(input, 'blocked', unique(reasons), {}, undefined, lineage).catch(() => undefined);
      return { status: 'blocked', reasons: unique(reasons) };
    }
  } else if (input.strategy === 'fast_scalp' && input.modelStatus === 'rejected_exploration') {
    const reasons: string[] = [];
    if ((process.env.FAST_SCALP_DEMO_EXPLORATION_ENABLED ?? 'false').toLowerCase() !== 'true') reasons.push('FAST_SCALP_DEMO_EXPLORATION_DISABLED');
    if ((process.env.TRADING_MODE ?? 'demo').toLowerCase() !== 'demo') reasons.push('FAST_SCALP_DEMO_MODE_REQUIRED');
    if ((process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() === 'true') reasons.push('FAST_SCALP_DEMO_REQUIRES_LIVE_DISABLED');
    if (!reasons.length) {
      try {
        const account = await getTrading<Account>('/account');
        if (!account.available) reasons.push(account.reason ?? 'MT5_ACCOUNT_UNAVAILABLE');
        if (account.trade_mode !== 'demo' || account.configured_mode !== 'demo') reasons.push('MT5_DEMO_ACCOUNT_REQUIRED');
      } catch {
        reasons.push('MT5_DEMO_ACCOUNT_CHECK_FAILED');
      }
    }
    if (reasons.length) {
      await recordExecution(input, 'blocked', unique(reasons), {}, undefined, lineage).catch(() => undefined);
      return { status: 'blocked', reasons: unique(reasons) };
    }
  } else if (input.modelStatus === 'rejected_exploration' && input.strategy !== 'rl_demo') {
    return { status: 'blocked', reasons: ['REJECTED_EXPLORATION_STRATEGY_NOT_ALLOWED'] };
  } else if (input.modelStatus === 'rejected_learning_canary') {
    return { status: 'blocked', reasons: ['LEARNING_CANARY_STATUS_STRATEGY_MISMATCH'] };
  }

  const expectedPrediction = input.direction === 'buy' ? 1 : -1;
  const localReasons: string[] = [];
  if (input.prediction !== expectedPrediction) localReasons.push('MODEL_DIRECTION_DOES_NOT_CONFIRM_SIGNAL');
  if (!Number.isFinite(input.atr) || input.atr <= 0) localReasons.push('ATR_UNAVAILABLE');
  const signalAgeSeconds = timestampAgeSeconds(input.signalTimestamp);
  const maxSignalAgeSeconds = input.strategy === 'fast_scalp'
    ? Math.max(5, Number.parseInt(process.env.FAST_SCALP_MAX_SIGNAL_AGE_SECONDS ?? '20', 10) || 20)
    : input.strategy === 'rl_demo'
      ? Math.max(60, Number.parseInt(process.env.RL_DEMO_MAX_SIGNAL_AGE_SECONDS ?? '900', 10) || 900)
      : input.strategy === 'unified_candidate' || input.strategy === 'unified_learning_canary'
        ? Math.max(15, Number.parseInt(process.env.UNIFIED_CANDIDATE_DEMO_MAX_SIGNAL_AGE_SECONDS ?? '90', 10) || 90)
      : Math.max(60, Number.parseInt(process.env.MAX_SIGNAL_CANDLE_AGE_SECONDS ?? '1800', 10) || 1_800);
  if (signalAgeSeconds > maxSignalAgeSeconds) localReasons.push('SIGNAL_CANDLE_STALE');
  if (localReasons.length) {
    await recordExecution(input, 'blocked', localReasons, { signal_age_seconds: signalAgeSeconds }, undefined, lineage).catch(() => undefined);
    return { status: 'blocked', reasons: localReasons };
  }

  try {
    const [tick, snapshot] = await Promise.all([
      getTrading<Tick>(`/tick?symbol=${encodeURIComponent(input.symbol)}`),
      getTrading<RiskSnapshot>(
        `/risk-snapshot?strategy=${encodeURIComponent(input.strategy ?? 'standard')}`,
        true
      )
    ]);
    const availabilityReasons: string[] = [];
    if (!tick.available) availabilityReasons.push(tick.reason ?? 'MARKET_TICK_UNAVAILABLE');
    if (!snapshot.available) availabilityReasons.push(snapshot.reason ?? 'RISK_SNAPSHOT_UNAVAILABLE');
    if (!snapshot.timestamp || !Number.isFinite(new Date(snapshot.timestamp).getTime())) {
      availabilityReasons.push('RISK_SNAPSHOT_TIMESTAMP_INVALID');
    }
    const marketDataAgeSeconds = timestampAgeSeconds(tick.timestamp);
    if (availabilityReasons.length) {
      await recordExecution(input, 'blocked', availabilityReasons, { market_data_age_seconds: marketDataAgeSeconds }, undefined, lineage).catch(() => undefined);
      return { status: 'blocked', reasons: availabilityReasons };
    }

    const newsRequired = (process.env.NEWS_REQUIRED_FOR_TRADING ?? 'false').toLowerCase() === 'true';
    const plan = await postTrading<OrderPlan>('/order/plan', {
      signal_id: input.signalId,
      symbol: input.symbol,
      direction: input.direction,
      atr: input.atr,
      risk_distance: input.riskDistance,
      target_distance: input.targetDistance,
      execution_plan_contract_version:
        input.executionPlanContractVersion,
      confidence: input.confidence,
      model_version: input.modelVersion,
      model_status: input.modelStatus,
      strategy: input.strategy ?? 'standard',
      training_symbol: input.trainingSymbol,
      coordinator_bundle_id: input.coordinatorBundleId,
      source_model_versions: input.sourceModelVersions,
      source_model_versions_hash: input.sourceModelVersionsHash,
      decision_key: input.decisionKey,
      feature_vector_hash: input.featureVectorHash,
      state_version: input.stateVersion,
      feature_count: input.featureCount,
      training_scope_contract: input.trainingScopeContract,
      experience_use: input.experienceUse,
      is_news_blackout: input.isNewsBlackout,
      market_data_age_seconds: marketDataAgeSeconds,
      news_data_age_seconds: input.newsDataAgeSeconds,
      news_required: newsRequired
    });
    const brokerMinimumDistanceLineage =
      brokerMinimumDistanceLineageFromPlan(plan);
    lineage = {
      ...lineage,
      ...(brokerMinimumDistanceLineage
        ? { brokerMinimumDistanceLineage }
        : {})
    };
    if (plan.blocked || !plan.accepted || !plan.lot || !plan.stop_loss || !plan.take_profit) {
      const reasons = unique([
        ...(plan.block_reasons ?? []),
        ...(!plan.lot || !plan.stop_loss || !plan.take_profit ? ['ORDER_PLAN_INCOMPLETE'] : [])
      ]);
      await recordExecution(input, 'blocked', reasons, plan as unknown as Record<string, unknown>, undefined, lineage);
      return { status: 'blocked', reasons };
    }

    const accountMode = (process.env.TRADING_MODE ?? 'demo').toLowerCase() === 'live' ? 'live' : 'demo';
    const risk = await postApi<RiskDecision>('/risk/authorize', {
      executionId,
      signalId: input.signalId,
      symbol: input.symbol,
      direction: input.direction,
      lot: plan.lot,
      modelVersion: input.modelVersion,
      trainingSymbol: input.trainingSymbol,
      coordinatorBundleId: input.coordinatorBundleId,
      sourceModelVersionsHash: input.sourceModelVersionsHash,
      decisionKey: input.decisionKey,
      featureVectorHash: input.featureVectorHash,
      stateVersion: input.stateVersion,
      featureCount: input.featureCount,
      trainingScopeContract: input.trainingScopeContract,
      confidence: input.confidence,
      aiConfidence: input.confidence,
      spreadPoints: finite(plan.spread_points),
      entryPrice: finite(plan.entry_price),
      stopLoss: plan.stop_loss,
      takeProfit: plan.take_profit,
      dailyDrawdown: finite(snapshot.dailyDrawdown),
      totalDrawdown: finite(snapshot.totalDrawdown),
      actualIsDemo: snapshot.actualIsDemo === true,
      openPositions: finite(snapshot.openPositions),
      tradesToday: finite(snapshot.tradesToday),
      // The trading engine keeps the raw streak for telemetry and exposes a
      // cooldown-adjusted value only for the verified Unified Demo lane.
      // API risk must consume the same effective value or it would re-block a
      // candidate that the MT5 boundary correctly admitted after cooldown.
      consecutiveLosses: input.strategy === 'unified_candidate' || input.strategy === 'unified_learning_canary'
        ? finite(
            snapshot.effectiveConsecutiveLosses,
            finite(snapshot.consecutiveLosses)
          )
        : finite(snapshot.consecutiveLosses),
      marketDataAgeSeconds,
      newsDataAgeSeconds: input.newsDataAgeSeconds,
      isNewsBlackout: input.isNewsBlackout,
      newsRequired,
      strategy: input.strategy ?? 'standard',
      modelStatus: input.modelStatus,
      accountMode,
      executionComment,
      riskSnapshotTimestamp: snapshot.timestamp,
      isMartingale: false,
      isGrid: false
    }, true);
    if (!risk.allowed || !risk.authorization) {
      const reasons = unique([
        ...(risk.reasons ?? ['API_RISK_CHECK_REJECTED']),
        ...(!risk.authorization && risk.allowed ? ['SIGNED_RISK_AUTHORIZATION_MISSING'] : [])
      ]);
      await recordExecution(input, 'blocked', reasons, plan as unknown as Record<string, unknown>, undefined, lineage);
      return { status: 'blocked', reasons };
    }
    lineage = {
      ...lineage,
      executionId,
      riskDecisionId: risk.authorization.riskDecisionId,
      riskPolicyVersion: risk.authorization.policyVersion,
      riskAuthorizationHash: createHash('sha256').update(risk.authorization.token).digest('hex'),
      requestFingerprint: risk.authorization.requestHash
    };

    const request = orderBody(input, plan, marketDataAgeSeconds, newsRequired, risk.authorization, executionComment);
    const checked = await postTrading<OrderResponse>('/order/check', request);
    if (checked.blocked || !checked.accepted) {
      const reasons = unique(checked.block_reasons ?? ['MT5_ORDER_CHECK_REJECTED']);
      await recordExecution(input, 'rejected', reasons, plan as unknown as Record<string, unknown>, checked as unknown as Record<string, unknown>, lineage);
      return { status: 'rejected', reasons };
    }

    let sent = await postTrading<OrderResponse>('/order/send', request);
    if (sent.reconciliation_status === 'uncertain') {
      sent = await reconcileExecution(executionId);
    }
    const status = sent.accepted && !sent.blocked ? 'filled' : 'rejected';
    const reasons = status === 'filled' ? [] : unique(sent.block_reasons ?? ['MT5_ORDER_REJECTED']);
    await recordExecution(input, status, reasons, plan as unknown as Record<string, unknown>, sent as unknown as Record<string, unknown>, lineage);
    return { status, reasons };
  } catch (error) {
    const reasons = [error instanceof Error ? `EXECUTION_PIPELINE_ERROR:${error.message}` : 'EXECUTION_PIPELINE_ERROR'];
    await recordExecution(input, 'blocked', reasons, {}, undefined, lineage).catch(() => undefined);
    return { status: 'blocked', reasons };
  }
}

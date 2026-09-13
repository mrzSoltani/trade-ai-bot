import { executeTradingSignal } from './trading-execution';
import { recordDemoExperience } from './demo-experience';

type ApiEnvelope<T> = { success?: boolean; data?: T; error?: string | null };
type Policy = {
  policyVersion: string;
  algorithm: 'ppo' | 'dqn';
  status: 'evaluated' | 'approved_for_research' | 'rejected';
  explorationOnly?: boolean;
  qualifiedForLive?: boolean;
  trainingConfig?: { featureCount?: number; featureNames?: string[] };
};
type DatasetRow = { timestamp: string; symbol: string; price: number; atr: number; features: number[]; transactionCost: number; isNewsBlackout: boolean };
type Dataset = { featureNames: string[]; rows: DatasetRow[] };
type Position = { ticket?: number; symbol?: string; volume?: number; price_open?: number; price_current?: number; profit?: number; magic?: number; type?: number; comment?: string; time?: number; time_msc?: number };
type Account = { available?: boolean; trade_mode?: string; balance?: number; equity?: number };
type RiskSnapshot = { available?: boolean; dailyDrawdown?: number; totalDrawdown?: number };
type Prediction = { policy_version: string; algorithm: 'ppo' | 'dqn'; action: number; action_name: 'hold' | 'target_long' | 'target_short' | 'target_flat' | 'reduce_half'; confidence: number; probabilities: Record<string, number>; status: 'evaluated' | 'approved_for_research' | 'rejected' };
type GeneratedSignal = { signal_id: string; direction: 'buy' | 'sell' | 'wait' | 'no_trade'; confidence: number };
type OrderResponse = { accepted?: boolean; blocked?: boolean; block_reasons?: string[]; mt5_response?: Record<string, unknown> | null };

export type RlDemoCycleResult = {
  status: 'acted' | 'waiting' | 'blocked' | 'failed';
  detail: string;
  policyVersion?: string;
  action?: string;
  confidence?: number;
  ticket?: number;
};

const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const tradingBase = (): string => (process.env.TRADING_ENGINE_URL ?? 'http://localhost:5002').replace(/\/$/, '');
const rlBase = (): string => (process.env.RL_LAB_URL ?? 'http://localhost:5005').replace(/\/$/, '');
const secret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const symbol = (): string => (process.env.RL_TRAINING_SYMBOL ?? 'EURUSD').trim().toUpperCase();
const magic = (): number => Number.parseInt(process.env.MT5_MAGIC ?? '115001', 10) || 115001;
const maxHoldMinutes = (): number => Math.max(15, Math.min(240, Number.parseInt(process.env.RL_DEMO_MAX_HOLD_MINUTES ?? '60', 10) || 60));
const finite = (value: unknown, fallback = 0): number => typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const clamp = (value: number): number => Math.max(-1, Math.min(1, value));
let running = false;
let lastProcessedTimestamp = '';

export type RlDemoTransientReset = {
  applied: boolean;
  processedTimestampCleared: boolean;
  activeCyclePreserved: boolean;
};

/** Clear only the worker-local M15 retry marker; never policy/history state. */
export function resetRlDemoTransientState(): RlDemoTransientReset {
  if (running) {
    return {
      applied: false,
      processedTimestampCleared: false,
      activeCyclePreserved: true
    };
  }
  const processedTimestampCleared = lastProcessedTimestamp.length > 0;
  lastProcessedTimestamp = '';
  return {
    applied: true,
    processedTimestampCleared,
    activeCyclePreserved: false
  };
}

async function readJson<T>(response: Response): Promise<T> {
  const payload = await response.json().catch(() => null) as T | { detail?: unknown; error?: unknown } | null;
  if (!response.ok || payload === null) {
    const values = payload && typeof payload === 'object' ? payload as Record<string, unknown> : {};
    throw new Error(String(values.detail ?? values.error ?? `HTTP_${response.status}`));
  }
  return payload as T;
}

async function getApi<T>(path: string, internal = false): Promise<T> {
  const response = await fetch(`${apiBase()}/v1${path}`, { headers: internal ? { 'x-internal-secret': secret() } : undefined, signal: AbortSignal.timeout(60_000) });
  const envelope = await readJson<ApiEnvelope<T>>(response);
  if (!envelope.success || envelope.data === undefined) throw new Error(envelope.error ?? 'API_RESPONSE_INVALID');
  return envelope.data;
}

async function postApi<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(`${apiBase()}/v1${path}`, { method: 'POST', headers: { 'content-type': 'application/json', 'x-internal-secret': secret() }, body: JSON.stringify(body), signal: AbortSignal.timeout(30_000) });
  const envelope = await readJson<ApiEnvelope<T>>(response);
  if (!envelope.success || envelope.data === undefined) throw new Error(envelope.error ?? 'API_RESPONSE_INVALID');
  return envelope.data;
}

async function tradingGet<T>(path: string, protectedEndpoint = false): Promise<T> {
  const response = await fetch(`${tradingBase()}${path}`, { headers: protectedEndpoint ? { 'x-execution-secret': secret() } : undefined, signal: AbortSignal.timeout(30_000) });
  return readJson<T>(response);
}

async function latestPolicy(): Promise<Policy | null> {
  return getApi<Policy | null>(`/models/rl/latest?allowEvaluated=true&allowRejectedExploration=true&symbol=${encodeURIComponent(symbol())}`);
}

async function latestDataset(): Promise<Dataset> {
  return getApi<Dataset>(`/research/datasets/technical-inference?limit=100&symbol=${encodeURIComponent(symbol())}`, true);
}

function rlPositions(positions: Position[]): Position[] {
  return positions.filter((position) => {
    const comment = String(position.comment ?? '').toLowerCase();
    return finite(position.magic) === magic()
      && (comment.startsWith('rl-') || comment.startsWith('rl-demo'));
  });
}

async function closePosition(position: Position, reason: string): Promise<boolean> {
  const ticket = Math.trunc(finite(position.ticket));
  if (!ticket) return false;
  const response = await fetch(`${tradingBase()}/order/close?position_ticket=${encodeURIComponent(String(ticket))}`, { method: 'POST', headers: { 'x-execution-secret': secret() }, signal: AbortSignal.timeout(30_000) });
  const result = await readJson<OrderResponse>(response);
  const accepted = result.accepted === true && result.blocked !== true;
  await postApi('/execution/close', { positionTicket: ticket, status: accepted ? 'closed' : 'rejected', reason, response: result }).catch(() => null);
  return accepted;
}

function featureValue(row: DatasetRow, featureNames: string[], name: string): number {
  const index = featureNames.indexOf(name);
  return index >= 0 ? finite(row.features[index]) : 0;
}

export function rlTechnicalScore(row: DatasetRow, featureNames: string[]): number {
  return clamp(
    (.20 * featureValue(row, featureNames, 'rsi_centered'))
    + (.35 * Math.tanh(featureValue(row, featureNames, 'ema_spread_atr')))
    + (.25 * Math.tanh(featureValue(row, featureNames, 'macd_histogram_atr')))
    + (.20 * Math.tanh(featureValue(row, featureNames, 'log_return_4') * 10))
  );
}

function rlRegimeScore(row: DatasetRow, featureNames: string[], direction: number): number {
  const trend = featureValue(row, featureNames, 'regime_trend');
  const range = featureValue(row, featureNames, 'regime_range');
  const highVolatility = featureValue(row, featureNames, 'regime_high_volatility');
  return clamp(Math.sign(direction) * (trend - (.35 * range) - (.25 * highVolatility)));
}

function currentPositionState(position: Position | undefined): number {
  if (!position) return 0;
  return finite(position.type) === 0 ? 1 : -1;
}

export function rlDemoDirectionalProbabilities(probabilities: Record<string, number>, action: number): Record<'-1' | '0' | '1', number> {
  const down = Math.max(0, finite(probabilities.target_short));
  const up = Math.max(0, finite(probabilities.target_long));
  const flat = Math.max(0, finite(probabilities.hold) + finite(probabilities.target_flat) + finite(probabilities.reduce_half));
  const total = down + flat + up;
  if (total <= Number.EPSILON) {
    return action === 1 ? { '-1': 0, '0': 0, '1': 1 }
      : action === 2 ? { '-1': 1, '0': 0, '1': 0 }
        : { '-1': 0, '0': 1, '1': 0 };
  }
  return { '-1': down / total, '0': flat / total, '1': up / total };
}

function unrealizedReturn(position: Position | undefined): number {
  if (!position) return 0;
  const opened = finite(position.price_open);
  const current = finite(position.price_current);
  if (opened <= 0 || current <= 0) return 0;
  return currentPositionState(position) * ((current / opened) - 1);
}

async function predict(policy: Policy, row: DatasetRow, position: Position | undefined, account: Account, snapshot: RiskSnapshot): Promise<Prediction> {
  const response = await fetch(`${rlBase()}/predict`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      policy_version: policy.policyVersion,
      exploration: policy.status === 'rejected',
      features: row.features,
      position: currentPositionState(position),
      unrealized_return: unrealizedReturn(position),
      equity_return: finite(account.balance) > 0 ? (finite(account.equity, finite(account.balance)) / finite(account.balance)) - 1 : 0,
      drawdown: Math.max(finite(snapshot.dailyDrawdown), finite(snapshot.totalDrawdown)),
      episode_progress: 0,
      friction: Math.max(0, row.transactionCost),
      position_size: 1
    }),
    signal: AbortSignal.timeout(30_000)
  });
  return readJson<Prediction>(response);
}

function normalizeDataset(payload: Dataset): Dataset {
  const rows = (payload.rows ?? []).flatMap((value): DatasetRow[] => {
    if (!value || typeof value !== 'object') return [];
    const item = value as unknown as Record<string, unknown>;
    const features = Array.isArray(item.features) ? item.features.map((entry) => finite(entry, Number.NaN)) : [];
    const parsed: DatasetRow = {
      timestamp: String(item.timestamp ?? ''), symbol: String(item.symbol ?? '').toUpperCase(), price: finite(item.price), atr: finite(item.atr), features,
      transactionCost: Math.max(0, finite(item.estimatedTotalCostReturn ?? item.transactionCost)), isNewsBlackout: item.isNewsBlackout === true
    };
    return parsed.timestamp && parsed.symbol && parsed.price > 0 && parsed.atr > 0 && parsed.features.length && parsed.features.every(Number.isFinite) ? [parsed] : [];
  });
  return { featureNames: Array.isArray(payload.featureNames) ? payload.featureNames : [], rows };
}

export function rlIndependentExecutorReasons(
  env: NodeJS.ProcessEnv = process.env
): string[] {
  const reasons: string[] = [];
  if ((env.LEGACY_EXECUTION_LOCK ?? 'true').toLowerCase() !== 'false') reasons.push('RL_INDEPENDENT_EXECUTOR_LOCKED_BY_UNIFIED');
  if ((env.RL_DEMO_EXECUTION_ENABLED ?? 'false').toLowerCase() !== 'true') reasons.push('RL_DEMO_EXECUTION_DISABLED');
  if ((env.TRADING_MODE ?? 'demo').toLowerCase() !== 'demo') reasons.push('RL_DEMO_MODE_REQUIRED');
  if ((env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() === 'true') reasons.push('RL_DEMO_REQUIRES_LIVE_DISABLED');
  if ((env.AUTO_TRADE_ENABLED ?? 'false').toLowerCase() !== 'true') reasons.push('AUTO_TRADE_DISABLED');
  if ((env.SIGNAL_ONLY_MODE ?? 'true').toLowerCase() === 'true') reasons.push('SIGNAL_ONLY_MODE_ACTIVE');
  return reasons;
}

export async function runRlDemoCycle(): Promise<RlDemoCycleResult> {
  const configurationReasons = rlIndependentExecutorReasons();
  if (configurationReasons.length) return { status: 'blocked', detail: configurationReasons.join(',') };
  if (running) return { status: 'waiting', detail: 'RL_DEMO_CYCLE_ALREADY_RUNNING' };
  running = true;
  try {
    const [policy, rawDataset, positions, account, snapshot] = await Promise.all([
      latestPolicy(), latestDataset(), tradingGet<Position[]>('/positions'), tradingGet<Account>('/account'), tradingGet<RiskSnapshot>('/risk-snapshot', true)
    ]);
    if (!account.available || account.trade_mode !== 'demo') return { status: 'blocked', detail: 'ACTUAL_MT5_DEMO_ACCOUNT_REQUIRED' };
    const ownedPositions = rlPositions(positions);
    if (ownedPositions.length > 1) return { status: 'blocked', detail: 'MULTIPLE_RL_DEMO_POSITIONS_REQUIRE_MANUAL_REVIEW' };
    let owned: Position | undefined = ownedPositions[0];
    if (owned) {
      const openedMs = finite(owned.time_msc, finite(owned.time) * 1000);
      if (openedMs > 0 && Date.now() - openedMs >= maxHoldMinutes() * 60_000) {
        const ticket = Math.trunc(finite(owned.ticket));
        const closed = await closePosition(owned, 'rl_demo_max_hold_exit');
        if (!closed) return { status: 'failed', detail: 'RL_DEMO_MAX_HOLD_CLOSE_FAILED', ticket };
        owned = undefined;
      }
    }
    if (!policy) return { status: 'waiting', detail: 'NO_ELIGIBLE_RL_POLICY' };
    const dataset = normalizeDataset(rawDataset);
    const row = dataset.rows.filter((item) => item.symbol === symbol()).at(-1);
    if (!row) return { status: 'waiting', detail: 'RL_DEMO_FEATURE_ROW_NOT_READY', policyVersion: policy.policyVersion };
    const expectedNames = policy.trainingConfig?.featureNames ?? [];
    if (expectedNames.length && expectedNames.join('\u001f') !== dataset.featureNames.join('\u001f')) return { status: 'blocked', detail: 'RL_DEMO_FEATURE_SET_MISMATCH', policyVersion: policy.policyVersion };
    if (lastProcessedTimestamp === row.timestamp) return { status: 'waiting', detail: 'RL_DEMO_M15_ALREADY_PROCESSED', policyVersion: policy.policyVersion };
    const decision = await predict(policy, row, owned, account, snapshot);
    lastProcessedTimestamp = row.timestamp;
    if (decision.action_name === 'hold') return { status: 'acted', detail: 'RL_ACTION_HOLD', policyVersion: policy.policyVersion, action: decision.action_name, confidence: decision.confidence, ticket: Math.trunc(finite(owned?.ticket)) || undefined };
    if (decision.action_name === 'target_flat' || decision.action_name === 'reduce_half') {
      if (!owned) return { status: 'acted', detail: 'RL_ACTION_FLAT_NO_POSITION', policyVersion: policy.policyVersion, action: decision.action_name, confidence: decision.confidence };
      const ticket = Math.trunc(finite(owned.ticket));
      const closed = await closePosition(owned, decision.action_name === 'reduce_half' ? 'rl_demo_reduce_min_lot_to_flat' : 'rl_demo_policy_flat');
      return { status: closed ? 'acted' : 'failed', detail: closed ? 'RL_POSITION_CLOSED' : 'RL_POSITION_CLOSE_FAILED', policyVersion: policy.policyVersion, action: decision.action_name, confidence: decision.confidence, ticket };
    }
    const direction = decision.action_name === 'target_long' ? 'buy' : 'sell';
    const predictionDirection = direction === 'buy' ? 1 : -1;
    if (owned && currentPositionState(owned) === predictionDirection) return { status: 'acted', detail: 'RL_TARGET_POSITION_ALREADY_HELD', policyVersion: policy.policyVersion, action: decision.action_name, confidence: decision.confidence, ticket: Math.trunc(finite(owned.ticket)) };
    if (owned) {
      const closed = await closePosition(owned, 'rl_demo_policy_reversal');
      if (!closed) return { status: 'failed', detail: 'RL_REVERSAL_CLOSE_FAILED', policyVersion: policy.policyVersion, action: decision.action_name, confidence: decision.confidence, ticket: Math.trunc(finite(owned.ticket)) };
    }
    const technicalScore = rlTechnicalScore(row, dataset.featureNames);
    const newsScore = clamp(featureValue(row, dataset.featureNames, 'ff_latest_surprise_directional'));
    const signal = await postApi<GeneratedSignal>('/signals/generate', {
      symbol: row.symbol,
      timeframe: 'M15',
      strategy: 'rl_demo',
      technicalScore,
      newsScore,
      macroScore: 0,
      regimeScore: rlRegimeScore(row, dataset.featureNames, predictionDirection),
      riskScore: row.isNewsBlackout ? -1 : 0,
      modelPredictionScore: predictionDirection,
      confidence: decision.confidence,
      aiTradePermission: row.isNewsBlackout ? 'wait_for_confirmation' : 'eligible_after_risk_check',
      reasons: [
        `RL_POLICY_ACTION_${decision.action_name.toUpperCase()}`,
        `RL_ALGORITHM_${decision.algorithm.toUpperCase()}`,
        policy.status === 'rejected' ? 'RL_REJECTED_POLICY_DEMO_EXPLORATION' : 'RL_EVALUATED_POLICY',
        'RL_DEMO_ONLY',
        'FOREX_FACTORY_EVENT_FEATURES_INCLUDED'
      ],
      sourceModelVersions: { rlPolicy: policy.policyVersion }
    });
    if (signal.direction !== 'buy' && signal.direction !== 'sell') {
      await recordDemoExperience({
        signalId: signal.signal_id,
        strategy: 'rl_demo',
        modelVersion: policy.policyVersion,
        symbol: row.symbol,
        timeframe: 'M15',
        timestamp: row.timestamp,
        decisionTimestamp: row.timestamp,
        featureNames: dataset.featureNames,
        features: row.features,
        rawPrediction: predictionDirection,
        executedAction: predictionDirection,
        probabilities: rlDemoDirectionalProbabilities(decision.probabilities, decision.action),
        confidence: decision.confidence,
        entryPrice: row.price,
        estimatedCostReturn: row.transactionCost,
        executionStatus: 'blocked',
        blockReasons: [`RL_SIGNAL_${signal.direction.toUpperCase()}`],
        source: 'demo'
      });
      return { status: 'blocked', detail: `RL_SIGNAL_${signal.direction.toUpperCase()}`, policyVersion: policy.policyVersion, action: decision.action_name, confidence: decision.confidence };
    }
    const execution = await executeTradingSignal({
      signalId: signal.signal_id,
      symbol: row.symbol,
      direction: signal.direction,
      confidence: signal.confidence,
      prediction: predictionDirection,
      atr: row.atr,
      signalTimestamp: row.timestamp,
      modelVersion: policy.policyVersion,
      modelStatus: policy.status === 'rejected' ? 'rejected_exploration' : policy.status,
      isNewsBlackout: row.isNewsBlackout,
      strategy: 'rl_demo'
    });
    await recordDemoExperience({
      signalId: signal.signal_id,
      strategy: 'rl_demo',
      modelVersion: policy.policyVersion,
      symbol: row.symbol,
      timeframe: 'M15',
      timestamp: row.timestamp,
      decisionTimestamp: row.timestamp,
      featureNames: dataset.featureNames,
      features: row.features,
      rawPrediction: predictionDirection,
      executedAction: predictionDirection,
      probabilities: rlDemoDirectionalProbabilities(decision.probabilities, decision.action),
      confidence: decision.confidence,
      entryPrice: row.price,
      estimatedCostReturn: row.transactionCost,
      executionStatus: execution.status,
      blockReasons: execution.reasons,
      source: 'demo'
    });
    return { status: execution.status === 'filled' ? 'acted' : 'blocked', detail: `RL_EXECUTION_${execution.status.toUpperCase()}${execution.reasons.length ? `:${execution.reasons.join(',')}` : ''}`, policyVersion: policy.policyVersion, action: decision.action_name, confidence: decision.confidence };
  } catch (error) {
    return { status: 'failed', detail: error instanceof Error ? error.message : 'RL_DEMO_CYCLE_ERROR' };
  } finally {
    running = false;
  }
}

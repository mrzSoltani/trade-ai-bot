type RuntimeSetting = { key: string; value: boolean | number; targets: string[] };
type RuntimeSnapshot = { revision: number; settings: RuntimeSetting[] };
type ControlAction = { id: string; action: 'standard_training' | 'news_language_training' | 'fast_scalp_training' | 'rl_training' | 'feedback_label' | 'demo_session_reset'; status: string };

const apiBase = (): string => `${(process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '')}/v1`;
const internalSecret = (): string => process.env.API_INTERNAL_SECRET ?? '';
const envByKey: Record<string, string> = {
  unifiedCandidateDemoExecutionEnabled: 'UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED',
  unifiedCandidateDemoAllowRejectedExploration: 'UNIFIED_CANDIDATE_DEMO_ALLOW_REJECTED_EXPLORATION',
  unifiedCandidateDemoMinSignalConfidence: 'UNIFIED_CANDIDATE_DEMO_MIN_SIGNAL_CONFIDENCE',
  unifiedCandidateDemoMinTradeConfidence: 'UNIFIED_CANDIDATE_DEMO_MIN_TRADE_CONFIDENCE',
  unifiedCandidateDemoMinEdgeR: 'UNIFIED_CANDIDATE_DEMO_MIN_EDGE_R',
  unifiedCandidateDemoMaxTradesPerDay: 'UNIFIED_CANDIDATE_DEMO_MAX_TRADES_PER_DAY',
  unifiedCandidateDemoMaxOpenPositions: 'UNIFIED_CANDIDATE_DEMO_MAX_OPEN_POSITIONS',
  unifiedCandidateDemoMaxConsecutiveLosses: 'UNIFIED_CANDIDATE_DEMO_MAX_CONSECUTIVE_LOSSES',
  unifiedCandidateDemoLossStreakCooldownMinutes: 'UNIFIED_CANDIDATE_DEMO_LOSS_STREAK_COOLDOWN_MINUTES',
  unifiedCandidateDemoMaxDailyDrawdown: 'UNIFIED_CANDIDATE_DEMO_MAX_DAILY_DRAWDOWN',
  unifiedCandidateDemoMaxTotalDrawdown: 'UNIFIED_CANDIDATE_DEMO_MAX_TOTAL_DRAWDOWN',
  demoUnrestrictedExecutionEnabled: 'DEMO_UNRESTRICTED_EXECUTION_ENABLED',
  accountRiskPerTrade: 'ACCOUNT_RISK_PER_TRADE',
  maxDailyDrawdown: 'MAX_DAILY_DRAWDOWN',
  maxTotalDrawdown: 'MAX_TOTAL_DRAWDOWN',
  maxTradesPerDay: 'MAX_TRADES_PER_DAY',
  maxOpenPositions: 'MAX_OPEN_POSITIONS',
  maxConsecutiveLosses: 'MAX_CONSECUTIVE_LOSSES',
  minTradeConfidence: 'MIN_TRADE_CONFIDENCE',
  fastScalpDemoExplorationEnabled: 'FAST_SCALP_DEMO_EXPLORATION_ENABLED',
  fastScalpDemoExplorationRate: 'FAST_SCALP_DEMO_EXPLORATION_RATE',
  fastScalpDemoMinTradeConfidence: 'FAST_SCALP_DEMO_MIN_TRADE_CONFIDENCE',
  fastScalpDemoMaxTradesPerDay: 'FAST_SCALP_DEMO_MAX_TRADES_PER_DAY',
  fastScalpDemoMaxConsecutiveLosses: 'FAST_SCALP_DEMO_MAX_CONSECUTIVE_LOSSES',
  fastScalpDemoMaxDailyDrawdown: 'FAST_SCALP_DEMO_MAX_DAILY_DRAWDOWN',
  fastScalpDemoMaxTotalDrawdown: 'FAST_SCALP_DEMO_MAX_TOTAL_DRAWDOWN',
  rlDemoExecutionEnabled: 'RL_DEMO_EXECUTION_ENABLED',
  rlDemoMinTradeConfidence: 'RL_DEMO_MIN_TRADE_CONFIDENCE',
  rlDemoMaxTradesPerDay: 'RL_DEMO_MAX_TRADES_PER_DAY',
  rlDemoMaxConsecutiveLosses: 'RL_DEMO_MAX_CONSECUTIVE_LOSSES',
  rlDemoMaxDailyDrawdown: 'RL_DEMO_MAX_DAILY_DRAWDOWN',
  rlDemoMaxTotalDrawdown: 'RL_DEMO_MAX_TOTAL_DRAWDOWN',
  modelTrainingAutoRun: 'MODEL_TRAINING_AUTO_RUN',
  modelTrainingIntervalSeconds: 'MODEL_TRAINING_INTERVAL_SECONDS',
  unifiedMarketTrainingAutoRun: 'UNIFIED_MARKET_TRAINING_AUTO_RUN',
  unifiedMarketTrainingIntervalSeconds: 'UNIFIED_MARKET_TRAINING_INTERVAL_SECONDS',
  unifiedRouterMinActiveSamples: 'UNIFIED_ROUTER_MIN_ACTIVE_SAMPLES',
  unifiedRouterFixedShare: 'UNIFIED_ROUTER_FIXED_SHARE',
  unifiedRouterMinimumWeight: 'UNIFIED_ROUTER_MIN_WEIGHT',
  unifiedExpertBlendEnabled: 'UNIFIED_EXPERT_BLEND_ENABLED',
  unifiedExpertBlendMaxWeight: 'UNIFIED_EXPERT_BLEND_MAX_WEIGHT',
  unifiedFactorCalibratorEnabled: 'UNIFIED_FACTOR_CALIBRATOR_ENABLED',
  unifiedFactorCalibratorMinSamples: 'UNIFIED_FACTOR_CALIBRATOR_MIN_SAMPLES',
  unifiedFactorCalibratorMinDays: 'UNIFIED_FACTOR_CALIBRATOR_MIN_DAYS',
  unifiedFactorCalibratorMaxShift: 'UNIFIED_FACTOR_CALIBRATOR_MAX_SHIFT',
  fastScalpTrainingAutoRun: 'FAST_SCALP_TRAINING_AUTO_RUN',
  fastScalpTrainingIntervalSeconds: 'FAST_SCALP_TRAINING_INTERVAL_SECONDS',
  rlTrainingAutoRun: 'RL_TRAINING_AUTO_RUN',
  rlTrainingIntervalSeconds: 'RL_TRAINING_INTERVAL_SECONDS'
};

async function envelope<T>(response: Response): Promise<T> {
  const body = await response.json().catch(() => null) as { success?: boolean; data?: T; error?: string } | null;
  if (!response.ok || body?.success === false || body?.data === undefined) throw new Error(body?.error ?? `API_${response.status}`);
  return body.data;
}

export async function refreshRuntimeSettings(): Promise<{ revision: number; applied: number }> {
  const response = await fetch(`${apiBase()}/settings/runtime`, { signal: AbortSignal.timeout(30_000) });
  const snapshot = await envelope<RuntimeSnapshot>(response);
  let applied = 0;
  for (const setting of snapshot.settings) {
    if (!setting.targets.includes('workers')) continue;
    const env = envByKey[setting.key];
    if (!env) continue;
    process.env[env] = String(setting.value);
    applied += 1;
  }
  await internal<Record<string, unknown>>('POST', '/settings/workers/applied', { revision: snapshot.revision, applied });
  return { revision: snapshot.revision, applied };
}

async function internal<T>(method: 'GET' | 'POST', path: string, body?: Record<string, unknown>): Promise<T> {
  const response = await fetch(`${apiBase()}${path}`, {
    method,
    headers: { 'x-internal-secret': internalSecret(), ...(body ? { 'content-type': 'application/json' } : {}) },
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(30_000)
  });
  return envelope<T>(response);
}

export async function getPendingControlActions(): Promise<ControlAction[]> {
  return (await internal<{ items: ControlAction[] }>('GET', '/settings/actions/pending')).items;
}

export async function claimControlAction(id: string): Promise<(ControlAction & { claimed: true }) | { claimed: false }> {
  return internal('POST', `/settings/actions/${encodeURIComponent(id)}/claim`);
}

export async function completeControlAction(id: string, status: 'completed' | 'failed', detail: string, result?: Record<string, unknown>): Promise<void> {
  await internal('POST', `/settings/actions/${encodeURIComponent(id)}/complete`, { status, detail, ...(result ? { result } : {}) });
}

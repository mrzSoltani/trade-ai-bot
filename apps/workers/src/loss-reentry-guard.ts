export type RecentExecutionTrade = {
  symbol?: unknown;
  strategy?: unknown;
  direction?: unknown;
  result?: unknown;
  rMultiple?: unknown;
  closedAt?: unknown;
};

export type LossReentryGuard = {
  schemaVersion: 'correlated-loss-reentry-v1';
  status: 'clear' | 'blocked' | 'history_unavailable';
  reasons: string[];
  consecutiveSameDirectionLosses: number;
  latestLossAt: string | null;
  cooldownMinutes: number;
  remainingSeconds: number;
};

const instant = (value: unknown): number => new Date(String(value ?? '')).getTime();
const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;
const isLoss = (trade: RecentExecutionTrade): boolean =>
  String(trade.result ?? '').toLowerCase() === 'loss'
  || (finite(trade.rMultiple) !== null && finite(trade.rMultiple)! < 0);

/**
 * Treat repeated same-symbol/same-direction stop-outs as one correlated
 * episode, not as independent opportunities. A first loss receives a short
 * pause; a loss cluster receives a longer pause. Other instruments and the
 * opposite direction remain available.
 */
export function evaluateLossReentryGuard(input: {
  trades: readonly RecentExecutionTrade[] | null;
  symbol: string;
  direction: 'buy' | 'sell';
  strategy?: 'unified_candidate' | 'unified_learning_canary';
  nowMs?: number;
  baseCooldownMinutes?: number;
  clusterCooldownMinutes?: number;
  clusterLossCount?: number;
  clusterLookbackMinutes?: number;
}): LossReentryGuard {
  const baseCooldownMinutes = Math.max(0, Math.min(60, input.baseCooldownMinutes ?? 3));
  const clusterCooldownMinutes = Math.max(
    baseCooldownMinutes,
    Math.min(240, input.clusterCooldownMinutes ?? 15)
  );
  const clusterLossCount = Math.max(2, Math.min(10, Math.trunc(input.clusterLossCount ?? 2)));
  const clusterLookbackMinutes = Math.max(
    clusterCooldownMinutes,
    Math.min(1_440, input.clusterLookbackMinutes ?? 30)
  );
  const clear = (status: LossReentryGuard['status']): LossReentryGuard => ({
    schemaVersion: 'correlated-loss-reentry-v1',
    status,
    reasons: [],
    consecutiveSameDirectionLosses: 0,
    latestLossAt: null,
    cooldownMinutes: 0,
    remainingSeconds: 0
  });
  if (!Array.isArray(input.trades)) return clear('history_unavailable');
  const nowMs = Number.isFinite(input.nowMs) ? Number(input.nowMs) : Date.now();
  const symbol = input.symbol.trim().toUpperCase();
  const matching = input.trades
    .filter((trade) => String(trade.symbol ?? '').trim().toUpperCase() === symbol
      && (!input.strategy || String(trade.strategy ?? '').trim() === input.strategy)
      && String(trade.direction ?? '').trim().toLowerCase() === input.direction
      && Number.isFinite(instant(trade.closedAt))
      && instant(trade.closedAt) <= nowMs)
    .sort((left, right) => instant(right.closedAt) - instant(left.closedAt));
  if (!matching.length || !isLoss(matching[0])) return clear('clear');
  let consecutiveLosses = 0;
  for (const trade of matching) {
    const ageMinutes = (nowMs - instant(trade.closedAt)) / 60_000;
    if (ageMinutes > clusterLookbackMinutes || !isLoss(trade)) break;
    consecutiveLosses += 1;
  }
  const cooldownMinutes = consecutiveLosses >= clusterLossCount
    ? clusterCooldownMinutes
    : baseCooldownMinutes;
  const latestLossMs = instant(matching[0].closedAt);
  const remainingSeconds = Math.max(
    0,
    Math.ceil(((latestLossMs + cooldownMinutes * 60_000) - nowMs) / 1_000)
  );
  if (remainingSeconds <= 0) return {
    ...clear('clear'),
    consecutiveSameDirectionLosses: consecutiveLosses,
    latestLossAt: new Date(latestLossMs).toISOString(),
    cooldownMinutes
  };
  return {
    schemaVersion: 'correlated-loss-reentry-v1',
    status: 'blocked',
    reasons: [consecutiveLosses >= clusterLossCount
      ? 'CORRELATED_SAME_DIRECTION_LOSS_CLUSTER_COOLDOWN'
      : 'SAME_DIRECTION_LOSS_REENTRY_COOLDOWN'],
    consecutiveSameDirectionLosses: consecutiveLosses,
    latestLossAt: new Date(latestLossMs).toISOString(),
    cooldownMinutes,
    remainingSeconds
  };
}

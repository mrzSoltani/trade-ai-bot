export type Position = {
  available?: boolean;
  reason?: string;
  ticket?: number;
  symbol?: string;
  magic?: number;
  comment?: string;
  time?: number;
  time_msc?: number;
  latest_tick_time_msc?: number;
  latest_tick_timestamp?: string | null;
  profit?: number;
  gross_position_profit?: number;
  net_liquidation_profit?: number;
  estimated_net_liquidation_profit?: number;
  swap?: number;
  incurred_entry_friction?: number;
  estimated_symmetric_exit_friction?: number;
  transaction_cost_estimate_complete?: boolean;
  price_open?: number;
  price_current?: number;
  sl?: number;
  tp?: number;
  type?: number;
};
type OrderResponse = { accepted?: boolean; blocked?: boolean; block_reasons?: string[]; mt5_response?: Record<string, unknown> | null };
type ApiEnvelope<T> = { success?: boolean; data?: T; error?: string | null };
type TrackedPosition = { brokerPositionTicket?: number; strategy?: string; source?: string };
type ManagedTrackedPosition = { ticket: number; strategy: 'fast_scalp' | 'unified_candidate' | 'unified_learning_canary' };
type PositionOutcome = {
  available?: boolean;
  position_open?: boolean;
  realized_pnl?: number;
  exit_price?: number;
  exit_deal_count?: number;
  exit_time_msc?: number;
  exit_time?: number;
  last_exit_reason_code?: number;
  exit_reason_codes?: number[];
  reason?: string;
};
type ProfitProtection = {
  action?: 'hold' | 'tighten_stop' | 'close_profit';
  policyVersion?: string;
  desiredStopLoss?: number | null;
  lockedR?: number;
  currentStopR?: number;
  trailGivebackAllowanceR?: number;
  reasons?: string[];
};
type PositionMark = {
  recorded?: boolean;
  error?: string;
  currentR?: number;
  maxFavorableR?: number;
  givebackR?: number;
  consecutiveWeakBars?: number;
  protection?: ProfitProtection;
};

const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const tradingBase = (): string => (process.env.TRADING_ENGINE_URL ?? 'http://localhost:5002').replace(/\/$/, '');
const secret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const finite = (value: unknown, fallback = 0): number => typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const positiveInteger = (value: unknown): number | null => typeof value === 'number'
  && Number.isSafeInteger(value)
  && value > 0
  ? value
  : null;
const mt5ReasonCode = (value: unknown): number | null => typeof value === 'number'
  && Number.isSafeInteger(value)
  && value >= 0
  && value <= 10
  ? value
  : null;
const magic = (): number => Number.parseInt(process.env.MT5_MAGIC ?? '115001', 10) || 115001;
export const magicForStrategy = (
  strategy: ManagedTrackedPosition['strategy'] | 'standard'
): number => strategy === 'unified_learning_canary'
  ? Number.parseInt(process.env.UNIFIED_LEARNING_CANARY_MT5_MAGIC ?? '115201', 10) || 115201
  : strategy === 'unified_candidate'
  ? Number.parseInt(process.env.UNIFIED_CANDIDATE_MT5_MAGIC ?? '115101', 10) || 115101
  : magic();

export const managedPositionMagicMatches = (
  strategy: ManagedTrackedPosition['strategy'],
  positionMagic: unknown,
  positionComment?: unknown
): boolean => {
  const observed = Math.trunc(finite(positionMagic));
  const comment = String(positionComment ?? '').toLowerCase();
  if (strategy === 'unified_candidate') {
    const legacyMagic = magic();
    const unifiedMagic = magicForStrategy(strategy);
    if (unifiedMagic !== legacyMagic && observed === unifiedMagic) return true;
    // During migration an already-open candidate can retain the shared legacy
    // magic. That ambiguous marker is accepted only with its strategy comment.
    return observed === legacyMagic
      && (comment.startsWith('u5-') || comment.startsWith('unified-demo'));
  }
  if (strategy === 'unified_learning_canary') {
    return observed === magicForStrategy(strategy);
  }
  return observed === magicForStrategy(strategy)
    && (comment.startsWith('fs-') || comment.startsWith('fast-scalp'));
};

export const managedPositionStrategy = (
  position: Position,
  manageFastScalp: boolean,
  manageUnifiedCandidate: boolean,
  manageLearningCanary = false
): ManagedTrackedPosition['strategy'] | null => {
  const observedMagic = Math.trunc(finite(position.magic));
  const comment = String(position.comment ?? '').toLowerCase();
  const legacyMagic = magic();
  const unifiedMagic = magicForStrategy('unified_candidate');
  const canaryMagic = magicForStrategy('unified_learning_canary');

  if (manageLearningCanary && observedMagic === canaryMagic) {
    return 'unified_learning_canary';
  }

  // The isolated Unified Candidate magic is the durable ownership marker.
  // MT5/brokers may truncate comments, so a dedicated magic must be sufficient.
  if (
    manageUnifiedCandidate
    && unifiedMagic !== legacyMagic
    && observedMagic === unifiedMagic
  ) {
    return 'unified_candidate';
  }

  // The shared legacy magic is ambiguous. It is accepted only together with
  // the strategy comment so another strategy's position cannot be adopted.
  if (
    manageUnifiedCandidate
    && observedMagic === legacyMagic
    && (comment.startsWith('u5-') || comment.startsWith('unified-demo'))
  ) {
    return 'unified_candidate';
  }
  if (
    manageFastScalp
    && observedMagic === magicForStrategy('fast_scalp')
    && (comment.startsWith('fs-') || comment.startsWith('fast-scalp'))
  ) {
    return 'fast_scalp';
  }
  return null;
};
// Fast is no longer a one-minute candle lottery.  The legacy manager keeps a
// bounded safety time-stop, while TP/SL and thesis invalidation remain the
// normal exits.  A candle-end close would contradict the trained 2R/1R plan.
const maxHoldSeconds = (): number => Math.max(60, Math.min(3_600, Number.parseInt(process.env.FAST_SCALP_MAX_HOLD_SECONDS ?? '900', 10) || 900));
const unifiedMaxHoldSeconds = (): number => Math.max(300, Math.min(86_400, (Number.parseInt(process.env.UNIFIED_CANDIDATE_DEMO_MAX_HOLD_MINUTES ?? '30', 10) || 30) * 60));
const learningCanaryMaxHoldSeconds = (): number => Math.max(300, Math.min(86_400, (Number.parseInt(process.env.UNIFIED_LEARNING_CANARY_MAX_HOLD_MINUTES ?? '30', 10) || 30) * 60));
const closing = new Set<number>();
let lastReconciliationAt = 0;

export type DemoExitTransientReset = {
  reconciliationThrottleCleared: boolean;
  inFlightCloseTicketsPreserved: number;
};

/** Force the next broker reconciliation pass while preserving active closes. */
export function resetDemoExitTransientState(): DemoExitTransientReset {
  const reconciliationThrottleCleared = lastReconciliationAt > 0;
  lastReconciliationAt = 0;
  return {
    reconciliationThrottleCleared,
    inFlightCloseTicketsPreserved: closing.size
  };
}
let exitManagerCycleRunning = false;

async function readJson<T>(response: Response): Promise<T> {
  const payload = await response.json().catch(() => null) as T | { detail?: unknown; error?: unknown } | null;
  if (!response.ok || payload === null) {
    const value = payload && typeof payload === 'object' ? payload as Record<string, unknown> : {};
    throw new Error(String(value.detail ?? value.error ?? `HTTP_${response.status}`));
  }
  return payload as T;
}
async function getPositions(): Promise<Position[]> {
  const response = await fetch(`${tradingBase()}/positions`, { signal: AbortSignal.timeout(15_000) });
  const positions = await readJson<Position[]>(response);
  const unavailable = positions.find((position) => position.available === false);
  if (unavailable) {
    throw new Error(`MT5_POSITIONS_UNAVAILABLE:${unavailable.reason ?? 'UNKNOWN'}`);
  }
  return positions;
}
async function closePosition(ticket: number): Promise<OrderResponse> {
  const response = await fetch(`${tradingBase()}/order/close?position_ticket=${encodeURIComponent(String(ticket))}`, { method: 'POST', headers: { 'x-execution-secret': secret() }, signal: AbortSignal.timeout(15_000) });
  return readJson<OrderResponse>(response);
}
async function protectPosition(
  ticket: number,
  strategy: ManagedTrackedPosition['strategy'],
  protection: ProfitProtection
): Promise<OrderResponse> {
  const response = await fetch(`${tradingBase()}/position/protect`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      'x-execution-secret': secret()
    },
    body: JSON.stringify({
      position_ticket: ticket,
      strategy,
      stop_loss: finite(protection.desiredStopLoss),
      policy_version: protection.policyVersion ?? 'broker-demo-adaptive-trailing-v1',
      reason: (protection.reasons ?? ['ADAPTIVE_PROFIT_PROTECTION'])
        .join(',')
        .slice(0, 200)
    }),
    signal: AbortSignal.timeout(15_000)
  });
  return readJson<OrderResponse>(response);
}
async function recordClose(ticket: number, status: 'closed' | 'rejected', response: OrderResponse, reason: string): Promise<boolean> {
  try {
    const result = await fetch(`${apiBase()}/v1/execution/close`, { method: 'POST', headers: { 'content-type': 'application/json', 'x-internal-secret': secret() }, body: JSON.stringify({ positionTicket: ticket, status, reason, response }), signal: AbortSignal.timeout(15_000) });
    const payload = await readJson<ApiEnvelope<{ recorded?: boolean }>>(result);
    return payload.success === true && payload.data?.recorded === true;
  } catch {
    return false;
  }
}

async function recordPositionMark(position: Position): Promise<PositionMark | null> {
  const ticket = Math.trunc(finite(position.ticket));
  if (!ticket || finite(position.price_current) <= 0) return null;
  try {
    const response = await fetch(`${apiBase()}/v1/execution/mark`, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'x-internal-secret': secret()
      },
      body: JSON.stringify({
        positionTicket: ticket,
        currentPrice: finite(position.price_current),
        unrealizedPnl: finite(
          position.net_liquidation_profit,
          finite(
            position.estimated_net_liquidation_profit,
            finite(position.profit)
          )
        ),
        grossUnrealizedPnl: finite(
          position.gross_position_profit,
          finite(position.profit)
        ),
        swapPnl: finite(position.swap),
        entryTransactionCosts: finite(position.incurred_entry_friction),
        estimatedExitTransactionCosts: finite(
          position.estimated_symmetric_exit_friction
        ),
        transactionCostEstimateComplete:
          position.transaction_cost_estimate_complete === true,
        brokerStopLoss: Math.max(0, finite(position.sl)),
        observedAt: (() => {
          const parsed = Date.parse(String(position.latest_tick_timestamp ?? ''));
          return Number.isFinite(parsed)
            ? new Date(parsed).toISOString()
            : new Date().toISOString();
        })()
      }),
      signal: AbortSignal.timeout(15_000)
    });
    const payload = await readJson<ApiEnvelope<PositionMark>>(response);
    if (payload.success === true && payload.data?.recorded === true) {
      return payload.data;
    }
    return { recorded: false, error: payload.error ?? 'POSITION_MARK_NOT_RECORDED' };
  } catch (error) {
    return {
      recorded: false,
      error: error instanceof Error ? error.message : 'POSITION_MARK_FAILED'
    };
  }
}

export function missingFastScalpTickets(tracked: TrackedPosition[], active: Position[]): number[] {
  const activeTickets = new Set(active.map((position) => Math.trunc(finite(position.ticket))).filter((ticket) => ticket > 0));
  return tracked
    .filter((position) => position.strategy === 'fast_scalp')
    .map((position) => Math.trunc(finite(position.brokerPositionTicket)))
    .filter((ticket) => ticket > 0 && !activeTickets.has(ticket));
}

export function missingUnifiedCandidateTickets(tracked: TrackedPosition[], active: Position[]): number[] {
  const activeTickets = new Set(active.map((position) => Math.trunc(finite(position.ticket))).filter((ticket) => ticket > 0));
  return tracked
    .filter((position) => position.strategy === 'unified_candidate' && position.source === 'demo')
    .map((position) => Math.trunc(finite(position.brokerPositionTicket)))
    .filter((ticket) => ticket > 0 && !activeTickets.has(ticket));
}

export function missingLearningCanaryTickets(tracked: TrackedPosition[], active: Position[]): number[] {
  const activeTickets = new Set(active.map((position) => Math.trunc(finite(position.ticket))).filter((ticket) => ticket > 0));
  return tracked
    .filter((position) => position.strategy === 'unified_learning_canary' && position.source === 'demo')
    .map((position) => Math.trunc(finite(position.brokerPositionTicket)))
    .filter((ticket) => ticket > 0 && !activeTickets.has(ticket));
}

async function trackedOpenPositions(): Promise<TrackedPosition[]> {
  const response = await fetch(`${apiBase()}/v1/execution/status`, { signal: AbortSignal.timeout(15_000) });
  const payload = await readJson<ApiEnvelope<{ openPositions?: TrackedPosition[] }>>(response);
  return payload.success === true ? payload.data?.openPositions ?? [] : [];
}

async function positionOutcome(ticket: number): Promise<PositionOutcome> {
  const response = await fetch(`${tradingBase()}/position/outcome?position_ticket=${encodeURIComponent(String(ticket))}`, { headers: { 'x-execution-secret': secret() }, signal: AbortSignal.timeout(15_000) });
  return readJson<PositionOutcome>(response);
}

async function reconcileBrokerExits(
  active: Position[],
  manageFastScalp: boolean,
  manageUnifiedCandidate: boolean,
  manageLearningCanary = false
): Promise<{ reconciled: number; errors: number }> {
  const intervalMs = Math.max(2_000, Number.parseInt(process.env.FAST_SCALP_RECONCILE_INTERVAL_SECONDS ?? '5', 10) * 1_000 || 5_000);
  if (Date.now() - lastReconciliationAt < intervalMs) return { reconciled: 0, errors: 0 };
  lastReconciliationAt = Date.now();
  let reconciled = 0; let errors = 0;
  try {
    const tracked = await trackedOpenPositions();
    const missing: ManagedTrackedPosition[] = [
      ...(manageFastScalp ? missingFastScalpTickets(tracked, active).map((ticket) => ({ ticket, strategy: 'fast_scalp' as const })) : []),
      ...(manageUnifiedCandidate ? missingUnifiedCandidateTickets(tracked, active).map((ticket) => ({ ticket, strategy: 'unified_candidate' as const })) : [])
      ,...(manageLearningCanary ? missingLearningCanaryTickets(tracked, active).map((ticket) => ({ ticket, strategy: 'unified_learning_canary' as const })) : [])
    ];
    for (const { ticket, strategy } of missing) {
      try {
        const outcome = await positionOutcome(ticket);
        if (outcome.available !== true || outcome.position_open !== false) continue;
        const exitTimeMsc = positiveInteger(outcome.exit_time_msc);
        const exitTime = positiveInteger(outcome.exit_time);
        const lastExitReasonCode = mt5ReasonCode(outcome.last_exit_reason_code);
        const exitReasonCodes = Array.isArray(outcome.exit_reason_codes)
          ? [...new Set(outcome.exit_reason_codes
            .map(mt5ReasonCode)
            .filter((code): code is number => code !== null))]
            .sort((left, right) => left - right)
          : [];
        const recorded = await recordClose(ticket, 'closed', {
          accepted: true,
          blocked: false,
          mt5_response: {
            position_ticket: ticket,
            realized_pnl: finite(outcome.realized_pnl),
            price: finite(outcome.exit_price),
            exit_deal_count: finite(outcome.exit_deal_count),
            ...(exitTimeMsc === null ? {} : { exit_time_msc: exitTimeMsc }),
            ...(exitTime === null ? {} : { exit_time: exitTime }),
            ...(lastExitReasonCode === null ? {} : { last_exit_reason_code: lastExitReasonCode }),
            ...(exitReasonCodes.length === 0 ? {} : { exit_reason_codes: exitReasonCodes }),
            reconciled: true
          }
        }, `${strategy}_broker_exit_reconciled_reason_${Math.trunc(finite(outcome.last_exit_reason_code, -1))}`);
        if (recorded) reconciled += 1; else errors += 1;
      } catch {
        errors += 1;
      }
    }
  } catch {
    errors += 1;
  }
  return { reconciled, errors };
}

type ExitManagerResult = { inspected: number; marked: number; protected: number; closed: number; profitProtectedExits: number; reconciled: number; skipped: number; errors: number };
const emptyExitManagerResult = (skipped = 0): ExitManagerResult => ({
  inspected: 0,
  marked: 0,
  protected: 0,
  closed: 0,
  profitProtectedExits: 0,
  reconciled: 0,
  skipped,
  errors: 0
});

async function runFastScalpExitManagerCycle(): Promise<ExitManagerResult> {
  const autoTrade = (process.env.AUTO_TRADE_ENABLED ?? 'false').toLowerCase() === 'true'
    && (process.env.SIGNAL_ONLY_MODE ?? 'true').toLowerCase() === 'false';
  const manageFastScalp = autoTrade
    && (process.env.LEGACY_EXECUTION_LOCK ?? 'true').toLowerCase() !== 'true'
    && (process.env.FAST_SCALP_ENABLED ?? 'true').toLowerCase() === 'true'
    && (process.env.TRADING_MODE ?? 'demo').toLowerCase() === 'demo'
    && (process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() !== 'true';
  const manageUnifiedCandidate = autoTrade
    && (process.env.UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED ?? 'false').toLowerCase() === 'true'
    && (process.env.TRADING_MODE ?? 'demo').toLowerCase() === 'demo'
    && (process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() !== 'true';
  const manageLearningCanary = autoTrade
    && (process.env.UNIFIED_LEARNING_CANARY_ENABLED ?? 'false').toLowerCase() === 'true'
    && (process.env.TRADING_MODE ?? 'demo').toLowerCase() === 'demo'
    && (process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() !== 'true';
  if (!manageFastScalp && !manageUnifiedCandidate && !manageLearningCanary) return emptyExitManagerResult();
  const positions = await getPositions();
  const reconciliation = await reconcileBrokerExits(positions, manageFastScalp, manageUnifiedCandidate, manageLearningCanary);
  const now = Date.now();
  let marked = 0; let protectedCount = 0; let closed = 0; let profitProtectedExits = 0; let skipped = 0; let errors = reconciliation.errors;
  for (const position of positions) {
    const ticket = Math.trunc(finite(position.ticket));
    const strategy = managedPositionStrategy(position, manageFastScalp, manageUnifiedCandidate, manageLearningCanary);
    if (!ticket || strategy === null) continue;
    const quoteTimestamp = Date.parse(String(position.latest_tick_timestamp ?? ''));
    const maximumQuoteAgeMs = Math.max(
      5_000,
      (Number.parseInt(
        process.env.DEMO_EXIT_MAX_QUOTE_AGE_SECONDS ?? '30',
        10
      ) || 30) * 1_000
    );
    if (
      Number.isFinite(quoteTimestamp)
      && (
        quoteTimestamp > now + 5_000
        || now - quoteTimestamp > maximumQuoteAgeMs
      )
    ) {
      // Never learn, trail or time-close from a stale/future quote.  Existing
      // broker-side SL/TP remains the fail-safe until a fresh quote arrives.
      skipped += 1;
      continue;
    }
    const mark = await recordPositionMark(position);
    if (mark?.recorded === true) marked += 1;
    if (mark?.error) errors += 1;
    let exitReason: string | null = null;
    const protection = mark?.protection;
    if (
      (protection?.action === 'tighten_stop' || protection?.action === 'close_profit')
      && finite(protection.desiredStopLoss) > 0
      && !closing.has(ticket)
    ) {
      try {
        const protectedResult = await protectPosition(ticket, strategy, protection);
        if (
          protectedResult.accepted === true
          && protectedResult.blocked !== true
        ) {
          if (protectedResult.mt5_response?.modified !== false) {
            protectedCount += 1;
          }
        } else {
          errors += 1;
        }
      } catch {
        errors += 1;
      }
    }
    if (protection?.action === 'close_profit') {
      // The stop is installed first whenever possible.  A broker-side
      // protection failure must not prevent the requested profitable market
      // exit; otherwise the position would be deliberately left exposed.
      exitReason = strategy === 'unified_learning_canary'
        ? 'unified_learning_canary_adaptive_profit_protection_exit'
        : strategy === 'unified_candidate'
        ? 'unified_candidate_adaptive_profit_protection_exit'
        : 'fast_scalp_adaptive_profit_protection_exit';
    }
    if (!exitReason) {
      const openedMs = finite(position.time_msc, finite(position.time) * 1000);
      if (!openedMs || now < openedMs) { skipped += 1; continue; }
      const ageSeconds = (now - openedMs) / 1000;
      const due = ageSeconds >= (strategy === 'unified_learning_canary' ? learningCanaryMaxHoldSeconds() : strategy === 'unified_candidate' ? unifiedMaxHoldSeconds() : maxHoldSeconds());
      if (due) {
        exitReason = strategy === 'unified_learning_canary'
          ? 'unified_learning_canary_max_hold_exit'
          : strategy === 'unified_candidate'
          ? 'unified_candidate_max_hold_exit'
          : 'fast_scalp_max_hold_exit';
      }
    }
    if (!exitReason || closing.has(ticket)) { skipped += 1; continue; }
    closing.add(ticket);
    try {
      const result = await closePosition(ticket);
      const accepted = result.accepted === true && result.blocked !== true;
      const recorded = await recordClose(
        ticket,
        accepted ? 'closed' : 'rejected',
        result,
        accepted
          ? exitReason
          : (result.block_reasons ?? []).join(',') || `${strategy}_close_rejected`
      );
      if (accepted && recorded) {
        closed += 1;
        if (protection?.action === 'close_profit') {
          profitProtectedExits += 1;
        }
      } else errors += 1;
    } catch {
      errors += 1;
    } finally {
      closing.delete(ticket);
    }
  }
  return { inspected: positions.length, marked, protected: protectedCount, closed, profitProtectedExits, reconciled: reconciliation.reconciled, skipped, errors };
}

export async function runFastScalpExitManager(): Promise<ExitManagerResult> {
  if (exitManagerCycleRunning) return emptyExitManagerResult(1);
  exitManagerCycleRunning = true;
  try {
    return await runFastScalpExitManagerCycle();
  } finally {
    exitManagerCycleRunning = false;
  }
}

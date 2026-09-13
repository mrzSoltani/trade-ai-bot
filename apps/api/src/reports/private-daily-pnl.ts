import { createHash } from 'node:crypto';

export const PRIVATE_DAILY_REPORT_CONTRACT = 'telegram-private-daily-pnl-v1' as const;
export const MT5_DAILY_PNL_SCHEMA = 'mt5-account-daily-pnl-v1' as const;

export type NormalizedBrokerDailyPnl = {
  available: true;
  accountKey: string;
  accountDayKey: string;
  report: Record<string, unknown>;
} | {
  available: false;
  reason: string;
};

const record = (value: unknown): Record<string, unknown> | null => value !== null
  && typeof value === 'object'
  && !Array.isArray(value)
  ? value as Record<string, unknown>
  : null;
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
const validDate = (value: unknown): value is string => typeof value === 'string' && Number.isFinite(Date.parse(value));
const nonNegativeInteger = (value: unknown): boolean => Number.isSafeInteger(value) && Number(value) >= 0;
const safeReason = (value: unknown): string => typeof value === 'string' && value.trim()
  ? value.trim().slice(0, 160)
  : 'BROKER_DAILY_PNL_UNAVAILABLE';

function hasForbiddenIdentity(value: unknown, depth = 0): boolean {
  if (depth > 8 || value === null || typeof value !== 'object') return false;
  if (Array.isArray(value)) return value.some((item) => hasForbiddenIdentity(item, depth + 1));
  for (const [key, nested] of Object.entries(value as Record<string, unknown>)) {
    const normalized = key.replaceAll('_', '').toLowerCase();
    if (
      normalized === 'login'
      || normalized === 'ticket'
      || normalized === 'positionticket'
      || normalized === 'positionid'
      || normalized === 'dealticket'
      || normalized === 'orderticket'
    ) return true;
    if (hasForbiddenIdentity(nested, depth + 1)) return true;
  }
  return false;
}

export function normalizeBrokerDailyPnl(value: unknown): NormalizedBrokerDailyPnl {
  const payload = record(value);
  if (
    !payload
    || payload.schemaVersion !== MT5_DAILY_PNL_SCHEMA
    || payload.source !== 'mt5_immutable_deal_history'
  ) return { available: false, reason: 'BROKER_DAILY_PNL_CONTRACT_INVALID' };
  if (payload.available !== true) return { available: false, reason: safeReason(payload.reason) };
  const account = record(payload.account);
  const day = record(payload.accountDay);
  const pnl = record(payload.pnl);
  const metrics = record(payload.metrics);
  const coverage = record(metrics?.initialRiskCoverage);
  const activity = record(payload.activity);
  const cashFlow = record(payload.nonTradingCashFlow);
  const snapshot = record(payload.accountSnapshot);
  const integrity = record(payload.integrity);
  if (
    hasForbiddenIdentity(payload)
    || !validDate(payload.generatedAt)
    || !account
    || typeof account.accountKey !== 'string'
    || !/^[a-f0-9]{24}$/.test(account.accountKey)
    || typeof account.currency !== 'string'
    || account.currency.length < 1
    || account.currency.length > 12
    || (account.tradeMode !== 'demo' && account.tradeMode !== 'live')
    || !day
    || typeof day.key !== 'string'
    || !/^\d{4}-\d{2}-\d{2}$/.test(day.key)
    || day.basis !== 'mt5_broker_server_calendar_day'
    || day.complete !== true
    || !validDate(day.startUtc)
    || !validDate(day.endUtcExclusive)
    || Date.parse(day.endUtcExclusive) <= Date.parse(day.startUtc)
    || ![23, 24, 25].includes(Number(day.durationHours))
    || !pnl
    || ![pnl.grossProfit, pnl.commission, pnl.swap, pnl.fee, pnl.netTradingPnl].every(finite)
    || !metrics
    || ![metrics.closedPositions, metrics.wins, metrics.losses, metrics.breakeven].every(nonNegativeInteger)
    || !coverage
    || !nonNegativeInteger(coverage.coveredClosedPositions)
    || !nonNegativeInteger(coverage.totalClosedPositions)
    || !finite(coverage.ratio)
    || coverage.ratio < 0
    || coverage.ratio > 1
    || !activity
    || !nonNegativeInteger(activity.dealCount)
    || !cashFlow
    || cashFlow.excludedFromPnl !== true
    || !snapshot
    || snapshot.scope !== 'current_snapshot_not_account_day_close'
    || !integrity
    || integrity.immutableMt5DealHistory !== true
    || integrity.nonTradingCashFlowExcluded !== true
    || integrity.noMongoTradeReconstruction !== true
    || integrity.ticketsAndLoginExcluded !== true
    || !Array.isArray(payload.curve)
    || payload.curve.length > 500
    || !Array.isArray(payload.closedPositionSeries)
    || payload.closedPositionSeries.length > 500
    || !Array.isArray(payload.symbolBreakdown)
    || !Array.isArray(payload.attribution)
  ) return { available: false, reason: 'BROKER_DAILY_PNL_CONTRACT_INVALID' };
  return {
    available: true,
    accountKey: account.accountKey,
    accountDayKey: day.key,
    report: payload
  };
}

export function privateDailyReportId(accountKey: string, accountDayKey: string): string {
  return createHash('sha256')
    .update(`private_daily_pnl:v1:${accountKey}:${accountDayKey}`)
    .digest('hex');
}

export function privateDailyDeliverySettingKey(reportId: string): string | null {
  return /^[a-f0-9]{64}$/.test(reportId)
    ? `telegram_private_daily_pnl_delivery_v1:${reportId}`
    : null;
}

export function nextBrokerAccountDay(accountDayKey: string): string | null {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(accountDayKey)) return null;
  const current = new Date(`${accountDayKey}T00:00:00.000Z`);
  if (Number.isNaN(current.getTime()) || current.toISOString().slice(0, 10) !== accountDayKey) return null;
  current.setUTCDate(current.getUTCDate() + 1);
  return current.toISOString().slice(0, 10);
}

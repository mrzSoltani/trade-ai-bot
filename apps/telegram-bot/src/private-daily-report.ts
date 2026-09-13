import sharp from 'sharp';

export const PRIVATE_DAILY_REPORT_CONTRACT = 'telegram-private-daily-pnl-v1' as const;
export const MT5_DAILY_PNL_SCHEMA = 'mt5-account-daily-pnl-v1' as const;

type AttributionOwner = 'managed_unified_candidate' | 'managed_unified_learning_canary' | 'managed_application' | 'manual_or_external' | 'diagnostic_smoke' | 'unattributed';

type ClosedPositionRow = {
  symbol: string;
  closedAt: string;
  netPnl: number;
  volume: number;
  attribution: AttributionOwner;
};

export type PrivateDailyReport = {
  schemaVersion: typeof MT5_DAILY_PNL_SCHEMA;
  available: true;
  source: 'mt5_immutable_deal_history';
  generatedAt: string;
  account: {
    accountKey: string;
    currency: string;
    tradeMode: 'demo' | 'live';
  };
  accountDay: {
    key: string;
    basis: 'mt5_broker_server_calendar_day';
    startUtc: string;
    endUtcExclusive: string;
    startBrokerOffsetSeconds: number;
    endBrokerOffsetSeconds: number;
    durationHours: number;
    complete: true;
  };
  pnl: {
    grossProfit: number;
    commission: number;
    swap: number;
    fee: number;
    netTradingPnl: number;
  };
  metrics: {
    closedPositions: number;
    wins: number;
    losses: number;
    breakeven: number;
    winRate: number | null;
    profitFactor: number | null;
    totalVolume: number;
    best: ClosedPositionRow | null;
    worst: ClosedPositionRow | null;
    averageR: number | null;
    initialRiskCoverage: {
      coveredClosedPositions: number;
      totalClosedPositions: number;
      ratio: number;
    };
  };
  activity: {
    dealCount: number;
    entryDealCount: number;
    exitDealCount: number;
    affectedPositions: number;
    entryVolume: number;
    exitVolume: number;
  };
  curve: Array<{ timestamp: string; cumulativeNetPnl: number }>;
  closedPositionSeries: ClosedPositionRow[];
  symbolBreakdown: Array<{
    symbol: string;
    netTradingPnl: number;
    dealCount: number;
    entryVolume: number;
    exitVolume: number;
  }>;
  attribution: Array<{
    owner: AttributionOwner;
    netTradingPnl: number;
    dealCount: number;
  }>;
  nonTradingCashFlow: {
    dealCount: number;
    netAmount: number;
    excludedFromPnl: true;
  };
  accountSnapshot: {
    balance: number | null;
    equity: number | null;
    floatingPnl: number | null;
    observedAt: string | null;
    scope: 'current_snapshot_not_account_day_close';
  };
  integrity: {
    immutableMt5DealHistory: true;
    accountWideIncludesManualTrades: true;
    entryAndExitCostsIncludedWhenPosted: true;
    nonTradingCashFlowExcluded: true;
    noMongoTradeReconstruction: true;
    ticketsAndLoginExcluded: true;
    curveSourcePointCount: number;
    curvePointCount: number;
    curveTruncated: boolean;
    closedPositionSourceCount: number;
    closedPositionPointCount: number;
    closedPositionTruncated: boolean;
    positionHistoryUnavailableCount: number;
    queriedDealsMissingClock: number;
    averageRUnavailableWithoutImmutableInitialRisk: true;
  };
};

export type PrivateDailyPending = {
  contractVersion: typeof PRIVATE_DAILY_REPORT_CONTRACT;
  generatedAt: string;
  available: boolean;
  reason: string | null;
  reportId: string | null;
  report: PrivateDailyReport | null;
  delivery: {
    destination: 'telegram_admin_private';
    delivered: boolean;
    deliveredAt: string | null;
    messageId: number | null;
  } | null;
};

const WIDTH = 1120;
const HEIGHT = 620;
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
const nullableFinite = (value: unknown): number | null => finite(value) ? value : null;
const record = (value: unknown): Record<string, unknown> | null => value !== null
  && typeof value === 'object'
  && !Array.isArray(value)
  ? value as Record<string, unknown>
  : null;
const validDate = (value: unknown): value is string => typeof value === 'string'
  && Number.isFinite(Date.parse(value));
const nonNegativeInteger = (value: unknown): value is number => Number.isSafeInteger(value)
  && (value as number) >= 0;
const nonNegative = (value: unknown): value is number => finite(value) && value >= 0;
const boundedRatio = (value: unknown): value is number => finite(value) && value >= 0 && value <= 1;
const approximately = (left: number, right: number): boolean => Math.abs(left - right)
  <= 1e-6 * Math.max(1, Math.abs(left), Math.abs(right));
const safeText = (value: unknown, maximum = 100): string | null => typeof value === 'string'
  && value.trim().length > 0
  && value.trim().length <= maximum
  ? value.trim()
  : null;
const xml = (value: unknown): string => String(value ?? '')
  .replaceAll('&', '&amp;')
  .replaceAll('<', '&lt;')
  .replaceAll('>', '&gt;')
  .replaceAll('"', '&quot;')
  .replaceAll("'", '&apos;');

function closedPosition(value: unknown): ClosedPositionRow | null {
  const item = record(value);
  const symbol = safeText(item?.symbol, 32);
  const attribution = item?.attribution;
  if (
    !item
    || !symbol
    || !validDate(item.closedAt)
    || !finite(item.netPnl)
    || !nonNegative(item.volume)
    || (attribution !== 'managed_unified_candidate'
      && attribution !== 'managed_unified_learning_canary'
      && attribution !== 'managed_application'
      && attribution !== 'manual_or_external'
      && attribution !== 'diagnostic_smoke'
      && attribution !== 'unattributed')
  ) return null;
  return {
    symbol: symbol.toUpperCase(),
    closedAt: item.closedAt,
    netPnl: item.netPnl,
    volume: item.volume,
    attribution
  };
}

function parseReport(value: unknown): PrivateDailyReport | null {
  const raw = record(value);
  const account = record(raw?.account);
  const day = record(raw?.accountDay);
  const pnl = record(raw?.pnl);
  const metrics = record(raw?.metrics);
  const activity = record(raw?.activity);
  const cashFlow = record(raw?.nonTradingCashFlow);
  const snapshot = record(raw?.accountSnapshot);
  const integrity = record(raw?.integrity);
  if (
    !raw
    || raw.schemaVersion !== MT5_DAILY_PNL_SCHEMA
    || raw.available !== true
    || raw.source !== 'mt5_immutable_deal_history'
    || !validDate(raw.generatedAt)
    || !account
    || typeof account.accountKey !== 'string'
    || !/^[a-f0-9]{24}$/.test(account.accountKey)
    || !safeText(account.currency, 12)
    || (account.tradeMode !== 'demo' && account.tradeMode !== 'live')
    || !day
    || typeof day.key !== 'string'
    || !/^\d{4}-\d{2}-\d{2}$/.test(day.key)
    || day.basis !== 'mt5_broker_server_calendar_day'
    || !validDate(day.startUtc)
    || !validDate(day.endUtcExclusive)
    || Date.parse(day.endUtcExclusive) <= Date.parse(day.startUtc)
    || !Number.isSafeInteger(day.startBrokerOffsetSeconds)
    || !Number.isSafeInteger(day.endBrokerOffsetSeconds)
    || !finite(day.durationHours)
    || ![23, 24, 25].includes(day.durationHours)
    || day.complete !== true
    || !pnl
    || ![pnl.grossProfit, pnl.commission, pnl.swap, pnl.fee, pnl.netTradingPnl].every(finite)
    || !metrics
    || ![metrics.closedPositions, metrics.wins, metrics.losses, metrics.breakeven].every(nonNegativeInteger)
    || Number(metrics.wins) + Number(metrics.losses) + Number(metrics.breakeven) !== metrics.closedPositions
    || (metrics.winRate !== null && !boundedRatio(metrics.winRate))
    || (metrics.profitFactor !== null && !nonNegative(metrics.profitFactor))
    || !nonNegative(metrics.totalVolume)
    || (metrics.averageR !== null && !finite(metrics.averageR))
    || !record(metrics.initialRiskCoverage)
    || !activity
    || ![activity.dealCount, activity.entryDealCount, activity.exitDealCount, activity.affectedPositions].every(nonNegativeInteger)
    || !nonNegative(activity.entryVolume)
    || !nonNegative(activity.exitVolume)
    || !Array.isArray(raw.curve)
    || raw.curve.length > 500
    || !Array.isArray(raw.closedPositionSeries)
    || raw.closedPositionSeries.length > 500
    || !Array.isArray(raw.symbolBreakdown)
    || raw.symbolBreakdown.length > 100
    || !Array.isArray(raw.attribution)
    || raw.attribution.length > 100
    || !cashFlow
    || !nonNegativeInteger(cashFlow.dealCount)
    || !finite(cashFlow.netAmount)
    || cashFlow.excludedFromPnl !== true
    || !snapshot
    || (snapshot.balance !== null && !finite(snapshot.balance))
    || (snapshot.equity !== null && !finite(snapshot.equity))
    || (snapshot.floatingPnl !== null && !finite(snapshot.floatingPnl))
    || (snapshot.observedAt !== null && !validDate(snapshot.observedAt))
    || snapshot.scope !== 'current_snapshot_not_account_day_close'
    || !integrity
    || integrity.immutableMt5DealHistory !== true
    || integrity.accountWideIncludesManualTrades !== true
    || integrity.entryAndExitCostsIncludedWhenPosted !== true
    || integrity.nonTradingCashFlowExcluded !== true
    || integrity.noMongoTradeReconstruction !== true
    || integrity.ticketsAndLoginExcluded !== true
    || !nonNegativeInteger(integrity.curveSourcePointCount)
    || !nonNegativeInteger(integrity.curvePointCount)
    || typeof integrity.curveTruncated !== 'boolean'
    || !nonNegativeInteger(integrity.closedPositionSourceCount)
    || !nonNegativeInteger(integrity.closedPositionPointCount)
    || typeof integrity.closedPositionTruncated !== 'boolean'
    || !nonNegativeInteger(integrity.positionHistoryUnavailableCount)
    || !nonNegativeInteger(integrity.queriedDealsMissingClock)
    || integrity.averageRUnavailableWithoutImmutableInitialRisk !== true
  ) return null;
  const initialRiskCoverage = record(metrics.initialRiskCoverage)!;
  if (
    !nonNegativeInteger(initialRiskCoverage.coveredClosedPositions)
    || !nonNegativeInteger(initialRiskCoverage.totalClosedPositions)
    || !boundedRatio(initialRiskCoverage.ratio)
    || initialRiskCoverage.coveredClosedPositions > initialRiskCoverage.totalClosedPositions
    || initialRiskCoverage.totalClosedPositions !== metrics.closedPositions
  ) return null;
  const best = metrics.best === null ? null : closedPosition(metrics.best);
  const worst = metrics.worst === null ? null : closedPosition(metrics.worst);
  if ((metrics.best !== null && !best) || (metrics.worst !== null && !worst)) return null;
  const curve = raw.curve.flatMap((value) => {
    const item = record(value);
    return item && validDate(item.timestamp) && finite(item.cumulativeNetPnl)
      ? [{ timestamp: item.timestamp, cumulativeNetPnl: item.cumulativeNetPnl }]
      : [];
  });
  const closedPositions = raw.closedPositionSeries.map(closedPosition);
  if (curve.length !== raw.curve.length || closedPositions.some((item) => item === null)) return null;
  const symbolBreakdown = raw.symbolBreakdown.flatMap((value) => {
    const item = record(value);
    const symbol = safeText(item?.symbol, 32);
    if (
      !item || !symbol || !finite(item.netTradingPnl) || !nonNegativeInteger(item.dealCount)
      || !nonNegative(item.entryVolume) || !nonNegative(item.exitVolume)
    ) return [];
    return [{
      symbol: symbol.toUpperCase(),
      netTradingPnl: item.netTradingPnl,
      dealCount: item.dealCount,
      entryVolume: item.entryVolume,
      exitVolume: item.exitVolume
    }];
  });
  const attribution = raw.attribution.flatMap((value) => {
    const item = record(value);
    const owner = item?.owner;
    return item
      && (owner === 'managed_unified_candidate'
        || owner === 'managed_unified_learning_canary'
        || owner === 'managed_application'
        || owner === 'manual_or_external'
        || owner === 'diagnostic_smoke'
        || owner === 'unattributed')
      && finite(item.netTradingPnl)
      && nonNegativeInteger(item.dealCount)
      ? [{ owner: owner as AttributionOwner, netTradingPnl: item.netTradingPnl, dealCount: item.dealCount }]
      : [];
  });
  if (symbolBreakdown.length !== raw.symbolBreakdown.length || attribution.length !== raw.attribution.length) return null;
  const startMs = Date.parse(day.startUtc as string);
  const endMs = Date.parse(day.endUtcExclusive as string);
  const chronologicalWithinDay = <T extends { timestamp: string }>(values: T[]): boolean => values.every((item, index) => {
    const timestamp = Date.parse(item.timestamp);
    const previous = index > 0 ? Date.parse(values[index - 1]!.timestamp) : startMs;
    return timestamp >= startMs && timestamp < endMs && timestamp >= previous;
  });
  const closedWithinDay = (closedPositions as ClosedPositionRow[]).every((item) => {
    const timestamp = Date.parse(item.closedAt);
    return timestamp >= startMs && timestamp < endMs;
  });
  const symbolTotal = symbolBreakdown.reduce((sum, item) => sum + item.netTradingPnl, 0);
  const attributionTotal = attribution.reduce((sum, item) => sum + item.netTradingPnl, 0);
  const expectedNet = pnl.netTradingPnl as number;
  if (
    integrity.curvePointCount !== curve.length
    || integrity.curveSourcePointCount < curve.length
    || integrity.closedPositionPointCount !== closedPositions.length
    || integrity.closedPositionSourceCount < closedPositions.length
    || integrity.curveSourcePointCount !== activity.dealCount
    || integrity.closedPositionSourceCount !== metrics.closedPositions
    || integrity.curveTruncated !== (integrity.curveSourcePointCount > integrity.curvePointCount)
    || integrity.closedPositionTruncated !== (integrity.closedPositionSourceCount > integrity.closedPositionPointCount)
    || !chronologicalWithinDay(curve)
    || !closedWithinDay
    || (curve.length > 0 && !approximately(curve.at(-1)!.cumulativeNetPnl, expectedNet))
    || !approximately(symbolTotal, expectedNet)
    || !approximately(attributionTotal, expectedNet)
    || !approximately(
      Number(pnl.grossProfit) + Number(pnl.commission) + Number(pnl.swap) + Number(pnl.fee),
      expectedNet
    )
  ) return null;
  return {
    schemaVersion: MT5_DAILY_PNL_SCHEMA,
    available: true,
    source: 'mt5_immutable_deal_history',
    generatedAt: raw.generatedAt,
    account: {
      accountKey: String(account.accountKey),
      currency: String(account.currency).toUpperCase(),
      tradeMode: account.tradeMode
    },
    accountDay: {
      key: day.key,
      basis: 'mt5_broker_server_calendar_day',
      startUtc: day.startUtc,
      endUtcExclusive: day.endUtcExclusive,
      startBrokerOffsetSeconds: day.startBrokerOffsetSeconds as number,
      endBrokerOffsetSeconds: day.endBrokerOffsetSeconds as number,
      durationHours: day.durationHours,
      complete: true
    },
    pnl: {
      grossProfit: pnl.grossProfit as number,
      commission: pnl.commission as number,
      swap: pnl.swap as number,
      fee: pnl.fee as number,
      netTradingPnl: pnl.netTradingPnl as number
    },
    metrics: {
      closedPositions: metrics.closedPositions as number,
      wins: metrics.wins as number,
      losses: metrics.losses as number,
      breakeven: metrics.breakeven as number,
      winRate: nullableFinite(metrics.winRate),
      profitFactor: nullableFinite(metrics.profitFactor),
      totalVolume: metrics.totalVolume as number,
      best,
      worst,
      averageR: nullableFinite(metrics.averageR),
      initialRiskCoverage: {
        coveredClosedPositions: initialRiskCoverage.coveredClosedPositions as number,
        totalClosedPositions: initialRiskCoverage.totalClosedPositions as number,
        ratio: initialRiskCoverage.ratio as number
      }
    },
    activity: {
      dealCount: activity.dealCount as number,
      entryDealCount: activity.entryDealCount as number,
      exitDealCount: activity.exitDealCount as number,
      affectedPositions: activity.affectedPositions as number,
      entryVolume: activity.entryVolume as number,
      exitVolume: activity.exitVolume as number
    },
    curve,
    closedPositionSeries: closedPositions as ClosedPositionRow[],
    symbolBreakdown,
    attribution,
    nonTradingCashFlow: {
      dealCount: cashFlow.dealCount as number,
      netAmount: cashFlow.netAmount as number,
      excludedFromPnl: true
    },
    accountSnapshot: {
      balance: nullableFinite(snapshot.balance),
      equity: nullableFinite(snapshot.equity),
      floatingPnl: nullableFinite(snapshot.floatingPnl),
      observedAt: snapshot.observedAt as string | null,
      scope: 'current_snapshot_not_account_day_close'
    },
    integrity: {
      immutableMt5DealHistory: true,
      accountWideIncludesManualTrades: true,
      entryAndExitCostsIncludedWhenPosted: true,
      nonTradingCashFlowExcluded: true,
      noMongoTradeReconstruction: true,
      ticketsAndLoginExcluded: true,
      curveSourcePointCount: integrity.curveSourcePointCount as number,
      curvePointCount: integrity.curvePointCount as number,
      curveTruncated: integrity.curveTruncated as boolean,
      closedPositionSourceCount: integrity.closedPositionSourceCount as number,
      closedPositionPointCount: integrity.closedPositionPointCount as number,
      closedPositionTruncated: integrity.closedPositionTruncated as boolean,
      positionHistoryUnavailableCount: integrity.positionHistoryUnavailableCount as number,
      queriedDealsMissingClock: integrity.queriedDealsMissingClock as number,
      averageRUnavailableWithoutImmutableInitialRisk: true
    }
  };
}

export function parsePrivateDailyPending(value: unknown): PrivateDailyPending {
  const payload = record(value);
  if (
    !payload
    || payload.contractVersion !== PRIVATE_DAILY_REPORT_CONTRACT
    || !validDate(payload.generatedAt)
    || typeof payload.available !== 'boolean'
  ) throw new Error('PRIVATE_DAILY_REPORT_CONTRACT_INVALID');
  if (payload.available === false) {
    return {
      contractVersion: PRIVATE_DAILY_REPORT_CONTRACT,
      generatedAt: payload.generatedAt,
      available: false,
      reason: safeText(payload.reason, 200) ?? 'BROKER_DAILY_PNL_UNAVAILABLE',
      reportId: null,
      report: null,
      delivery: null
    };
  }
  const report = parseReport(payload.report);
  const delivery = record(payload.delivery);
  if (
    !report
    || typeof payload.reportId !== 'string'
    || !/^[a-f0-9]{64}$/.test(payload.reportId)
    || !delivery
    || delivery.destination !== 'telegram_admin_private'
    || typeof delivery.delivered !== 'boolean'
    || (delivery.deliveredAt !== null && !validDate(delivery.deliveredAt))
    || (delivery.messageId !== null && (!Number.isSafeInteger(delivery.messageId) || Number(delivery.messageId) < 1))
  ) throw new Error('PRIVATE_DAILY_REPORT_CONTRACT_INVALID');
  return {
    contractVersion: PRIVATE_DAILY_REPORT_CONTRACT,
    generatedAt: payload.generatedAt,
    available: true,
    reason: null,
    reportId: payload.reportId,
    report,
    delivery: {
      destination: 'telegram_admin_private',
      delivered: delivery.delivered,
      deliveredAt: delivery.deliveredAt as string | null,
      messageId: delivery.messageId as number | null
    }
  };
}

function amount(value: number | null, currency: string, digits = 2): string {
  if (value === null || !Number.isFinite(value)) return 'N/A';
  return `${value > 0 ? '+' : ''}${value.toFixed(digits)} ${currency}`;
}

function ratio(value: number | null): string {
  return value === null || !Number.isFinite(value) ? 'N/A' : value.toFixed(2);
}

function percent(value: number | null): string {
  return value === null || !Number.isFinite(value) ? 'N/A' : `${(value * 100).toFixed(1)}%`;
}

export function buildPrivateDailyCaption(report: PrivateDailyReport): string {
  const currency = report.account.currency;
  const best = report.metrics.best;
  const worst = report.metrics.worst;
  const snapshot = report.accountSnapshot;
  const attribution = new Map(report.attribution.map((item) => [item.owner, item]));
  const attributionAmount = (owner: PrivateDailyReport['attribution'][number]['owner']): string => {
    const item = attribution.get(owner);
    return item ? `${amount(item.netTradingPnl, currency)} / ${item.dealCount} deal` : 'N/A';
  };
  const manual = attribution.get('manual_or_external');
  const externalActivity = Boolean(
    (manual && (manual.dealCount > 0 || manual.netTradingPnl !== 0))
    || report.nonTradingCashFlow.dealCount > 0
    || report.nonTradingCashFlow.netAmount !== 0
  );
  return [
    `📊 کل حساب MT5 در روز بروکر — گزارش خصوصی ${report.account.tradeMode.toUpperCase()}`,
    `روز حساب بروکر: ${report.accountDay.key} | ${report.accountDay.durationHours.toFixed(1)} ساعت`,
    `خالص معاملاتی: ${amount(report.pnl.netTradingPnl, currency)} | سود ناخالص: ${amount(report.pnl.grossProfit, currency)}`,
    `کمیسیون: ${amount(report.pnl.commission, currency)} | سواپ: ${amount(report.pnl.swap, currency)} | Fee: ${amount(report.pnl.fee, currency)}`,
    `بسته‌شده: ${report.metrics.closedPositions} | برد ${report.metrics.wins} | باخت ${report.metrics.losses} | سربه‌سر ${report.metrics.breakeven}`,
    `نرخ برد: ${percent(report.metrics.winRate)} | PF: ${ratio(report.metrics.profitFactor)} | میانگین R: ${ratio(report.metrics.averageR)} | حجم: ${report.metrics.totalVolume.toFixed(2)}`,
    `بهترین: ${best ? `${best.symbol} ${amount(best.netPnl, currency)}` : 'N/A'} | بدترین: ${worst ? `${worst.symbol} ${amount(worst.netPnl, currency)}` : 'N/A'}`,
    `Attribution — Unified: ${attributionAmount('managed_unified_candidate')} | Learning canary: ${attributionAmount('managed_unified_learning_canary')} | Application: ${attributionAmount('managed_application')}`,
    `دستی/بیرونی: ${attributionAmount('manual_or_external')} | Diagnostic smoke: ${attributionAmount('diagnostic_smoke')} | نامشخص: ${attributionAmount('unattributed')}`,
    `اسنپ‌شات فعلی، نه مانده پایان آن روز — Balance: ${amount(snapshot.balance, currency)} | Equity: ${amount(snapshot.equity, currency)} | Floating: ${amount(snapshot.floatingPnl, currency)}`,
    `جریان غیرمعاملاتیِ خارج از netTradingPnl: ${amount(report.nonTradingCashFlow.netAmount, currency)} (${report.nonTradingCashFlow.dealCount} deal)`,
    ...(externalActivity ? ['⚠️ فعالیت دستی/خارجی یا cash-flow غیرمعاملاتی در حساب مشاهده شده و جدا گزارش شده است.'] : []),
    ...(report.integrity.queriedDealsMissingClock > 0
      ? [`⚠️ ${report.integrity.queriedDealsMissingClock} Deal بدون ساعت immutable بود؛ انتساب روز ممکن است ناقص باشد.`]
      : []),
    ...(report.integrity.positionHistoryUnavailableCount > 0
      ? [`⚠️ تاریخچهٔ ${report.integrity.positionHistoryUnavailableCount} پوزیشن در دسترس نبود؛ برد/باخت/بهترین/بدترین/attribution ممکن است ناقص باشد؛ net deal-day جداست.`]
      : []),
    'منبع: deal history غیرقابل‌تغییر MT5؛ Mongo/Paper در این گزارش استفاده نشده است.'
  ].join('\n').slice(0, 1000);
}

export function hasPrivateDailyChartData(report: PrivateDailyReport): boolean {
  return report.curve.length > 0;
}

export function buildPrivateDailySvg(report: PrivateDailyReport): string {
  if (!hasPrivateDailyChartData(report)) throw new Error('PRIVATE_DAILY_REPORT_CHART_DATA_UNAVAILABLE');
  const currency = report.account.currency;
  const plot = { left: 74, top: 238, right: 1040, bottom: 510 };
  const points = report.curve;
  const values = [0, ...points.map((point) => point.cumulativeNetPnl)];
  const rawMin = Math.min(...values);
  const rawMax = Math.max(...values);
  const span = Math.max(rawMax - rawMin, Math.max(Math.abs(rawMax), 1) * .05);
  const minimum = rawMin - span * .12;
  const maximum = rawMax + span * .12;
  const startMs = Date.parse(report.accountDay.startUtc);
  const endMs = Date.parse(report.accountDay.endUtcExclusive);
  const x = (timestamp: string): number => plot.left
    + (Date.parse(timestamp) - startMs) / Math.max(1, endMs - startMs) * (plot.right - plot.left);
  const y = (value: number): number => plot.bottom
    - (value - minimum) / (maximum - minimum) * (plot.bottom - plot.top);
  const path = points.map((point, index) => `${index === 0 ? 'M' : 'L'}${x(point.timestamp).toFixed(1)},${y(point.cumulativeNetPnl).toFixed(1)}`).join(' ');
  const last = points.at(-1)!;
  const netColor = report.pnl.netTradingPnl >= 0 ? '#34d399' : '#fb7185';
  const card = (xValue: number, label: string, value: string, color: string): string => [
    `<rect x="${xValue}" y="108" width="235" height="94" rx="18" fill="#101f32" stroke="#24364e"/>`,
    `<text x="${xValue + 18}" y="140" fill="#94a3b8" font-family="Arial,sans-serif" font-size="15">${xml(label)}</text>`,
    `<text x="${xValue + 18}" y="178" fill="${color}" font-family="Arial,sans-serif" font-size="25" font-weight="700">${xml(value)}</text>`
  ].join('');
  const body: string[] = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    `<svg xmlns="http://www.w3.org/2000/svg" width="${WIDTH}" height="${HEIGHT}" viewBox="0 0 ${WIDTH} ${HEIGHT}">`,
    '<rect width="1120" height="620" fill="#07111f"/>',
    '<rect x="30" y="26" width="1060" height="568" rx="24" fill="#0b1728" stroke="#213147" stroke-width="2"/>',
    `<text x="70" y="70" fill="#f8fafc" font-family="Arial,sans-serif" font-size="28" font-weight="700">FULL MT5 ACCOUNT · BROKER-DAY REALIZED P&amp;L</text>`,
    `<text x="1050" y="70" text-anchor="end" fill="#60a5fa" font-family="Arial,sans-serif" font-size="21" font-weight="700">${xml(report.accountDay.key)} · ${xml(report.account.tradeMode.toUpperCase())}</text>`,
    card(70, 'NET TRADING P&L', amount(report.pnl.netTradingPnl, currency), netColor),
    card(325, 'CLOSED POSITIONS', String(report.metrics.closedPositions), '#60a5fa'),
    card(580, 'WIN RATE', percent(report.metrics.winRate), '#fbbf24'),
    card(835, 'PROFIT FACTOR', ratio(report.metrics.profitFactor), '#c084fc')
  ];
  for (let index = 0; index <= 4; index += 1) {
    const gridY = plot.top + index / 4 * (plot.bottom - plot.top);
    const value = maximum - index / 4 * (maximum - minimum);
    body.push(`<line x1="${plot.left}" y1="${gridY.toFixed(1)}" x2="${plot.right}" y2="${gridY.toFixed(1)}" stroke="#1c2b3f"/>`);
    body.push(`<text x="${plot.left - 12}" y="${(gridY + 5).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-family="Arial,sans-serif" font-size="13">${xml(value.toFixed(2))}</text>`);
  }
  const zeroY = y(0);
  body.push(`<line x1="${plot.left}" y1="${zeroY.toFixed(1)}" x2="${plot.right}" y2="${zeroY.toFixed(1)}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="6 6"/>`);
  body.push(`<path d="${path}" fill="none" stroke="${netColor}" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>`);
  for (const point of points) {
    body.push(`<circle cx="${x(point.timestamp).toFixed(1)}" cy="${y(point.cumulativeNetPnl).toFixed(1)}" r="4" fill="${point.cumulativeNetPnl >= 0 ? '#34d399' : '#fb7185'}"/>`);
  }
  body.push(`<circle cx="${x(last.timestamp).toFixed(1)}" cy="${y(last.cumulativeNetPnl).toFixed(1)}" r="7" fill="${netColor}" stroke="#f8fafc" stroke-width="2"/>`);
  body.push(`<text x="${plot.left}" y="542" fill="#94a3b8" font-family="Arial,sans-serif" font-size="14">BROKER DAY START</text>`);
  body.push(`<text x="${plot.right}" y="542" text-anchor="end" fill="#94a3b8" font-family="Arial,sans-serif" font-size="14">BROKER DAY END · ${report.accountDay.durationHours.toFixed(1)}H</text>`);
  body.push(`<text x="70" y="574" fill="#cbd5e1" font-family="Arial,sans-serif" font-size="15" font-weight="700">W ${report.metrics.wins} · L ${report.metrics.losses} · BE ${report.metrics.breakeven} · VOL ${report.metrics.totalVolume.toFixed(2)} · AVG R ${ratio(report.metrics.averageR)}</text>`);
  body.push('<text x="1050" y="574" text-anchor="end" fill="#64748b" font-family="Arial,sans-serif" font-size="13">IMMUTABLE MT5 DEAL HISTORY · NON-TRADING CASH FLOWS EXCLUDED</text>');
  body.push('</svg>');
  return body.join('');
}

export async function renderPrivateDailyPng(report: PrivateDailyReport): Promise<{
  filename: string;
  caption: string;
  png: Buffer;
}> {
  const svg = buildPrivateDailySvg(report);
  const png = await sharp(Buffer.from(svg, 'utf8'), { density: 144 })
    .resize(WIDTH, HEIGHT, { fit: 'fill' })
    .png({ compressionLevel: 9, adaptiveFiltering: true })
    .toBuffer();
  return {
    filename: `private-daily-pnl-${report.accountDay.key}.png`,
    caption: buildPrivateDailyCaption(report),
    png
  };
}

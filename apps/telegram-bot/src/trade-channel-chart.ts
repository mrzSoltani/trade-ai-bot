import sharp from 'sharp';

export const TRADE_CHANNEL_CONTRACT_VERSION = 'mt5-trade-channel-v1' as const;

export const TRADE_CHANNEL_EXIT_REASONS = [
  'full_take_profit',
  'initial_stop_loss',
  'trailing_stop_loss',
  'manual_exit',
  'strategy_exit',
  'breakeven',
  'other'
] as const;

export type TradeChannelExitReason = typeof TRADE_CHANNEL_EXIT_REASONS[number];

export type TradeChannelPublicPresentation = {
  privacy: boolean;
  style: 'discreet' | 'verified';
  accountVisibility: 'hidden' | 'mode';
  identityVisibility: 'hidden' | 'ticket';
  reasonStyle: 'concise' | 'detailed';
  brand: string;
};

export type TradeChannelCandle = {
  timestamp: string;
  open: number;
  high: number;
  low: number;
  close: number;
  tickVolume: number;
};

export type TradeChannelTechnicalAnalysis = {
  version: 'entry-technical-snapshot-v1';
  basis: 'entry_time_only';
  status: 'available' | 'partial' | 'unavailable';
  provenance:
    | 'decision_snapshot_plus_pre_entry_closed_candles'
    | 'immutable_decision_snapshot'
    | 'bounded_pre_entry_closed_candles'
    | 'unavailable';
  asOf: string;
  trend: 'aligned' | 'neutral' | 'opposed' | 'unavailable';
  momentum: 'aligned' | 'neutral' | 'opposed' | 'unavailable';
  volatility: 'quiet' | 'normal' | 'elevated' | 'unavailable';
  support: number | null;
  resistance: number | null;
  session: 'asia' | 'london' | 'new_york' | 'overlap' | 'off_session' | 'unavailable';
  confluence: 'strong_aligned' | 'aligned' | 'mixed' | 'opposed' | 'unavailable';
  confluenceScore: number | null;
  evidenceCount: number;
  candleCount: number;
};

export type TradeChannelEvent = {
  contractVersion: typeof TRADE_CHANNEL_CONTRACT_VERSION;
  eventKey: string;
  kind: 'entry' | 'exit';
  id: string;
  positionId: string | null;
  tradeId: string | null;
  source: 'demo' | 'live';
  symbol: string;
  brokerSymbol: string;
  brokerPositionTicket: number | null;
  strategy: string;
  modelVersion: string | null;
  direction: 'buy' | 'sell';
  lot: number;
  entryPrice: number;
  initialStopLoss: number;
  currentStopLoss: number;
  takeProfit: number;
  effectiveRiskReward: number | null;
  exitPrice: number | null;
  exitPriceProvenance: 'mt5_immutable_exit_deal_history' | null;
  pnl: number | null;
  rMultiple: number | null;
  maxFavorableR: number | null;
  maxAdverseR: number | null;
  peakToExitGivebackR: number | null;
  barsHeld: number;
  result: 'open' | 'win' | 'loss' | 'breakeven';
  exitReasonCategory: TradeChannelExitReason | null;
  closedAtProvenance: 'mt5_exit_deal_time_msc' | 'mt5_exit_deal_time' | 'api_receipt_after_verified_history_clock_missing' | null;
  signalTiming: 'real_time_condition_confirmed' | 'durable_pre_entry_plan';
  planType: 'runtime_same_cycle_decision' | 'durable_conditional_pre_entry_plan';
  durablePlanCreatedAt: string | null;
  openedAt: string;
  eventAt: string;
  entryChannelMessageId: number | null;
  entryChannelId: string | null;
  entryChannelThreadId: number | null;
  technicalAnalysis: TradeChannelTechnicalAnalysis;
  chart: {
    timeframe: 'M1' | 'M5' | 'M15' | 'H1';
    dataStatus: 'available' | 'insufficient_closed_candles';
    source: 'stored_closed_mt5_candles';
    windowStart: string;
    windowEnd: string;
    candles: TradeChannelCandle[];
  };
};

export type TradeChannelPendingResponse = {
  contractVersion: typeof TRADE_CHANNEL_CONTRACT_VERSION;
  generatedAt: string;
  sources: Array<'demo' | 'live'>;
  lookbackMinutes: number;
  events: TradeChannelEvent[];
};

type TradeChart = { filename: string; caption: string; svg: string };

const WIDTH = 1280;
const HEIGHT = 800;
const PLOT = { left: 104, top: 118, right: 1080, bottom: 586 };
const TELEGRAM_PHOTO_CAPTION_LIMIT = 1024;
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
const positive = (value: unknown): value is number => finite(value) && value > 0;
const record = (value: unknown): Record<string, unknown> | null => value !== null && typeof value === 'object'
  ? value as Record<string, unknown>
  : null;
const xml = (value: unknown): string => String(value ?? '')
  .replaceAll('&', '&amp;')
  .replaceAll('<', '&lt;')
  .replaceAll('>', '&gt;')
  .replaceAll('"', '&quot;')
  .replaceAll("'", '&apos;');
const dateValid = (value: unknown): value is string => typeof value === 'string' && Number.isFinite(Date.parse(value));
const nullableFinite = (value: unknown): number | null => finite(value) ? value : null;
const nullablePositive = (value: unknown): number | null => positive(value) ? value : null;
const nullablePositiveInteger = (value: unknown): number | null =>
  positive(value) && Number.isSafeInteger(value) ? value : null;

function unavailableTechnical(asOf: string): TradeChannelTechnicalAnalysis {
  return {
    version: 'entry-technical-snapshot-v1',
    basis: 'entry_time_only',
    status: 'unavailable',
    provenance: 'unavailable',
    asOf,
    trend: 'unavailable',
    momentum: 'unavailable',
    volatility: 'unavailable',
    support: null,
    resistance: null,
    session: 'unavailable',
    confluence: 'unavailable',
    confluenceScore: null,
    evidenceCount: 0,
    candleCount: 0
  };
}

function parseTechnicalAnalysis(
  value: unknown,
  openedAt: string
): TradeChannelTechnicalAnalysis {
  const item = record(value);
  const fallback = unavailableTechnical(openedAt);
  if (!item) return fallback;
  const states = ['aligned', 'neutral', 'opposed', 'unavailable'] as const;
  const volatilities = ['quiet', 'normal', 'elevated', 'unavailable'] as const;
  const sessions = ['asia', 'london', 'new_york', 'overlap', 'off_session', 'unavailable'] as const;
  const confluences = ['strong_aligned', 'aligned', 'mixed', 'opposed', 'unavailable'] as const;
  const statuses = ['available', 'partial', 'unavailable'] as const;
  const provenances = [
    'decision_snapshot_plus_pre_entry_closed_candles',
    'immutable_decision_snapshot',
    'bounded_pre_entry_closed_candles',
    'unavailable'
  ] as const;
  const enumValue = <T extends string>(raw: unknown, allowed: readonly T[]): T | null =>
    typeof raw === 'string' && allowed.includes(raw as T) ? raw as T : null;
  const status = enumValue(item.status, statuses);
  const provenance = enumValue(item.provenance, provenances);
  const trend = enumValue(item.trend, states);
  const momentum = enumValue(item.momentum, states);
  const volatility = enumValue(item.volatility, volatilities);
  const session = enumValue(item.session, sessions);
  const confluence = enumValue(item.confluence, confluences);
  const support = item.support === null ? null : nullablePositive(item.support);
  const resistance = item.resistance === null ? null : nullablePositive(item.resistance);
  const confluenceScore = item.confluenceScore === null
    ? null
    : nullableFinite(item.confluenceScore);
  const evidenceCount = nullablePositiveInteger(item.evidenceCount)
    ?? (item.evidenceCount === 0 ? 0 : null);
  const candleCount = nullablePositiveInteger(item.candleCount)
    ?? (item.candleCount === 0 ? 0 : null);
  if (
    item.version !== 'entry-technical-snapshot-v1'
    || item.basis !== 'entry_time_only'
    || !dateValid(item.asOf)
    || Date.parse(item.asOf) !== Date.parse(openedAt)
    || status === null
    || provenance === null
    || trend === null
    || momentum === null
    || volatility === null
    || session === null
    || confluence === null
    || (item.support !== null && support === null)
    || (item.resistance !== null && resistance === null)
    || (support !== null && resistance !== null && support > resistance)
    || (item.confluenceScore !== null
      && (confluenceScore === null || confluenceScore < -1 || confluenceScore > 1))
    || evidenceCount === null
    || evidenceCount > 16
    || candleCount === null
    || candleCount > 80
    || (status === 'unavailable' && provenance !== 'unavailable')
  ) return fallback;
  return {
    version: 'entry-technical-snapshot-v1',
    basis: 'entry_time_only',
    status,
    provenance,
    asOf: item.asOf,
    trend,
    momentum,
    volatility,
    support,
    resistance,
    session,
    confluence,
    confluenceScore,
    evidenceCount,
    candleCount
  };
}

function parseCandle(value: unknown): TradeChannelCandle | null {
  const item = record(value);
  if (!item || !dateValid(item.timestamp)) return null;
  if (![item.open, item.high, item.low, item.close].every(positive)) return null;
  const open = item.open as number;
  const high = item.high as number;
  const low = item.low as number;
  const close = item.close as number;
  if (high < Math.max(open, close) || low > Math.min(open, close)) return null;
  return {
    timestamp: item.timestamp as string,
    open,
    high,
    low,
    close,
    tickVolume: Math.max(0, finite(item.tickVolume) ? item.tickVolume : 0)
  };
}

export function parseTradeChannelPending(value: unknown): TradeChannelPendingResponse {
  const payload = record(value);
  if (!payload || payload.contractVersion !== TRADE_CHANNEL_CONTRACT_VERSION || !Array.isArray(payload.events)) {
    throw new Error('TRADE_CHANNEL_RESPONSE_CONTRACT_INVALID');
  }
  const events = payload.events.flatMap((raw): TradeChannelEvent[] => {
    const item = record(raw);
    const chart = record(item?.chart);
    if (
      !item
      || item.contractVersion !== TRADE_CHANNEL_CONTRACT_VERSION
      || (item.kind !== 'entry' && item.kind !== 'exit')
      || (item.source !== 'demo' && item.source !== 'live')
      || (item.direction !== 'buy' && item.direction !== 'sell')
      || typeof item.eventKey !== 'string'
      || typeof item.id !== 'string'
      || typeof item.symbol !== 'string'
      || !positive(item.entryPrice)
      || !positive(item.initialStopLoss)
      || !positive(item.takeProfit)
      || !dateValid(item.openedAt)
      || !dateValid(item.eventAt)
      || !chart
      || !['M1', 'M5', 'M15', 'H1'].includes(String(chart.timeframe))
      || !Array.isArray(chart.candles)
      || chart.candles.length > 240
    ) return [];
    const candles = chart.candles.map(parseCandle).filter((candle): candle is TradeChannelCandle => candle !== null);
    if (candles.length !== chart.candles.length) return [];
    if (item.kind === 'exit' && (!positive(item.exitPrice) || !finite(item.pnl))) return [];
    if (
      (item.direction === 'buy' && !(item.initialStopLoss < item.entryPrice && item.entryPrice < item.takeProfit))
      || (item.direction === 'sell' && !(item.takeProfit < item.entryPrice && item.entryPrice < item.initialStopLoss))
    ) return [];
    if (
      (item.kind === 'entry' && item.result !== 'open')
      || (item.kind === 'exit' && item.result !== 'win' && item.result !== 'loss' && item.result !== 'breakeven')
    ) return [];
    const result = item.result === 'win' || item.result === 'loss' || item.result === 'breakeven'
      ? item.result
      : 'open';
    const durablePreEntryPlan = item.signalTiming === 'durable_pre_entry_plan'
      && item.planType === 'durable_conditional_pre_entry_plan'
      && dateValid(item.durablePlanCreatedAt);
    return [{
      contractVersion: TRADE_CHANNEL_CONTRACT_VERSION,
      eventKey: item.eventKey,
      kind: item.kind,
      id: item.id,
      positionId: typeof item.positionId === 'string' ? item.positionId : null,
      tradeId: typeof item.tradeId === 'string' ? item.tradeId : null,
      source: item.source,
      symbol: item.symbol.trim().toUpperCase(),
      brokerSymbol: typeof item.brokerSymbol === 'string' ? item.brokerSymbol : item.symbol,
      brokerPositionTicket: nullablePositiveInteger(item.brokerPositionTicket),
      strategy: typeof item.strategy === 'string' ? item.strategy : 'standard',
      modelVersion: typeof item.modelVersion === 'string' ? item.modelVersion : null,
      direction: item.direction,
      lot: finite(item.lot) ? Math.max(0, item.lot) : 0,
      entryPrice: item.entryPrice,
      initialStopLoss: item.initialStopLoss,
      currentStopLoss: positive(item.currentStopLoss) ? item.currentStopLoss : item.initialStopLoss,
      takeProfit: item.takeProfit,
      effectiveRiskReward: nullableFinite(item.effectiveRiskReward),
      exitPrice: nullablePositive(item.exitPrice),
      exitPriceProvenance: item.kind === 'exit'
        ? 'mt5_immutable_exit_deal_history'
        : null,
      pnl: nullableFinite(item.pnl),
      rMultiple: nullableFinite(item.rMultiple),
      maxFavorableR: nullableFinite(item.maxFavorableR),
      maxAdverseR: nullableFinite(item.maxAdverseR),
      peakToExitGivebackR: nullableFinite(item.peakToExitGivebackR),
      barsHeld: finite(item.barsHeld) ? Math.max(0, Math.trunc(item.barsHeld)) : 0,
      result,
      exitReasonCategory: item.kind === 'exit'
        && typeof item.exitReasonCategory === 'string'
        && (TRADE_CHANNEL_EXIT_REASONS as readonly string[]).includes(item.exitReasonCategory)
        ? item.exitReasonCategory as TradeChannelExitReason
        : item.kind === 'exit'
          ? 'other'
          : null,
      closedAtProvenance: item.closedAtProvenance === 'mt5_exit_deal_time_msc'
        || item.closedAtProvenance === 'mt5_exit_deal_time'
        || item.closedAtProvenance === 'api_receipt_after_verified_history_clock_missing'
        ? item.closedAtProvenance
        : null,
      signalTiming: durablePreEntryPlan
        ? 'durable_pre_entry_plan'
        : 'real_time_condition_confirmed',
      planType: durablePreEntryPlan
        ? 'durable_conditional_pre_entry_plan'
        : 'runtime_same_cycle_decision',
      durablePlanCreatedAt: durablePreEntryPlan
        ? item.durablePlanCreatedAt as string
        : null,
      openedAt: item.openedAt,
      eventAt: item.eventAt,
      entryChannelMessageId: nullablePositiveInteger(item.entryChannelMessageId),
      entryChannelId: typeof item.entryChannelId === 'string' && item.entryChannelId.trim()
        ? item.entryChannelId.trim()
        : null,
      entryChannelThreadId: nullablePositiveInteger(item.entryChannelThreadId),
      technicalAnalysis: parseTechnicalAnalysis(item.technicalAnalysis, item.openedAt),
      chart: {
        timeframe: chart.timeframe as TradeChannelEvent['chart']['timeframe'],
        dataStatus: chart.dataStatus === 'available' ? 'available' : 'insufficient_closed_candles',
        source: 'stored_closed_mt5_candles',
        windowStart: dateValid(chart.windowStart) ? chart.windowStart : item.openedAt,
        windowEnd: dateValid(chart.windowEnd) ? chart.windowEnd : item.eventAt,
        candles
      }
    }];
  });
  return {
    contractVersion: TRADE_CHANNEL_CONTRACT_VERSION,
    generatedAt: dateValid(payload.generatedAt) ? payload.generatedAt : new Date(0).toISOString(),
    sources: Array.isArray(payload.sources)
      ? payload.sources.filter((source): source is 'demo' | 'live' => source === 'demo' || source === 'live')
      : [],
    lookbackMinutes: finite(payload.lookbackMinutes) ? Math.max(0, payload.lookbackMinutes) : 0,
    events
  };
}

function priceDigits(symbol: string): number {
  if (symbol.includes('JPY')) return 3;
  if (symbol.includes('XAU')) return 2;
  if (symbol.includes('DJI') || symbol.includes('US30')) return 1;
  return 5;
}

function price(value: number | null, digits: number): string {
  return value === null || !Number.isFinite(value) ? 'N/A' : value.toFixed(digits);
}

function signed(value: number | null, digits = 2): string {
  if (value === null || !Number.isFinite(value)) return 'N/A';
  return `${value > 0 ? '+' : ''}${value.toFixed(digits)}`;
}

function signedR(value: number | null): string {
  const formatted = signed(value);
  return formatted === 'N/A' ? formatted : `${formatted}R`;
}

function inlineText(value: unknown, maximum = 96): string {
  const normalized = String(value ?? '')
    .replace(/[\r\n\t]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (normalized.length <= maximum) return normalized;
  return `${normalized.slice(0, Math.max(0, maximum - 1)).trimEnd()}…`;
}

function publicBrand(value: unknown): string {
  const normalized = inlineText(value, 32)
    .replace(/[\u0000-\u001f\u007f-\u009f\u200b-\u200f]/g, '')
    .replace(/[<>&]/g, '')
    .replace(/[\u202a-\u202e\u2066-\u2069]/g, '')
    .trim();
  return normalized || 'گزارش معاملات';
}

function boundedEnum<T extends string>(
  value: unknown,
  allowed: readonly T[],
  fallback: T
): T {
  const normalized = typeof value === 'string' ? value.trim().toLowerCase() : '';
  return allowed.includes(normalized as T) ? normalized as T : fallback;
}

/**
 * Public presentation accepts only bounded enums and a short plain-text brand;
 * arbitrary Telegram HTML/Markdown templates are intentionally unsupported.
 * Privacy is on unless it is explicitly disabled.
 */
export function parseTradeChannelPublicPresentation(
  env: Record<string, string | undefined> = process.env
): TradeChannelPublicPresentation {
  const privacy = env.TELEGRAM_TRADE_CHANNEL_PUBLIC_PRIVACY?.trim().toLowerCase() !== 'false';
  const requestedStyle = boundedEnum(
    env.TELEGRAM_TRADE_CHANNEL_PUBLIC_STYLE,
    ['discreet', 'verified'] as const,
    'discreet'
  );
  const requestedAccountVisibility = boundedEnum(
    env.TELEGRAM_TRADE_CHANNEL_PUBLIC_ACCOUNT_VISIBILITY,
    ['hidden', 'mode'] as const,
    'hidden'
  );
  const requestedIdentityVisibility = boundedEnum(
    env.TELEGRAM_TRADE_CHANNEL_PUBLIC_IDENTITY_VISIBILITY,
    ['hidden', 'ticket'] as const,
    'hidden'
  );
  return {
    privacy,
    style: privacy ? 'discreet' : requestedStyle,
    accountVisibility: privacy ? 'hidden' : requestedAccountVisibility,
    identityVisibility: privacy ? 'hidden' : requestedIdentityVisibility,
    reasonStyle: boundedEnum(
      env.TELEGRAM_TRADE_CHANNEL_PUBLIC_REASON_STYLE,
      ['concise', 'detailed'] as const,
      'concise'
    ),
    brand: publicBrand(env.TELEGRAM_TRADE_CHANNEL_PUBLIC_BRAND)
  };
}

function caption(lines: Array<string | null>): string {
  const value = lines.filter((line): line is string => Boolean(line)).join('\n');
  if (value.length <= TELEGRAM_PHOTO_CAPTION_LIMIT) return value;
  return `${value.slice(0, TELEGRAM_PHOTO_CAPTION_LIMIT - 1).trimEnd()}…`;
}

function timeLabel(value: string): string {
  const parsed = new Date(value);
  return Number.isFinite(parsed.getTime())
    ? parsed.toISOString().replace('T', ' ').slice(0, 16) + ' UTC'
    : 'N/A';
}

function resultLabel(event: TradeChannelEvent): string {
  if (event.kind === 'entry') return 'OPEN';
  if (event.result === 'win') return 'WIN';
  if (event.result === 'loss') return 'LOSS';
  return 'BREAKEVEN';
}

function directionLabel(direction: TradeChannelEvent['direction']): string {
  return direction === 'buy' ? 'BUY · خرید' : 'SELL · فروش';
}

function technicalStateLabel(
  value: TradeChannelTechnicalAnalysis['trend']
): string {
  if (value === 'aligned') return 'همسو';
  if (value === 'neutral') return 'خنثی';
  if (value === 'opposed') return 'مخالف';
  return 'N/A';
}

function volatilityLabel(value: TradeChannelTechnicalAnalysis['volatility']): string {
  if (value === 'quiet') return 'آرام';
  if (value === 'normal') return 'عادی';
  if (value === 'elevated') return 'بالا';
  return 'N/A';
}

function sessionLabel(value: TradeChannelTechnicalAnalysis['session']): string {
  const labels: Record<TradeChannelTechnicalAnalysis['session'], string> = {
    asia: 'آسیا',
    london: 'لندن',
    new_york: 'نیویورک',
    overlap: 'هم‌پوشانی لندن/نیویورک',
    off_session: 'خارج از سشن‌های اصلی',
    unavailable: 'N/A'
  };
  return labels[value];
}

function confluenceLabel(value: TradeChannelTechnicalAnalysis['confluence']): string {
  const labels: Record<TradeChannelTechnicalAnalysis['confluence'], string> = {
    strong_aligned: 'همگرایی قوی',
    aligned: 'همگرایی متوسط',
    mixed: 'شواهد ترکیبی',
    opposed: 'شواهد مخالف',
    unavailable: 'N/A'
  };
  return labels[value];
}

function technicalCaptionLines(
  event: TradeChannelEvent,
  digits: number
): [string, string | null] {
  const technical = event.technicalAnalysis;
  const title = event.kind === 'exit'
    ? 'تحلیل ثبت‌شده در لحظه ورود'
    : 'تحلیل تکنیکال لحظه ورود';
  if (technical.status === 'unavailable') return [`📐 ${title}: N/A`, null];
  return [
    `📐 ${title}: روند ${technicalStateLabel(technical.trend)} • مومنتوم ${technicalStateLabel(technical.momentum)} • نوسان ${volatilityLabel(technical.volatility)}`,
    `🧱 حمایت/مقاومت نزدیک: ${price(technical.support, digits)} / ${price(technical.resistance, digits)} • سشن ${sessionLabel(technical.session)} • ${confluenceLabel(technical.confluence)}`
  ];
}

function technicalEnglish(value: string): string {
  return value === 'strong_aligned' ? 'STRONG'
    : value === 'aligned' ? 'ALIGNED'
      : value === 'neutral' ? 'NEUTRAL'
        : value === 'opposed' ? 'OPPOSED'
          : value === 'mixed' ? 'MIXED'
            : value === 'quiet' ? 'QUIET'
              : value === 'normal' ? 'NORMAL'
                : value === 'elevated' ? 'ELEVATED'
                  : value === 'new_york' ? 'NEW YORK'
                    : value === 'off_session' ? 'OFF SESSION'
                      : value === 'overlap' ? 'LONDON/NEW YORK'
                        : value === 'asia' ? 'ASIA'
                          : value === 'london' ? 'LONDON'
                            : 'N/A';
}

export function tradeChannelExitReasonLabel(
  reason: TradeChannelExitReason | null,
  style: TradeChannelPublicPresentation['reasonStyle'] = 'concise'
): string {
  const concise: Record<TradeChannelExitReason, string> = {
    full_take_profit: 'TP کامل شد',
    initial_stop_loss: 'استاپ اولیه خورد',
    trailing_stop_loss: 'استاپ تریل فعال شد و معامله بسته شد',
    manual_exit: 'معامله به‌صورت دستی بسته شد',
    strategy_exit: 'خروج طبق پلن مدیریت معامله انجام شد',
    breakeven: 'معامله در محدودهٔ سربه‌سر بسته شد',
    other: 'معامله بسته شد'
  };
  if (style === 'concise') return concise[reason ?? 'other'];
  const detailed: Record<TradeChannelExitReason, string> = {
    full_take_profit: 'حد سود نهایی لمس شد؛ TP کامل شد',
    initial_stop_loss: 'حد ضرر اولیه فعال شد؛ استاپ اولیه خورد',
    trailing_stop_loss: 'حد ضرر جابه‌جاشده فعال شد؛ استاپ تریل معامله را بست',
    manual_exit: 'خروج دستی ثبت شد و معامله بسته شد',
    strategy_exit: 'معامله مطابق پلن مدیریت و در خروج برنامه‌ریزی‌شده بسته شد',
    breakeven: 'قیمت خروج و نتیجهٔ خالص در محدودهٔ سربه‌سر ثبت شد',
    other: 'بسته‌شدن معامله ثبت شد؛ علت دقیق‌تری با شواهد کافی در دسترس نیست'
  };
  return detailed[reason ?? 'other'];
}

function tradeIdentity(event: TradeChannelEvent): string {
  if (event.brokerPositionTicket !== null) return `تیکت #${event.brokerPositionTicket}`;
  return `شناسه ${inlineText(event.positionId ?? event.tradeId ?? event.id, 48)}`;
}

export function buildTradeChannelCaption(
  event: TradeChannelEvent,
  presentation = parseTradeChannelPublicPresentation()
): string {
  const digits = priceDigits(event.symbol);
  const account = event.source === 'demo' ? 'حساب دمو MT5' : 'حساب واقعی MT5';
  const symbol = inlineText(event.symbol, 24);
  const publicAccount = presentation.accountVisibility === 'mode' ? account : null;
  const publicIdentity = presentation.identityVisibility === 'ticket'
    && event.brokerPositionTicket !== null
    ? tradeIdentity(event)
    : null;
  if (event.kind === 'entry') {
    const riskReward = event.effectiveRiskReward === null
      ? 'ناموجود'
      : `1:${event.effectiveRiskReward.toFixed(2)}`;
    const technicalLines = technicalCaptionLines(event, digits);
    return caption([
      presentation.style === 'verified'
        ? `🚀 ${presentation.brand} | معامله جدید تأییدشدهٔ بروکر`
        : `🚀 ${presentation.brand} | معامله جدید`,
      `${event.direction === 'buy' ? '🟢' : '🔴'} ${symbol} • ${directionLabel(event.direction)} • ${event.lot} لات`,
      '━━━━━━━━━━━━━━━━━━',
      `🎯 قیمت ورود: ${price(event.entryPrice, digits)}`,
      `🛡 حد ضرر اولیه: ${price(event.initialStopLoss, digits)}`,
      `🏁 حد سود: ${price(event.takeProfit, digits)}`,
      `⚖️ نسبت ریسک به بازده: ${riskReward}`,
      ...technicalLines,
      presentation.style === 'verified'
        ? event.signalTiming === 'durable_pre_entry_plan'
          ? `🧭 زمان‌بندی: پلن ثبت‌شده پیش از تصمیم • ${timeLabel(event.durablePlanCreatedAt!)}`
          : '🧭 زمان‌بندی: ورود لحظه‌ای پس از تأیید شروط'
        : null,
      `🕒 ${timeLabel(event.openedAt)} • نمودار ${event.chart.timeframe}`,
      publicAccount || publicIdentity
        ? `💼 ${[publicAccount, publicIdentity].filter(Boolean).join(' • ')}`
        : null,
      presentation.style === 'verified'
        ? 'ℹ️ گزارش پس از تأیید اجرای سفارش در بروکر منتشر شده است.'
        : null
    ]);
  }
  const outcome = event.result === 'win'
    ? '🏆 معامله با سود بسته شد'
    : event.result === 'loss'
      ? '🛑 معامله با زیان بسته شد'
      : '⚪ معامله سربه‌سر بسته شد';
  const closeClock = event.closedAtProvenance === 'mt5_exit_deal_time_msc'
    || event.closedAtProvenance === 'mt5_exit_deal_time'
    ? 'زمان آخرین Deal بروکر'
    : 'زمان ثبت API؛ ساعت Deal در History موجود نبود';
  const technicalLines = technicalCaptionLines(event, digits);
  return caption([
    `📌 ${presentation.brand} | ${tradeChannelExitReasonLabel(event.exitReasonCategory, presentation.reasonStyle)}`,
    outcome,
    `${event.direction === 'buy' ? '🟢' : '🔴'} ${symbol} • ${directionLabel(event.direction)} • ${event.lot} لات`,
    ...technicalLines,
    '━━━━━━━━━━━━━━━━━━',
    presentation.style === 'verified'
      ? `🎯 ورود: ${price(event.entryPrice, digits)} • قیمت خروج واقعی Deal بروکر: ${price(event.exitPrice, digits)}`
      : `🎯 ورود: ${price(event.entryPrice, digits)} • خروج: ${price(event.exitPrice, digits)}`,
    presentation.style === 'verified'
      ? '🔐 منبع قیمت خروج: History تغییرناپذیر Dealهای MT5'
      : null,
    `💰 سود/زیان خالص: ${signed(event.pnl)}`,
    `📊 بازده: ${signedR(event.rMultiple)} • MFE: ${signedR(event.maxFavorableR)} • MAE: ${signedR(event.maxAdverseR)}`,
    event.peakToExitGivebackR === null
      ? null
      : `↩️ بازگشت از اوج سود: ${signedR(event.peakToExitGivebackR)}`,
    `🛡 SL اولیه: ${price(event.initialStopLoss, digits)} • SL نهایی: ${price(event.currentStopLoss, digits)} • TP: ${price(event.takeProfit, digits)}`,
    `⏱ مدت معامله: ${event.barsHeld} کندل`,
    presentation.style === 'verified'
      ? `🕒 ${timeLabel(event.eventAt)} • ${closeClock}`
      : `🕒 ${timeLabel(event.eventAt)}`,
    publicAccount || publicIdentity
      ? `💼 ${[publicAccount, publicIdentity].filter(Boolean).join(' • ')}`
      : null
  ]);
}

export function buildTradeChannelChart(
  event: TradeChannelEvent,
  presentation = parseTradeChannelPublicPresentation()
): TradeChart {
  const candles = event.chart.candles;
  const levels = [event.entryPrice, event.initialStopLoss, event.takeProfit];
  if (event.currentStopLoss > 0) levels.push(event.currentStopLoss);
  if (event.exitPrice !== null) levels.push(event.exitPrice);
  const allPrices = [
    ...candles.flatMap((candle) => [candle.high, candle.low]),
    ...levels
  ].filter((value) => Number.isFinite(value) && value > 0);
  const rawMin = Math.min(...allPrices);
  const rawMax = Math.max(...allPrices);
  const span = Math.max(rawMax - rawMin, Math.max(Math.abs(rawMax), 1) * 0.0005);
  const minimum = rawMin - span * .10;
  const maximum = rawMax + span * .10;
  const plotWidth = PLOT.right - PLOT.left;
  const plotHeight = PLOT.bottom - PLOT.top;
  const y = (value: number): number => PLOT.bottom - (value - minimum) / (maximum - minimum) * plotHeight;
  const x = (index: number): number => candles.length <= 1
    ? PLOT.left + plotWidth / 2
    : PLOT.left + index / (candles.length - 1) * plotWidth;
  const candleWidth = Math.max(2, Math.min(10, plotWidth / Math.max(20, candles.length) * .62));
  const digits = priceDigits(event.symbol);
  const statusColor = event.kind === 'entry'
    ? '#60a5fa'
    : event.result === 'win'
      ? '#34d399'
      : event.result === 'loss'
        ? '#fb7185'
        : '#fbbf24';
  const body: string[] = [];
  body.push('<?xml version="1.0" encoding="UTF-8"?>');
  body.push(`<svg xmlns="http://www.w3.org/2000/svg" width="${WIDTH}" height="${HEIGHT}" viewBox="0 0 ${WIDTH} ${HEIGHT}">`);
  body.push('<defs><linearGradient id="page" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#06101d"/><stop offset="1" stop-color="#0c1d31"/></linearGradient><linearGradient id="card" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0e1d30"/><stop offset="1" stop-color="#091522"/></linearGradient></defs>');
  body.push(`<rect width="${WIDTH}" height="${HEIGHT}" fill="url(#page)"/>`);
  body.push('<circle cx="1140" cy="90" r="190" fill="#2563eb" opacity=".07"/>');
  body.push('<rect x="42" y="34" width="1196" height="732" rx="24" fill="url(#card)" stroke="#253750" stroke-width="2"/>');
  body.push(`<rect x="42" y="34" width="8" height="732" rx="4" fill="${statusColor}" opacity=".9"/>`);
  body.push(`<text x="78" y="72" fill="#f8fafc" font-family="Arial,sans-serif" font-size="24" font-weight="700">${xml(presentation.brand)} · ${xml(event.symbol)} · ${event.direction.toUpperCase()} · ${event.chart.timeframe}</text>`);
  body.push(`<rect x="1038" y="48" width="162" height="36" rx="18" fill="${statusColor}" opacity=".14" stroke="${statusColor}"/>`);
  const accountBadge = presentation.accountVisibility === 'mode'
    ? ` · ${event.source.toUpperCase()}`
    : '';
  body.push(`<text x="1119" y="73" text-anchor="middle" fill="${statusColor}" font-family="Arial,sans-serif" font-size="18" font-weight="700">${resultLabel(event)}${accountBadge}</text>`);
  const chartSource = presentation.style === 'verified'
    ? event.chart.dataStatus === 'available'
      ? 'BROKER CONFIRMED · STORED MT5 CLOSED CANDLES'
      : 'BROKER CONFIRMED · PRICE LEVELS ONLY'
    : event.chart.dataStatus === 'available'
      ? 'CLOSED-CANDLE PRICE ACTION'
      : 'PRICE LEVELS';
  body.push(`<text x="78" y="101" fill="#94a3b8" font-family="Arial,sans-serif" font-size="14" font-weight="700">${chartSource}</text>`);
  for (let grid = 0; grid <= 5; grid += 1) {
    const gridY = PLOT.top + grid / 5 * plotHeight;
    const gridPrice = maximum - grid / 5 * (maximum - minimum);
    body.push(`<line x1="${PLOT.left}" y1="${gridY.toFixed(1)}" x2="${PLOT.right}" y2="${gridY.toFixed(1)}" stroke="#17263a" stroke-width="1"/>`);
    body.push(`<text x="${PLOT.left - 14}" y="${(gridY + 5).toFixed(1)}" text-anchor="end" fill="#74859c" font-family="Arial,sans-serif" font-size="14">${price(gridPrice, digits)}</text>`);
  }
  if (candles.length >= 2) {
    const closePath = candles.map((candle, index) => `${index === 0 ? 'M' : 'L'}${x(index).toFixed(1)},${y(candle.close).toFixed(1)}`).join(' ');
    body.push(`<path d="${closePath}" fill="none" stroke="#64748b" stroke-width="1.5" opacity=".42"/>`);
    candles.forEach((candle, index) => {
      const candleX = x(index);
      const bullish = candle.close >= candle.open;
      const color = bullish ? '#22c55e' : '#ef4444';
      const top = Math.min(y(candle.open), y(candle.close));
      const height = Math.max(2, Math.abs(y(candle.open) - y(candle.close)));
      body.push(`<line x1="${candleX.toFixed(1)}" y1="${y(candle.high).toFixed(1)}" x2="${candleX.toFixed(1)}" y2="${y(candle.low).toFixed(1)}" stroke="${color}" stroke-width="1.5"/>`);
      body.push(`<rect x="${(candleX - candleWidth / 2).toFixed(1)}" y="${top.toFixed(1)}" width="${candleWidth.toFixed(1)}" height="${height.toFixed(1)}" fill="${bullish ? '#16a34a' : '#dc2626'}" stroke="${color}"/>`);
    });
  } else {
    body.push('<text x="592" y="342" text-anchor="middle" fill="#fbbf24" font-family="Arial,sans-serif" font-size="23" font-weight="700">CLOSED-CANDLE CONTEXT UNAVAILABLE</text>');
    body.push(`<text x="592" y="376" text-anchor="middle" fill="#94a3b8" font-family="Arial,sans-serif" font-size="16">${presentation.style === 'verified' ? 'Only broker-confirmed entry, stop and target levels are displayed.' : 'Entry, stop and target price levels are displayed.'}</text>`);
  }
  const levelSpecs = [
    { label: 'ENTRY', value: event.entryPrice, color: '#60a5fa', dash: '' },
    { label: 'INITIAL SL', value: event.initialStopLoss, color: '#fb7185', dash: '10 7' },
    { label: 'TARGET', value: event.takeProfit, color: '#34d399', dash: '10 7' }
  ];
  if (Math.abs(event.currentStopLoss - event.initialStopLoss) > Math.max(1e-10, event.entryPrice * 1e-7)) {
    levelSpecs.push({ label: 'TRAIL SL', value: event.currentStopLoss, color: '#f59e0b', dash: '4 5' });
  }
  if (event.exitPrice !== null) levelSpecs.push({
    label: presentation.style === 'verified' ? 'BROKER EXIT' : 'EXIT',
    value: event.exitPrice,
    color: '#e879f9',
    dash: ''
  });
  const arranged = levelSpecs
    .map((spec) => ({ ...spec, lineY: y(spec.value), labelY: y(spec.value) }))
    .sort((left, right) => left.lineY - right.lineY);
  const minimumLabelGap = 32;
  const labelTop = PLOT.top + 14;
  const labelBottom = PLOT.bottom - 14;
  arranged.forEach((spec, index) => {
    spec.labelY = Math.max(spec.lineY, index === 0 ? labelTop : arranged[index - 1]!.labelY + minimumLabelGap);
  });
  const overflow = Math.max(0, (arranged.at(-1)?.labelY ?? labelBottom) - labelBottom);
  if (overflow > 0) arranged.forEach((spec) => { spec.labelY -= overflow; });
  for (let index = arranged.length - 2; index >= 0; index -= 1) {
    arranged[index]!.labelY = Math.min(arranged[index]!.labelY, arranged[index + 1]!.labelY - minimumLabelGap);
  }
  const underflow = Math.max(0, labelTop - (arranged[0]?.labelY ?? labelTop));
  if (underflow > 0) arranged.forEach((spec) => { spec.labelY += underflow; });
  arranged.forEach(({ label, value, color, dash, lineY, labelY }) => {
    const boxX = PLOT.right + 12;
    body.push(`<line x1="${PLOT.left}" y1="${lineY.toFixed(1)}" x2="${PLOT.right}" y2="${lineY.toFixed(1)}" stroke="${color}" stroke-width="2.4" ${dash ? `stroke-dasharray="${dash}"` : ''}/>`);
    body.push(`<line x1="${PLOT.right}" y1="${lineY.toFixed(1)}" x2="${boxX}" y2="${labelY.toFixed(1)}" stroke="${color}" stroke-width="1.4" opacity=".8"/>`);
    body.push(`<rect x="${boxX}" y="${(labelY - 14).toFixed(1)}" width="140" height="28" rx="7" fill="#07111f" stroke="${color}"/>`);
    body.push(`<text x="${boxX + 8}" y="${(labelY + 5).toFixed(1)}" fill="${color}" font-family="Arial,sans-serif" font-size="12" font-weight="700">${xml(label)}</text>`);
    body.push(`<text x="${boxX + 132}" y="${(labelY + 5).toFixed(1)}" text-anchor="end" fill="#f8fafc" font-family="Arial,sans-serif" font-size="13" font-weight="700">${price(value, digits)}</text>`);
  });
  const markerX = candles.length ? x(candles.length - 1) : PLOT.left + plotWidth / 2;
  const entryY = y(event.entryPrice);
  const arrow = event.direction === 'buy'
    ? `${markerX - 10},${entryY + 24} ${markerX + 10},${entryY + 24} ${markerX},${entryY + 7}`
    : `${markerX - 10},${entryY - 24} ${markerX + 10},${entryY - 24} ${markerX},${entryY - 7}`;
  body.push(`<polygon points="${arrow}" fill="${event.direction === 'buy' ? '#22c55e' : '#ef4444'}"/>`);
  const firstTime = candles[0]?.timestamp ?? event.openedAt;
  const lastTime = candles.at(-1)?.timestamp ?? event.eventAt;
  body.push(`<text x="${PLOT.left}" y="618" fill="#94a3b8" font-family="Arial,sans-serif" font-size="14">${xml(timeLabel(firstTime))}</text>`);
  body.push(`<text x="${PLOT.right}" y="618" text-anchor="end" fill="#94a3b8" font-family="Arial,sans-serif" font-size="14">${xml(timeLabel(lastTime))}</text>`);
  const technical = event.technicalAnalysis;
  body.push('<line x1="78" y1="636" x2="1200" y2="636" stroke="#203149"/>');
  body.push(`<text x="78" y="660" fill="#60a5fa" font-family="Arial,sans-serif" font-size="14" font-weight="700">${event.kind === 'exit' ? 'ENTRY TECHNICAL SNAPSHOT · LOCKED AT ENTRY' : 'ENTRY TECHNICAL SNAPSHOT'}</text>`);
  if (technical.status === 'unavailable') {
    body.push('<text x="78" y="692" fill="#94a3b8" font-family="Arial,sans-serif" font-size="16" font-weight="700">TREND N/A · MOMENTUM N/A · VOLATILITY N/A · SUPPORT/RESISTANCE N/A</text>');
  } else {
    body.push(`<text x="78" y="688" fill="#cbd5e1" font-family="Arial,sans-serif" font-size="15" font-weight="700">TREND ${technicalEnglish(technical.trend)} · MOMENTUM ${technicalEnglish(technical.momentum)} · VOLATILITY ${technicalEnglish(technical.volatility)}</text>`);
    body.push(`<text x="78" y="714" fill="#cbd5e1" font-family="Arial,sans-serif" font-size="15" font-weight="700">SESSION ${technicalEnglish(technical.session)} · CONFLUENCE ${technicalEnglish(technical.confluence)} · LOCAL S/R ${price(technical.support, digits)} / ${price(technical.resistance, digits)}</text>`);
  }
  const footer = event.kind === 'entry'
    ? presentation.style === 'verified'
      ? `LOT ${event.lot} · RR ${event.effectiveRiskReward?.toFixed(2) ?? 'N/A'} · ${event.signalTiming === 'durable_pre_entry_plan' ? 'DURABLE PRE-ENTRY PLAN' : 'CONDITIONS CONFIRMED'}`
      : `LOT ${event.lot} · RR ${event.effectiveRiskReward?.toFixed(2) ?? 'N/A'}`
    : presentation.style === 'verified'
      ? `BROKER EXIT ${price(event.exitPrice, digits)} · PnL ${signed(event.pnl)} · R ${signedR(event.rMultiple)} · IMMUTABLE MT5 DEAL HISTORY`
      : `EXIT ${price(event.exitPrice, digits)} · PnL ${signed(event.pnl)} · R ${signedR(event.rMultiple)}`;
  body.push('<line x1="78" y1="734" x2="1200" y2="734" stroke="#203149"/>');
  body.push(`<text x="78" y="760" fill="#cbd5e1" font-family="Arial,sans-serif" font-size="16" font-weight="700">${xml(footer)}</text>`);
  body.push('</svg>');
  const safeId = event.id.replace(/[^a-zA-Z0-9._-]+/g, '_').slice(0, 80);
  return {
    filename: `${event.kind}-${event.symbol}-${safeId}.png`,
    caption: buildTradeChannelCaption(event, presentation),
    svg: body.join('')
  };
}

export async function renderTradeChannelPng(
  event: TradeChannelEvent,
  presentation = parseTradeChannelPublicPresentation()
): Promise<{
  filename: string;
  caption: string;
  png: Buffer;
}> {
  const chart = buildTradeChannelChart(event, presentation);
  const png = await sharp(Buffer.from(chart.svg, 'utf8'), { density: 144 })
    .resize(WIDTH, HEIGHT, { fit: 'fill' })
    .png({ compressionLevel: 9, adaptiveFiltering: true })
    .toBuffer();
  return { filename: chart.filename, caption: chart.caption, png };
}

import {
  actionLabels,
  groupLabels,
  isSafeSettingKey,
  isVisibleSettingKey,
  runtimeSettingVisibleForState,
  type ControlAction,
  type RuntimeSetting,
  type RuntimeSettingGroup,
  type SettingsUiState,
  type SettingIntent
} from './settings-control';
import { summarizeOperationalPayload } from './operational-observability';

type AnyRecord = Record<string, any>;

const dash = '—';
const asRecord = (value: unknown): AnyRecord => typeof value === 'object' && value !== null ? value as AnyRecord : {};
const list = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
const num = (value: unknown, digits = 2): string => typeof value === 'number' && Number.isFinite(value) ? new Intl.NumberFormat('en-US', { maximumFractionDigits: digits }).format(value) : dash;
const pct = (value: unknown): string => typeof value === 'number' && Number.isFinite(value) ? `${(value * 100).toFixed(2)}%` : dash;
const text = (value: unknown, max = 260): string => typeof value === 'string' && value.trim() ? value.length > max ? `${value.slice(0, max - 1)}…` : value : dash;
const ltr = (value: unknown, max = 260): string => {
  const content = text(value, max);
  return content === dash ? dash : `\u2068${content}\u2069`;
};
const timestamp = (value: unknown): string => {
  if (typeof value !== 'string' && !(value instanceof Date)) return dash;
  const date = value instanceof Date ? value : new Date(value);
  if (Number.isNaN(date.getTime())) return dash;
  try {
    return new Intl.DateTimeFormat('fa-IR-u-nu-latn', {
      timeZone: process.env.TIMEZONE ?? 'Europe/Berlin',
      year: 'numeric', month: '2-digit', day: '2-digit',
      hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false
    }).format(date);
  } catch {
    return date.toISOString().replace('T', ' ').replace('.000Z', 'Z');
  }
};
const labels: Record<string, string> = {
  low: 'کم', medium: 'متوسط', high: 'زیاد',
  hawkish: 'انقباضی', dovish: 'انبساطی', bullish: 'صعودی', bearish: 'نزولی', neutral: 'خنثی', mixed: 'ترکیبی', unknown: 'نامشخص',
  no_trade: 'بدون مجوز معامله', alert_only: 'فقط هشدار', wait_for_confirmation: 'نیازمند تأیید', eligible_after_risk_check: 'پس از بررسی ریسک',
  buy: 'خرید', sell: 'فروش', wait: 'صبر', risk_on: 'ریسک‌پذیر', risk_off: 'ریسک‌گریز',
  allowed: 'مجاز', blocked: 'مسدود', win: 'برد', loss: 'باخت', breakeven: 'سر‌به‌سر',
  filled: 'انجام‌شده', rejected: 'ردشده', open: 'باز', closed: 'بسته', paper: 'کاغذی', demo: 'دمو', live: 'واقعی',
  standard: 'استاندارد', fast_scalp: 'فست‌اسکلپ', rl_demo: 'RL دمو', unified_candidate: 'کاندید یکپارچه', candidate_paper: 'پیپر کاندید', approved: 'تأییدشده', deployed: 'مستقر', evaluated: 'ارزیابی‌شده', approved_for_research: 'تحقیقاتی',
  healthy: 'سالم', running: 'در حال اجرا', waiting: 'در انتظار', stale: 'بدون heartbeat', error: 'خطا', disabled: 'غیرفعال', offline: 'آفلاین', idle: 'آماده',
  alive: 'heartbeat زنده', enabled: 'فعال در معماری', inactive: 'غیرفعال در معماری',
  superseded: 'جایگزین‌شده توسط Unified', legacy_lane_locked: 'جایگزین‌شده توسط Unified',
  disabled_by_config: 'در تنظیمات غیرفعال', waiting_for_approved_bundle: 'فعال؛ منتظر تأیید bundle مدل‌ها',
  central_bank: 'بانک مرکزی', inflation: 'تورم', labor_market: 'بازار کار', growth: 'رشد اقتصادی',
  activity: 'فعالیت اقتصادی', consumption: 'مصرف و خرده‌فروشی', trade: 'تجارت خارجی',
  housing: 'مسکن', fiscal: 'سیاست مالی', geopolitical: 'ژئوپلیتیک', commodity: 'کالا',
  corporate_market: 'شرکت‌ها و سهام', market_news: 'تحولات بازار', other: 'سایر',
  scheduled: 'زمان‌بندی‌شده', pre_release: 'پیش از انتشار', released: 'منتشرشده',
  revised: 'بازبینی‌شده', commentary: 'اظهارنظر', immediate: 'فوری', intraday: 'درون‌روز',
  multiday: 'چندروزه', structural: 'بلندمدت', actual: 'واقعی', forecast: 'پیش‌بینی',
  previous: 'قبلی', change: 'تغییر', target: 'هدف', above_forecast: 'بالاتر از پیش‌بینی',
  below_forecast: 'پایین‌تر از پیش‌بینی', in_line: 'مطابق پیش‌بینی'
};
const faLabel = (value: unknown): string => text(value) === 'candidate_demo'
  ? 'MT5 Demo direct candidate'
  : labels[text(value)] ?? text(value);
const statusIcon = (value: unknown): string => ({ healthy: '🟢', running: '🔵', waiting: '🟡', blocked: '🟠', error: '🔴', stale: '🔴', offline: '⚫', disabled: '⚪', superseded: '↪️', disabled_by_config: '⚪', filled: '✅', rejected: '❌', open: '🟢', closed: '✅' }[String(value)] ?? '•');
const agentPresentation = (agent: AnyRecord): {
  activation: 'enabled' | 'disabled_by_config' | 'superseded';
  heartbeat: 'offline' | 'alive' | 'stale';
  stateLabel: string;
  phaseLabel: string;
  heartbeatLabel: string;
  visualStatus: string;
} => {
  const activation = agent.activationState === 'superseded' || agent.phase === 'legacy_lane_locked'
    ? 'superseded'
    : agent.activationState === 'disabled_by_config' || agent.phase === 'disabled_by_config' || agent.status === 'disabled'
      ? 'disabled_by_config'
      : 'enabled';
  const heartbeat = agent.heartbeatState === 'stale' || agent.status === 'stale'
    ? 'stale'
    : agent.heartbeatState === 'alive' || (agent.status !== 'offline' && typeof agent.lastHeartbeatAt === 'string')
      ? 'alive'
      : 'offline';
  return {
    activation,
    heartbeat,
    stateLabel: activation === 'superseded'
      ? 'جایگزین‌شده توسط Unified'
      : activation === 'disabled_by_config'
        ? 'در تنظیمات غیرفعال'
        : faLabel(agent.status),
    phaseLabel: faLabel(agent.phase),
    heartbeatLabel: heartbeat === 'alive' ? 'زنده' : heartbeat === 'stale' ? 'قدیمی / stale' : 'دریافت نشده',
    visualStatus: activation === 'enabled' ? String(agent.status) : activation
  };
};
const reasonLabels: Record<string, string> = {
  MAX_DAILY_DRAWDOWN_REACHED: 'سقف افت روزانه پر شده',
  MAX_TOTAL_DRAWDOWN_REACHED: 'سقف افت کل پر شده',
  MAX_CONSECUTIVE_LOSSES_REACHED: 'سقف باخت متوالی پر شده',
  MAX_TRADES_PER_DAY_REACHED: 'سقف معامله روزانه پر شده',
  MAX_OPEN_POSITIONS_REACHED: 'حداکثر پوزیشن باز',
  MINIMUM_VOLUME_EXCEEDS_RISK_BUDGET: 'حداقل حجم از بودجه ریسک بیشتر است',
  ORDER_PLAN_INCOMPLETE: 'برنامه سفارش کامل نیست',
  NEWS_BLACKOUT_ACTIVE: 'بازه ممنوعه خبر مهم',
  SPREAD_TOO_HIGH: 'اسپرد بیش از حد مجاز',
  SIGNAL_CANDLE_STALE: 'کندل سیگنال قدیمی شده',
  MARKET_DATA_STALE: 'داده بازار قدیمی است',
  MODEL_DIRECTION_DOES_NOT_CONFIRM_SIGNAL: 'مدل جهت سیگنال را تأیید نکرد',
  AUTO_TRADE_DISABLED: 'معامله خودکار در پیکربندی خاموش است',
  DEMO_MODE_REQUIRED: 'حالت پیکربندی Demo نیست',
  LIVE_MUST_REMAIN_DISABLED: 'Live باید خاموش بماند',
  UNIFIED_CANDIDATE_ENVIRONMENT_NOT_CONFIGURED: 'مسیر Unified Demo به‌طور کامل پیکربندی نشده',
  UNIFIED_CANDIDATE_MODEL_MISSING: 'Bundle کاندید یکپارچه وجود ندارد',
  ALL_CANDIDATE_HEADS_MUST_PASS_QUALITY_GATE: 'همه Head‌های کاندید گیت کیفیت را پاس نکرده‌اند',
  UNIFIED_CANDIDATE_QUALITY_PASSED_STATUS_REQUIRED: 'وضعیت کیفیت کاندید برای اجرا قابل قبول نیست',
  UNIFIED_CANDIDATE_DEMO_DIRECT_DISABLED: 'Direct Demo برای کاندید خاموش است',
  UNIFIED_CANDIDATE_DEMO_EXECUTION_DISABLED: 'اجرای Unified Demo خاموش است',
  NO_CONFIGURED_BROKER_EXECUTION_LANE: 'هیچ مسیر اجرای Broker پیکربندی نشده'
};
const formatReason = (value: unknown): string => reasonLabels[String(value)] ?? text(value, 140);

export const trimMessage = (value: string): string => value.length > 3900 ? `${value.slice(0, 3896)}…` : value;

function formatBias(analysis: AnyRecord): string {
  const expected = asRecord(analysis.expectedBias);
  const symbols = list(analysis.affectedSymbols).map(String).filter(Boolean);
  if (!symbols.length) return dash;
  return symbols.map((symbol) => `${symbol}: ${faLabel(expected[symbol])}`).join(' | ');
}

const structuredFlagLabels: Record<string, string> = {
  RUMOR_OR_UNCONFIRMED: 'شایعه یا تأییدنشده',
  CONDITIONAL_LANGUAGE: 'عبارت شرطی',
  PRELIMINARY_OR_ESTIMATE: 'رقم مقدماتی/برآوردی',
  REVISION_LANGUAGE: 'دارای بازبینی',
  NEGATION_PRESENT: 'دارای عبارت منفی‌ساز',
  CONFLICT_LANGUAGE: 'عبارت‌های متناقض',
  CONFLICTING_STANCE_LANGUAGE: 'لحن سیاستی متناقض',
  CONFLICTING_RISK_SENTIMENT_LANGUAGE: 'فضای ریسک متناقض',
  MULTIPLE_VALUES_FOR_SAME_ROLE: 'چند عدد با نقش یکسان',
  RELEASE_WITHOUT_EXTRACTED_NUMERIC_VALUE: 'انتشار بدون عدد قابل استخراج',
  LOW_CORE_TASK_CONFIDENCE: 'اطمینان پایین در طبقه‌بندی اصلی',
  ABSTAINED_FROM_ACTIONABLE_CLASSIFICATION: 'مدل از نتیجهٔ قابل‌اقدام صرف‌نظر کرده'
};

function formatStructuredUnderstanding(value: unknown): string[] {
  const data = asRecord(value);
  if (!Object.keys(data).length) return [];
  const claims = list(data.numeric_claims).map(asRecord);
  const currencies = list(data.currencies).map(String).filter(Boolean);
  const banks = list(data.central_banks).map(String).filter(Boolean);
  const flags = [
    ...list(data.uncertainty_flags),
    ...list(data.quality_flags)
  ].map(String).filter((flag) => flag !== 'SOURCE_METADATA_EXCLUDED_FROM_MODEL_FEATURES');
  const lines = [
    `  فهم زبان: ${faLabel(data.event_family)} | مرحله: ${faLabel(data.event_phase)} | افق متن: ${faLabel(data.time_horizon)}`,
    `  موضع سیاستی: ${faLabel(data.stance)} | فضای ریسک: ${faLabel(data.risk_sentiment)} | اطمینان ساختاری: ${pct(data.structured_confidence)}`
  ];
  if (currencies.length || banks.length) {
    lines.push(`  موجودیت‌ها: ${currencies.join('، ') || dash}${banks.length ? ` | بانک‌ها: ${banks.join('، ')}` : ''}`);
  }
  if (claims.length) {
    lines.push(`  اعداد: ${claims.slice(0, 6).map((claim) => {
      const comparison = String(claim.comparison ?? 'unknown');
      return `${faLabel(claim.role)} ${ltr(claim.raw_value, 40)}${comparison !== 'unknown' && comparison !== 'not_applicable' ? ` (${faLabel(comparison)})` : ''}`;
    }).join('؛ ')}`);
  }
  if (flags.length) {
    lines.push(`  پرچم‌های احتیاط: ${[...new Set(flags)].slice(0, 5).map((flag) => structuredFlagLabels[flag] ?? flag).join('، ')}`);
  }
  return lines;
}

function formatShortSignal(value: unknown): string {
  const data = asRecord(value);
  return value ? `${text(data.symbol)} ${faLabel(data.direction)} | ${pct(data.confidence)} | ${faLabel(data.riskStatus)}` : 'ندارد';
}

function formatShortNews(value: unknown): string {
  const data = asRecord(value);
  const analysis = asRecord(data.analysis);
  return value ? text(analysis.titleFa ?? data.title, 120) : 'ندارد';
}

export function formatOverview(value: unknown): string {
  const data = asRecord(value); const safety = asRecord(data.safety); const paper = asRecord(data.paper); const metrics = asRecord(paper.metrics); const risk = asRecord(data.risk);
  return trimMessage([
    '📊 گزارش کلی سیستم',
    `زمان: ${timestamp(data.generatedAt)}`,
    `حالت حساب: ${faLabel(safety.tradingMode)} | معامله خودکار: ${safety.autoTradeEnabled === true ? 'فعال' : 'غیرفعال'} | Live: ${safety.liveTradingSupported === true ? 'پشتیبانی‌شده؛ وابسته به گیت اجرا' : 'پشتیبانی/آمادگی تأیید نشده'}`,
    `MT5 Demo Direct: ${safety.candidateDemoExecutionConfigured === true ? '🟢 پیکربندی‌شده؛ کنترل واقعی Demo قبل از هر سفارش' : '⚪ غیرفعال'}`,
    `آمادگی اجرا: ${text(safety.executionReadiness)}`,
    '', '🧾 پیپر ترید',
    `معاملهٔ بسته: ${num(metrics.closedTrades, 0)} | PnL: ${num(metrics.totalPnl)} | بازده: ${pct(metrics.netReturn)}`,
    `برد: ${pct(metrics.winRate)} | افت سرمایه: ${pct(metrics.maxDrawdown)} | Profit factor: ${num(metrics.profitFactor)}`,
    `سیگنال مسدودشدهٔ ۲۴ ساعت: ${num(risk.blockedSignalsLast24h, 0)}`,
    '', `آخرین سیگنال: ${formatShortSignal(data.latestSignal)}`,
    `آخرین خبر: ${formatShortNews(data.latestNews)}`,
    '', 'فقط تحقیق و معاملهٔ دمو/کاغذی؛ این پیام توصیهٔ مالی نیست.'
  ].join('\n'));
}

export function formatPaper(value: unknown): string {
  const data = asRecord(value); const metrics = asRecord(data.metrics); const today = asRecord(data.today); const positions = list(data.openPositions).map(asRecord); const trades = list(data.recentTrades).map(asRecord);
  const candidate = asRecord(asRecord(data.lanes).candidatePaper);
  const candidateMetrics = asRecord(candidate.metrics);
  const lines = [
    '🧾 گزارش دقیق پیپر ترید',
    `منطقهٔ زمانی: ${text(data.timezone)} | سرمایهٔ شروع: ${num(data.initialBalance)}`,
    `وضعیت داده: ${text(data.dataStatus)}`,
    '',
    '🧪 مسیر Candidate Paper',
    `وضعیت: ${candidate.enabled === true ? '🟢 فعال' : '⚪ غیرفعال'} | باز: ${num(candidate.openPositions, 0)} | بسته: ${num(candidateMetrics.closedTrades, 0)}`,
    `Equity لحظه‌ای: ${num(candidate.markToMarketEquity)} | PnL باز: ${num(candidate.unrealizedPnl)} | PnL بسته: ${num(candidateMetrics.totalPnl)}`,
    `Risk Guard: ${candidate.riskGuardAllowed === true ? 'مجاز' : 'قفل'} | سفارش MT5: ${candidate.mt5OrderAllowed === true ? 'مجاز' : 'قفل قطعی'}`,
    '', 'کل دوره',
    `معاملهٔ بسته: ${num(metrics.closedTrades, 0)} | PnL: ${num(metrics.totalPnl)} | Equity: ${num(metrics.finalEquity)}`,
    `بازده: ${pct(metrics.netReturn)} | برد: ${pct(metrics.winRate)} | Profit factor: ${num(metrics.profitFactor)}`,
    `Expectancy: ${num(metrics.expectancy)} | میانگین R: ${num(metrics.averageR)} | افت سرمایه: ${pct(metrics.maxDrawdown)} | باخت متوالی: ${num(metrics.maxConsecutiveLosses, 0)}`,
    '', `امروز (${text(today.day)})`,
    `معاملهٔ بسته: ${num(today.closedTrades, 0)} | PnL: ${num(today.totalPnl)} | برد: ${pct(today.winRate)}`,
    '', `پوزیشن باز: ${positions.length}`
  ];
  for (const position of positions.slice(0, 5)) {
    const entry = typeof position.entryPrice === 'number' ? position.entryPrice : Number.NaN;
    const stop = typeof position.stopLoss === 'number' ? position.stopLoss : Number.NaN;
    const target = typeof position.takeProfit === 'number' ? position.takeProfit : Number.NaN;
    const risk = Math.abs(stop - entry);
    const reward = Math.abs(target - entry);
    const riskReward = Number.isFinite(risk) && risk > 0 && Number.isFinite(reward) ? reward / risk : Number.NaN;
    lines.push(`• ${text(position.symbol)} ${faLabel(position.direction)} | ${faLabel(position.lane ?? position.strategy)} | lot ${num(position.lot)} | ورود ${num(position.entryPrice, 5)} | R:R ${num(riskReward)} | PnL ${num(position.pnl)} | MT5 ${position.mt5OrderAllowed === true ? 'مجاز' : 'قفل'}`);
  }
  if (trades.length) { lines.push('', 'آخرین معاملات بسته‌شده:'); for (const trade of trades.slice(0, 6)) lines.push(`• ${text(trade.symbol)} ${faLabel(trade.direction)} | ${faLabel(trade.lane ?? trade.strategy)} | ${faLabel(trade.result)} | PnL ${num(trade.pnl)} | R ${num(trade.rMultiple)} | ${timestamp(trade.closedAt)}`); }
  return trimMessage(lines.join('\n'));
}

export function formatSignals(value: unknown): string {
  const signals = list(asRecord(value).signals).map(asRecord); const lines = ['📈 آخرین سیگنال‌ها'];
  if (!signals.length) lines.push('هنوز سیگنالی ثبت نشده است.');
  for (const signal of signals) lines.push(`• ${text(signal.symbol)} ${text(signal.timeframe)} | ${faLabel(signal.direction)} | اطمینان ${pct(signal.confidence)} | امتیاز ${num(signal.finalScore)} | ریسک: ${faLabel(signal.riskStatus)}${list(signal.riskBlockReasons).length ? ` (${list(signal.riskBlockReasons).join(', ')})` : ''}`);
  return trimMessage(lines.join('\n'));
}

export function formatNews(value: unknown): string {
  const news = list(asRecord(value).news).map(asRecord); const lines = ['📰 خبرهای تازه و تحلیل بازار'];
  if (!news.length) lines.push('خبر جدیدی در دیتابیس نیست.');
  for (const item of news) {
    const analysis = asRecord(item.analysis);
    const hasAnalysis = Boolean(item.analysis);
    lines.push('', `• ${text(analysis.titleFa ?? item.title, 220)}`, `  منبع: ${text(item.source)} | انتشار: ${timestamp(item.publishedAt)}`);
    if (hasAnalysis) {
      lines.push(
        `  اهمیت: ${faLabel(analysis.impactLevel)} | لحن: ${faLabel(analysis.tone)} | اطمینان: ${pct(analysis.confidence)} | وضعیت: ${faLabel(analysis.tradePermission)}`,
        `  نمادهای درگیر: ${formatBias(analysis)}`,
        ...formatStructuredUnderstanding(analysis.structuredSignals),
        `  خلاصه: ${text(analysis.summaryFa ?? analysis.summary, 360)}`,
        `  اثر احتمالی بازار: ${text(analysis.marketImpactFa ?? analysis.reasonFa ?? analysis.reason, 520)}`,
        `  منطق: ${text(analysis.reasonFa ?? analysis.reason, 300)}`
      );
    } else {
      lines.push('  تحلیل معتبر AI هنوز آماده نیست؛ این خبر مبنای معامله نیست.');
    }
    if (typeof item.url === 'string' && item.url) lines.push(`  لینک: ${item.url}`);
  }
  return trimMessage(lines.join('\n'));
}

export function formatNewsClusters(value: unknown): string {
  const clusters = list(asRecord(value).clusters).map(asRecord); const lines = ['🧩 ترکیب خبرهای هم‌موضوع'];
  if (!clusters.length) lines.push('خوشهٔ خبریِ تحلیل‌شده‌ای وجود ندارد.');
  for (const cluster of clusters) {
    lines.push('', `• ${text(cluster.titleFa ?? cluster.title, 240)}`);
    lines.push(`  منابع: ${num(cluster.sourceCount, 0)} | اهمیت: ${faLabel(cluster.impactLevel)} | اطمینان تجمیعی: ${pct(cluster.confidence)}`);
    lines.push(`  نمادهای درگیر: ${formatBias(cluster)}`);
    lines.push(...formatStructuredUnderstanding(cluster.structuredSignals));
    lines.push(`  جمع‌بندی: ${text(cluster.summaryFa, 520)}`);
    if (cluster.conflicting === true) lines.push('  هشدار: منابع در جهت احتمالی بازار هم‌نظر نیستند؛ تأیید قیمت لازم است.');
    const sourceNames = list(cluster.sourceNames).map(String).filter(Boolean);
    if (sourceNames.length) lines.push(`  منبع‌ها: ${sourceNames.join('، ')}`);
  }
  return trimMessage(lines.join('\n'));
}

export function formatRisk(value: unknown): string {
  const data = asRecord(value); const limits = asRecord(data.limits); const candidate = asRecord(data.candidateDemoLimits); const events = list(data.recentEvents).map(asRecord);
  const lines = [
    '🛡 گزارش ریسک',
    `حالت حساب: ${faLabel(data.mode)} | معامله خودکار: ${data.autoTradeEnabled === true ? 'فعال' : 'غیرفعال'} | Live: ${data.liveTradingSupported === true ? 'پشتیبانی‌شده؛ هنوز وابسته به گیت اجرا' : 'پشتیبانی/آمادگی تأیید نشده'}`,
    `Unified Candidate Demo: ${candidate.executionConfigured === true ? '🟢 پیکربندی‌شده؛ account recheck در هر سفارش' : '⚪ غیرفعال'}`,
    `سقف Candidate: ${num(candidate.maxTradesPerDay, 0)} معامله/روز | ${num(candidate.maxOpenPositions, 0)} پوزیشن | lot حداکثر ${num(candidate.maximumOrderLot)}`,
    `ریسک Candidate: DD روزانه ${pct(candidate.maxDailyDrawdown)} | DD کل ${pct(candidate.maxTotalDrawdown)} | باخت متوالی ${num(candidate.maxConsecutiveLosses, 0)}`,
    `خروج Candidate: SL ${num(candidate.stopAtrMultiplier)} ATR | TP ${num(candidate.targetAtrMultiplier)} ATR | نگهداری حداکثر ${num(candidate.maxHoldMinutes, 0)} دقیقه`,
    `Demo Lab نامحدود: ${limits.demoUnrestrictedExecutionEnabled === true ? 'فعال؛ محدودیت‌های نرم فقط ثبت می‌شوند' : 'غیرفعال'}`,
    `ریسک عمومی هر معامله: ${pct(limits.riskPerTrade)} | DD روزانه: ${pct(limits.maxDailyDrawdown)} | DD کل: ${pct(limits.maxTotalDrawdown)}`,
    `حد عمومی معاملات/روز: ${num(limits.maxTradesPerDay, 0)} | پوزیشن باز: ${num(limits.maxOpenPositions, 0)} | باخت متوالی: ${num(limits.maxConsecutiveLosses, 0)}`,
    `حداقل اطمینان عمومی: ${pct(limits.minTradeConfidence)} | سیگنال مسدودشدهٔ ۲۴ ساعت: ${num(data.blockedSignalsLast24h, 0)}`
  ];
  if (events.length) { lines.push('', 'رویدادهای ریسک اخیر:'); for (const event of events.slice(0, 8)) lines.push(`• [${text(event.severity)}] ${text(event.type)} ${text(event.symbol)} — ${text(event.reason, 180)}`); }
  return trimMessage(lines.join('\n'));
}

export function formatPositions(value: unknown): string {
  const positions = list(asRecord(value).openPositions).map(asRecord); const lines = ['📌 پوزیشن‌های باز پیپر'];
  if (!positions.length) lines.push('پوزیشن باز پیپر وجود ندارد.');
  for (const position of positions) lines.push(`• ${text(position.symbol)} ${faLabel(position.direction)} | lot ${num(position.lot)} | ورود ${num(position.entryPrice, 5)} | SL ${num(position.stopLoss, 5)} | TP ${num(position.takeProfit, 5)} | PnL ${num(position.pnl)}`);
  return trimMessage(lines.join('\n'));
}

export function formatEconomicEvents(value: unknown): string {
  const data = asRecord(value); const events = list(data.events).map(asRecord); const lines = ['🗓 تقویم اقتصادی هفت روز آینده', `منطقهٔ زمانی گزارش: ${text(data.timezone)}`];
  if (!events.length) lines.push('رویداد آینده‌ای ثبت نشده است.');
  for (const event of events) lines.push(`• [${faLabel(event.impactLevel)}] ${text(event.currency)} — ${text(event.eventName)}\n  زمان: ${timestamp(event.scheduledAt)} | پیش‌بینی: ${text(event.forecast)} | قبلی: ${text(event.previous)} | منبع: ${text(event.source)}`);
  return trimMessage(lines.join('\n'));
}

export function formatExecution(value: unknown): string {
  const data = asRecord(value);
  const positions = list(data.openPositions).map(asRecord);
  const orders = list(data.recentOrders).map(asRecord);
  const trades = list(data.recentTrades).map(asRecord);
  const filled = orders.filter((order) => order.status === 'filled').length;
  const blocked = orders.filter((order) => order.status === 'blocked' || order.status === 'rejected').length;
  const lines = [
    '📡 مرکز معاملات MT5',
    `پوزیشن باز: ${positions.length} | سفارش موفق اخیر: ${filled} | مسدود/ردشده: ${blocked}`
  ];
  if (positions.length) {
    lines.push('', '🟢 پوزیشن‌های باز:');
    for (const position of positions.slice(0, 5)) {
      lines.push(`• ${text(position.symbol)} ${faLabel(position.direction)} | ${faLabel(position.strategy)} | lot ${num(position.lot)} | ورود ${num(position.entryPrice, 5)} | PnL ${num(position.pnl)}`);
    }
  } else lines.push('', 'پوزیشن بازی در رکورد اجرایی وجود ندارد.');
  if (trades.length) {
    lines.push('', '✅ آخرین معاملات بسته‌شده:');
    for (const trade of trades.slice(0, 6)) lines.push(`• ${text(trade.symbol)} ${faLabel(trade.direction)} | ${faLabel(trade.result)} | PnL ${num(trade.pnl)} | ${timestamp(trade.closedAt)}`);
  }
  if (orders.length) {
    lines.push('', '🧾 آخرین تلاش‌های سفارش:');
    for (const order of orders.slice(0, 8)) {
      const reasons = list(order.blockReasons).map(formatReason).filter(Boolean);
      lines.push(`${statusIcon(order.status)} ${text(order.symbol)} ${faLabel(order.direction)} | ${faLabel(order.status)} | lot ${num(order.lot)} | ${timestamp(order.createdAt)}${reasons.length ? `\n   علت: ${reasons.join('، ')}` : ''}`);
    }
  }
  return trimMessage(lines.join('\n'));
}

export function formatFastScalp(value: unknown): string {
  const data = asRecord(value);
  const candidate = asRecord(data.selectedDemoCandidate ?? data.latest);
  const validation = asRecord(candidate.validationMetrics);
  const backtest = asRecord(candidate.backtestMetrics);
  const exploration = asRecord(data.demoExploration);
  const policy = asRecord(exploration.policy);
  const lines = [
    '⚡ گزارش تخصصی Fast Scalp M1',
    `مدل: ${text(candidate.modelVersion, 90)}`,
    `وضعیت: ${statusIcon(candidate.status)} ${faLabel(candidate.status)} | الگوریتم: ${text(candidate.algorithm)} | ساخته‌شده: ${timestamp(candidate.createdAt)}`,
    `Demo exploration: ${exploration.enabled === true ? '🟢 فعال' : '⚪ غیرفعال'} | نرخ نمونه‌گیری: ${pct(exploration.rate)}`,
    '', '📐 ارزیابی خارج از نمونه',
    `Test return: ${pct(validation.test_net_return_proxy)} | Sharpe: ${num(validation.test_sharpe_proxy)} | DD: ${pct(validation.test_max_drawdown_proxy)}`,
    `Test trades: ${num(validation.test_active_trade_count, 0)} | Hit-rate جهت‌دار: ${pct(validation.test_directional_hit_rate)}`,
    `Validation return: ${pct(validation.validation_net_return_proxy)} | Stress return: ${pct(backtest.stress_test_net_return_proxy)}`,
    '', '🛡 گیت کاندید Demo',
    `حد DD: ${pct(policy.maxDrawdown)} | حداقل معامله: ${num(policy.minimumTestTrades, 0)} | حداقل Hit-rate: ${pct(policy.minimumDirectionalHitRate)}`,
    '', candidate.status === 'rejected'
      ? '🟠 rejected یعنی مدل هنوز برای Live/Production تأیید نشده؛ Worker و یادگیری متوقف نیستند.'
      : 'وضعیت مدل را همراه نتایج واقعی و گیت ریسک بررسی کن.'
  ];
  return trimMessage(lines.join('\n'));
}

const neuralArchitecture = (value: AnyRecord): string | null => {
  const rawArchitecture = value.architecture;
  const architecture = typeof rawArchitecture === 'string'
    ? rawArchitecture.trim().toLowerCase()
    : text(asRecord(rawArchitecture).id ?? asRecord(rawArchitecture).name ?? asRecord(rawArchitecture).type, 80).toLowerCase();
  const algorithm = typeof value.algorithm === 'string' ? value.algorithm.trim().toLowerCase() : '';
  if (['tabm', 'neural_tabm', 'neural_tabm_v1'].includes(algorithm)) return 'neural_tabm_v1';
  if (['temporal_cnn', 'causal_tcn', 'causal_tcn_v1'].includes(algorithm)) return 'causal_tcn_v1';
  return ['neural_tabm_v1', 'causal_tcn_v1', 'patchtst_lite_v1', 'neural_multi_architecture_shadow_v1'].includes(architecture)
    ? architecture
    : null;
};

const epochSparkline = (values: number[]): string => {
  const glyphs = '▁▂▃▄▅▆▇█';
  const selected = values.length <= 40
    ? values
    : Array.from({ length: 40 }, (_, index) => values[Math.round(index * (values.length - 1) / 39)]!);
  const minimum = Math.min(...selected);
  const maximum = Math.max(...selected);
  const range = maximum - minimum;
  return selected.map((value) => glyphs[range === 0 ? 3 : Math.min(7, Math.floor(((value - minimum) / range) * 7))]).join('');
};

const appendNeuralTelemetry = (lines: string[], value: unknown): void => {
  const model = asRecord(value);
  const architecture = neuralArchitecture(model);
  if (!architecture && model.challenger !== 'neural') return;
  const inputContract = asRecord(model.inputContract);
  const calibration = Object.entries(asRecord(model.calibrationMetrics))
    .filter((entry): entry is [string, number] => typeof entry[1] === 'number' && Number.isFinite(entry[1]))
    .slice(0, 6);
  const epochCurves = Object.entries(asRecord(model.epochCurves))
    .filter((entry): entry is [string, number[]] =>
      Array.isArray(entry[1])
      && entry[1].length > 0
      && entry[1].every((item) => typeof item === 'number' && Number.isFinite(item))
    )
    .slice(0, 4);
  lines.push('', ltr('🧪 Neural Challenger / RESEARCH SHADOW — NO EXECUTION'));
  const identity = [
    typeof model.algorithm === 'string' && model.algorithm ? ltr(`algorithm ${text(model.algorithm)}`) : null,
    architecture ? ltr(`architecture ${architecture}`) : null,
    typeof model.stage === 'string' && model.stage ? ltr(`stage ${text(model.stage)}`) : null
  ].filter(Boolean);
  if (identity.length) lines.push(identity.join(' | '));
  const sizing = [
    typeof model.sequenceLength === 'number' && Number.isFinite(model.sequenceLength) ? `sequence ${num(model.sequenceLength, 0)} bars` : null,
    typeof model.parameterCount === 'number' && Number.isFinite(model.parameterCount) ? `params ${num(model.parameterCount, 0)}` : null,
    typeof model.seed === 'number' && Number.isFinite(model.seed) ? `seed ${num(model.seed, 0)}` : null,
    typeof model.inferenceLatencyMs === 'number' && Number.isFinite(model.inferenceLatencyMs) ? `latency ${num(model.inferenceLatencyMs, 3)}ms` : null
  ].filter(Boolean);
  if (sizing.length) lines.push(sizing.join(' | '));
  const contract = Object.entries(inputContract)
    .filter(([, item]) => typeof item === 'string' || typeof item === 'boolean' || (typeof item === 'number' && Number.isFinite(item)) || (Array.isArray(item) && item.length <= 16))
    .slice(0, 8)
    .map(([key, item]) => `${key}=${Array.isArray(item) ? item.join('×') : String(item)}`);
  if (contract.length) lines.push(`Input contract: ${contract.join(' | ')}`);
  if (calibration.length) lines.push(`Calibration: ${calibration.map(([key, item]) => `${key}=${num(item, 5)}`).join(' | ')}`);
  for (const [name, values] of epochCurves) {
    lines.push(`${text(name, 50)} (${values.length} epoch): ${epochSparkline(values)} ${num(values[0], 5)} → ${num(values.at(-1), 5)}`);
  }
  lines.push(`این ${ltr('Challenger')} فقط برای مقایسهٔ خارج از نمونه و ${ltr('Shadow feedback')} است و اجازهٔ ارسال سفارش ندارد.`);
};

export function formatModels(value: unknown): string {
  const data = asRecord(value);
  const model = asRecord(data.latestModel);
  const neural = asRecord(data.latestNeuralChallenger);
  const rl = asRecord(data.latestRlPolicy);
  const metrics = asRecord(model.validationMetrics);
  const rlMetrics = asRecord(rl.evaluationMetrics);
  const lines = [
    '🧠 مرکز مدل‌ها',
    `نسخه‌ها: ${num(data.versions, 0)} | آموزش‌ها: ${num(data.trainingRuns, 0)} | Predictionها: ${num(data.predictions, 0)}`,
    `سیاست RL: ${num(data.rlPolicies, 0)} | اپیزود RL: ${num(data.rlEpisodes, 0)}`,
    '', '⚡ آخرین Entry Model',
    `${statusIcon(model.status)} ${text(model.modelVersion, 95)}`,
    `الگوریتم: ${text(model.algorithm)} | وضعیت: ${faLabel(model.status)}`,
    `Test return: ${pct(metrics.test_net_return_proxy)} | Hit-rate: ${pct(metrics.test_directional_hit_rate)} | Trades: ${num(metrics.test_active_trade_count, 0)}`,
  ];
  appendNeuralTelemetry(lines, Object.keys(neural).length ? neural : model);
  lines.push('', '🤖 آخرین سیاست RL',
    `${statusIcon(rl.status)} ${text(rl.policyVersion, 95)}`,
    `الگوریتم: ${text(rl.algorithm)} | وضعیت: ${faLabel(rl.status)}`,
    ...(rlMetrics.locked_holdout_evaluated === 1 ? [
      `Selection validation: ${pct(rlMetrics.selection_validation_total_return)} | Locked holdout: ${pct(rlMetrics.locked_holdout_total_return)} | Locked stress: ${pct(rlMetrics.locked_holdout_stress_total_return)}`
    ] : [
      `⚪ Legacy validation (بدون Locked holdout مستقل): ${pct(rlMetrics.validation_total_return ?? rlMetrics.mean_return)} | DD: ${pct(rlMetrics.validation_max_drawdown ?? rlMetrics.max_drawdown)}`
    ]),
    '', 'هیچ مدل rejected یا Neural Challenger به‌صورت خودکار مجوز Live نمی‌گیرد.');
  return trimMessage(lines.join('\n'));
}

/**
 * Operator view for the one model family that owns trading decisions.  Keep
 * research challengers and retired Fast/RL lanes out of this surface so the
 * Telegram status cannot be mistaken for an executable-model inventory.
 */
export function formatUnifiedModelStatus(value: unknown): string {
  const data = asRecord(value);
  const candidate = asRecord(data.candidateShadowBundle);
  const candidateHeads = list(candidate.heads).map(asRecord);
  const latestHeads = list(data.heads).map(asRecord).map((item) => {
    const latest = asRecord(item.latest);
    return Object.keys(latest).length ? { ...latest, horizonMinutes: item.horizonMinutes } : item;
  });
  const heads = candidateHeads.length ? candidateHeads : latestHeads;
  const decisions = list(data.recentDecisions).map(asRecord);
  const actionCounts = decisions.reduce<Record<string, number>>((counts, decision) => {
    const action = String(decision.action ?? decision.decision ?? 'no_trade');
    counts[action] = (counts[action] ?? 0) + 1;
    return counts;
  }, {});
  const blockReasons = list(data.candidateDemoBlockReasons).map(String);
  const qualityPassed = data.candidateDemoQualityQualified === true || candidate.qualityGatePassed === true;
  // The legacy runtime switch is deliberately ignored. A rejected bundle is
  // always Shadow-only, even when an older API snapshot says otherwise.
  const rejectedExploration = false;
  const executionConfigured = data.candidateDemoExecutionConfigured === true;
  const lines = [
    '🧠 مدل اصلی Unified',
    `حالت inference: ${faLabel(data.inferenceMode)} | الگوریتم: ${text(data.servingAlgorithm)} | معماری: ${text(data.architecture)}`,
    `Bundle: ${ltr(candidate.bundleId ?? data.bundleId, 95)} | Headها: ${heads.length}`,
    `اجرای MT5 Demo: ${executionConfigured ? '🟢 آمادهٔ ارزیابی سفارش' : '🟠 غیرفعال/مسدود'} | Live: خاموش`,
    `گیت کیفیت: ${qualityPassed ? '🟢 قبول' : '🟠 رد'}${rejectedExploration ? ' | exploration کنترل‌شدهٔ مدل ردشده فعال است' : ''}`
  ];
  for (const head of heads.slice(0, 3)) {
    const metrics = asRecord(head.validationMetrics);
    const horizon = Number(head.horizonMinutes ?? String(head.modelType ?? '').match(/_(\d+)m$/)?.[1]);
    lines.push(
      `• افق ${num(horizon, 0)} دقیقه | ${statusIcon(head.status)} ${faLabel(head.status)} | ${text(head.algorithm)}`,
      `  OOS return ${pct(metrics.test_net_return_proxy ?? metrics.validation_net_return_proxy)} | Hit ${pct(metrics.test_directional_hit_rate ?? metrics.validation_directional_hit_rate)} | Trades ${num(metrics.test_active_trade_count ?? metrics.validation_active_trade_count, 0)}`
    );
  }
  if (decisions.length) {
    lines.push(
      '',
      `تصمیم‌های اخیر (${decisions.length}): Buy ${num(actionCounts.buy, 0)} | Sell ${num(actionCounts.sell, 0)} | No-trade ${num((actionCounts.no_trade ?? 0) + (actionCounts.waiting ?? 0), 0)}`,
      `آخرین تصمیم: ${faLabel(decisions[0]?.action ?? decisions[0]?.decision)} | اطمینان ${pct(decisions[0]?.confidence)} | Edge ${num(decisions[0]?.edgeR, 3)}R | ${timestamp(decisions[0]?.timestamp)}`
    );
  }
  if (blockReasons.length) lines.push('', `موانع مسیر Demo: ${blockReasons.map(faLabel).join('، ')}`);
  lines.push('', 'قبول‌شدن آموزش و آماده‌بودن اجرای Demo دو وضعیت جدا هستند؛ این گزارش سود را تضمین نمی‌کند.');
  return trimMessage(lines.join('\n'));
}

type LearningGrowthMetric = {
  label: string;
  current: number | null;
  previous: number | null;
  display: (value: number | null) => string;
  change: 'relative_count' | 'percentage_point' | 'absolute';
};

const finiteGrowthValue = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

type LearningGrowthFamily = {
  key: string;
  label: string;
};

const normalizedGrowthAlgorithm = (value: unknown): string | null =>
  typeof value === 'string' && value.trim()
    ? value.trim().toLowerCase().replace(/[\s-]+/g, '_')
    : null;

const familyFromAlgorithm = (value: unknown): LearningGrowthFamily | null => {
  const algorithm = normalizedGrowthAlgorithm(value);
  if (!algorithm) return null;
  if (['lightgbm', 'lgbm', 'standard'].includes(algorithm)) {
    return { key: 'lightgbm', label: 'Standard / LightGBM' };
  }
  if (['tabm', 'neural_tabm'].includes(algorithm)) {
    return { key: 'tabm', label: 'Neural TabM' };
  }
  if (['temporal_cnn', 'tcn', 'causal_tcn', 'causal_tcn_v1'].includes(algorithm)) {
    return { key: 'temporal_cnn', label: 'TCN' };
  }
  if (algorithm === 'patchtst' || algorithm.startsWith('patchtst_')) {
    return { key: 'patchtst', label: 'PatchTST' };
  }
  return { key: `algorithm:${algorithm}`, label: text(value, 60) };
};

const learningGrowthFamily = (point: AnyRecord): LearningGrowthFamily | null => {
  const explicit = familyFromAlgorithm(point.algorithm);
  if (explicit) return explicit;

  const bundleId = typeof point.bundleId === 'string' ? point.bundleId.trim().toLowerCase() : '';
  if (/^unified-neural-tabm(?:-|$)/.test(bundleId)) {
    return { key: 'tabm', label: 'Neural TabM' };
  }
  if (/^unified-tcn(?:-|$)/.test(bundleId)) {
    return { key: 'temporal_cnn', label: 'TCN' };
  }
  if (/^unified-patchtst(?:-|$)/.test(bundleId)) {
    return { key: 'patchtst', label: 'PatchTST' };
  }
  if (/^unified-\d{14,}(?:-|$)/.test(bundleId)) {
    return { key: 'lightgbm', label: 'Standard / LightGBM' };
  }
  return null;
};

const signedGrowthNumber = (value: number, digits: number): string => {
  const rounded = Number(value.toFixed(digits));
  return `${rounded > 0 ? '+' : ''}${rounded.toFixed(digits)}`;
};

const growthChangeText = (metric: LearningGrowthMetric): string => {
  if (metric.current === null || metric.previous === null) {
    return 'قابل محاسبه نیست (داده ناقص)';
  }
  const delta = metric.current - metric.previous;
  if (metric.change === 'relative_count') {
    if (metric.previous === 0) return 'قابل محاسبه نیست (خط مبنای شمارنده صفر است)';
    return `نسبی ${signedGrowthNumber((delta / Math.abs(metric.previous)) * 100, 2)}%`;
  }
  if (metric.change === 'percentage_point') {
    const pointDelta = delta * 100;
    const pointDigits = pointDelta !== 0 && Math.abs(pointDelta) < 0.01 ? 4 : 2;
    return `${signedGrowthNumber(pointDelta, pointDigits)} واحد درصد (Δ ${signedGrowthNumber(delta, 6)})`;
  }
  return `Δ ${signedGrowthNumber(delta, 3)}`;
};

const growthStatus = (value: unknown): string =>
  value === 'trained'
    ? 'آموزش‌دیده'
    : value === 'rejected'
      ? 'ردشده در گیت کیفیت'
      : value === 'partial'
        ? 'ناقص'
        : text(value);

/**
 * Format the real change between the two newest complete unified cycles.
 * Values are deliberately read only from /models/unified-market/progress;
 * when a baseline is zero or absent we show that it is not computable rather
 * than inventing a percentage.
 */
export function formatLearningGrowth(value: unknown): string {
  const data = asRecord(value);
  const points = list(data.points)
    .map(asRecord)
    .filter((point) => point.complete === true)
    .sort((left, right) => {
      const leftTime = Date.parse(String(left.finishedAt ?? left.startedAt ?? ''));
      const rightTime = Date.parse(String(right.finishedAt ?? right.startedAt ?? ''));
      return leftTime - rightTime;
    });
  const latest = points.at(-1);
  const latestFamily = latest ? learningGrowthFamily(latest) : null;
  const previous = latest && latestFamily
    ? points
      .slice(0, -1)
      .reverse()
      .find((point) => learningGrowthFamily(point)?.key === latestFamily.key)
    : undefined;
  const lines = [
    '📈 تغییر واقعی چرخه‌های هم‌خانواده مدل',
    `منبع: /models/unified-market/progress | زمان گزارش: ${timestamp(data.generatedAt)}`,
    ''
  ];
  if (!latest) {
    lines.push('هنوز هیچ چرخهٔ کامل آموزش در API ثبت نشده است؛ درصد ساختگی نمایش داده نمی‌شود.');
    return trimMessage(lines.join('\n'));
  }

  const latestRun = asRecord(latest.thisRun);
  const latestEvidence = asRecord(latest.evidence);
  const marketWindowText = latestEvidence.marketWindowAdvanced === true
    ? 'جلو رفته'
    : latestEvidence.marketWindowAdvanced === false
      ? 'جلو نرفته'
      : 'قابل‌مقایسه نیست';
  const newDatasetVersions = finiteGrowthValue(latestRun.newDatasetVersions);
  lines.push(
    `چرخهٔ جدید: ${text(latest.bundleId, 70)} | وضعیت: ${growthStatus(latest.status)} | پایان: ${timestamp(latest.finishedAt)}`,
    `خانوادهٔ قابل‌مقایسه: ${latestFamily?.label ?? 'نامشخص'}`,
    `چرخهٔ مبنا: ${previous ? `${text(previous.bundleId, 70)} | ${growthStatus(previous.status)} | ${timestamp(previous.finishedAt)}` : 'وجود ندارد'}`,
    `تازگی داده طبق lineage API: پنجرهٔ بازار ${marketWindowText} | dataset-version تازهٔ این اجرا: ${num(newDatasetVersions, 0)}`
  );
  if (!previous) {
    lines.push(
      '',
      latestFamily
        ? 'چرخهٔ کامل قبلی از همین خانواده در دادهٔ برگشتی API وجود ندارد؛ چرخه‌های الگوریتم‌های دیگر عمداً مبنا نشده‌اند و درصد یا دلتا ساخته نمی‌شود.'
        : 'خانوادهٔ الگوریتم این چرخه از algorithm یا الگوی شناسهٔ bundle قابل تشخیص نیست؛ برای جلوگیری از مقایسهٔ ناهمگون درصد یا دلتا ساخته نمی‌شود.'
    );
    return trimMessage(lines.join('\n'));
  }

  const previousRun = asRecord(previous.thisRun);
  const latestQuality = asRecord(latest.quality);
  const previousQuality = asRecord(previous.quality);
  const latestShadow = asRecord(latest.prequentialShadow);
  const previousShadow = asRecord(previous.prequentialShadow);
  const metrics: LearningGrowthMetric[] = [
    {
      label: 'ارزیابی‌های Walk-forward',
      current: finiteGrowthValue(latestRun.walkForwardEvaluations),
      previous: finiteGrowthValue(previousRun.walkForwardEvaluations),
      display: (item) => num(item, 0),
      change: 'relative_count'
    },
    {
      label: 'نمونه‌های Validation',
      current: finiteGrowthValue(latestRun.validationHeadSamples),
      previous: finiteGrowthValue(previousRun.validationHeadSamples),
      display: (item) => num(item, 0),
      change: 'relative_count'
    },
    {
      label: 'نمونه‌های Holdout',
      current: finiteGrowthValue(latestRun.holdoutHeadSamples),
      previous: finiteGrowthValue(previousRun.holdoutHeadSamples),
      display: (item) => num(item, 0),
      change: 'relative_count'
    },
    {
      label: 'بدترین Test return',
      current: finiteGrowthValue(latestQuality.worstTestNetReturn),
      previous: finiteGrowthValue(previousQuality.worstTestNetReturn),
      display: (item) => pct(item),
      change: 'percentage_point'
    },
    {
      label: 'بدترین Test Sharpe',
      current: finiteGrowthValue(latestQuality.worstTestSharpe),
      previous: finiteGrowthValue(previousQuality.worstTestSharpe),
      display: (item) => num(item, 3),
      change: 'absolute'
    },
    {
      label: 'بدترین Test hit-rate',
      current: finiteGrowthValue(latestQuality.worstTestHitRate),
      previous: finiteGrowthValue(previousQuality.worstTestHitRate),
      display: (item) => pct(item),
      change: 'percentage_point'
    },
    {
      label: 'بدترین Test max drawdown',
      current: finiteGrowthValue(latestQuality.worstTestMaxDrawdown),
      previous: finiteGrowthValue(previousQuality.worstTestMaxDrawdown),
      display: (item) => pct(item),
      change: 'percentage_point'
    },
    {
      label: 'پیش‌بینی‌های Shadow بالغ‌شده',
      current: finiteGrowthValue(latestShadow.maturedPredictions),
      previous: finiteGrowthValue(previousShadow.maturedPredictions),
      display: (item) => num(item, 0),
      change: 'relative_count'
    },
    {
      label: 'Shadow active hit-rate',
      current: finiteGrowthValue(latestShadow.activeHitRate),
      previous: finiteGrowthValue(previousShadow.activeHitRate),
      display: (item) => pct(item),
      change: 'percentage_point'
    }
  ];
  lines.push('', 'تغییر چرخهٔ جدید نسبت به چرخهٔ مبنا:');
  let available = 0;
  for (const metric of metrics) {
    if (metric.current === null || metric.previous === null) continue;
    available += 1;
    lines.push(
      `• ${metric.label}: ${metric.display(metric.previous)} → ${metric.display(metric.current)} | تغییر ${growthChangeText(metric)}`
    );
  }
  if (available === 0) {
    lines.push('هیچ شاخص مشترک عددی بین دو چرخه وجود ندارد؛ درصد ساختگی نمایش داده نمی‌شود.');
  }

  const previousHeads = list(previous.heads).map(asRecord);
  const comparableHeads = list(latest.heads)
    .map(asRecord)
    .map((head) => {
      const horizon = finiteGrowthValue(head.horizonMinutes);
      const baseline = horizon === null
        ? undefined
        : previousHeads.find((candidate) => finiteGrowthValue(candidate.horizonMinutes) === horizon);
      return { head, horizon, baseline };
    })
    .filter((item) => item.horizon !== null && item.baseline)
    .sort((left, right) => Number(left.horizon) - Number(right.horizon));
  if (comparableHeads.length) {
    lines.push('', 'تغییر هر Head هم‌افق:');
    for (const { head, horizon, baseline } of comparableHeads) {
      const currentQuality = asRecord(head.quality);
      const previousQualityForHead = asRecord(baseline?.quality);
      const returnMetric: LearningGrowthMetric = {
        label: 'Test return',
        current: finiteGrowthValue(currentQuality.testNetReturn),
        previous: finiteGrowthValue(previousQualityForHead.testNetReturn),
        display: (item) => pct(item),
        change: 'percentage_point'
      };
      const sharpeMetric: LearningGrowthMetric = {
        label: 'Test Sharpe',
        current: finiteGrowthValue(currentQuality.testSharpe),
        previous: finiteGrowthValue(previousQualityForHead.testSharpe),
        display: (item) => num(item, 3),
        change: 'absolute'
      };
      const hitRateMetric: LearningGrowthMetric = {
        label: 'Test hit-rate',
        current: finiteGrowthValue(currentQuality.testHitRate),
        previous: finiteGrowthValue(previousQualityForHead.testHitRate),
        display: (item) => pct(item),
        change: 'percentage_point'
      };
      const headMetrics = [returnMetric, sharpeMetric, hitRateMetric]
        .filter((metric) => metric.current !== null && metric.previous !== null)
        .map((metric) => `${metric.label}: ${metric.display(metric.previous)} → ${metric.display(metric.current)} (${growthChangeText(metric)})`);
      if (headMetrics.length) {
        lines.push(`• Head ${num(horizon, 0)}m | ${headMetrics.join(' | ')}`);
      }
    }
  }

  lines.push(
    '',
    'نکته: شمارنده‌های Validation/Holdout از نوع head-sample هستند و پنجره‌ها ممکن است هم‌پوشان باشند؛ افزایششان لزوماً شواهد مستقل تازه نیست.',
    `گیت کیفیت چرخهٔ جدید: ${latestQuality.gatePassed === true ? 'قبول' : latestQuality.gatePassed === false ? 'رد' : 'نامشخص'} | فقط گزارش پژوهشی/Shadow؛ این تغییرها مجوز معامله نیستند.`
  );
  return trimMessage(lines.join('\n'));
}

export function formatRlPolicy(value: unknown): string {
  const data = asRecord(value);
  const policy = asRecord(data.latestRlPolicy);
  const config = asRecord(policy.trainingConfig);
  const metrics = asRecord(policy.evaluationMetrics);
  const locked = metrics.locked_holdout_evaluated === 1
    && typeof metrics.locked_holdout_total_return === 'number';
  return trimMessage([
    '🤖 گزارش سیاست Reinforcement Learning',
    `نسخه: ${text(policy.policyVersion, 100)}`,
    `وضعیت: ${statusIcon(policy.status)} ${faLabel(policy.status)} | الگوریتم: ${text(policy.algorithm)}`,
    `نماد: ${text(config.symbol)} | تایم‌فریم: ${text(config.timeframe)} | نمونه: ${num(config.samples, 0)}`,
    ...(locked ? [
      `Selection validation: بازده ${pct(metrics.selection_validation_total_return)} | Sharpe ${num(metrics.selection_validation_mean_sharpe)} | DD ${pct(metrics.selection_validation_max_drawdown)} | معامله ${num(metrics.selection_validation_number_of_trades, 0)}`,
      `Locked holdout: بازده ${pct(metrics.locked_holdout_total_return)} | Sharpe ${num(metrics.locked_holdout_mean_sharpe)} | DD ${pct(metrics.locked_holdout_max_drawdown)} | معامله ${num(metrics.locked_holdout_number_of_trades, 0)}`,
      `Locked stress: بازده ${pct(metrics.locked_holdout_stress_total_return)} | Sharpe ${num(metrics.locked_holdout_stress_mean_sharpe)} | DD ${pct(metrics.locked_holdout_stress_max_drawdown)}`
    ] : [
      'Locked holdout مستقل: N/A',
      `⚪ Legacy فقط برای تاریخ قدیمی: Validation ${pct(metrics.validation_total_return ?? metrics.mean_return)} | Stress ${pct(metrics.stress_cost_total_return)} | DD ${pct(metrics.validation_max_drawdown ?? metrics.max_drawdown)}`
    ]),
    '', policy.status === 'rejected' ? '🟠 سیاست از گیت کیفیت رد شده ولی آموزش زمان‌بندی‌شده ادامه دارد.' : 'سیاست فقط از مسیر Demo و Risk Engine اجازه اقدام می‌گیرد.'
  ].join('\n'));
}

const expertReasonFa = (value: unknown): string => ({
  DEMO_MATURE_PREDICTIONS_BELOW_COLD_START_MINIMUM: 'نمونهٔ بالغ Demo کمتر از حد شروع است',
  DEMO_ACTIVE_PREDICTIONS_BELOW_COLD_START_MINIMUM: 'پیش‌بینی فعال Demo کافی نیست',
  DEMO_INDEPENDENT_DAYS_BELOW_COLD_START_MINIMUM: 'روز مستقل کافی نیست',
  DEMO_PREQUENTIAL_EVIDENCE_STALE: 'شاهد پیش‌نگر قدیمی است',
  DEMO_NET_DIRECTIONAL_RETURN_NOT_POSITIVE: 'بازده خالص جهت‌دار مثبت نیست',
  DEMO_AVERAGE_DIRECTIONAL_RETURN_NOT_POSITIVE: 'میانگین بازده جهت‌دار مثبت نیست',
  DEMO_ACTIVE_HIT_RATE_NOT_ABOVE_HALF: 'Hit فعال از شانس بهتر نیست',
  AT_LEAST_TWO_COMPATIBLE_EXPERTS_REQUIRED: 'برای وزن Shadow کامل دو متخصص هم‌قرارداد لازم است',
  EXPERT_BLEND_DISABLED: 'ترکیب متخصص‌ها در تنظیمات خاموش است',
  EXPERT_ROUTER_SCOPE_NOT_FOUND: 'Scope دقیق و هم‌زمان Router پیدا نشد',
  EXPERT_OPINION_CONTRACT_MISMATCH: 'نظر متخصص با قرارداد تصمیم یکسان نیست',
  EXPERT_OPINION_TIMESTAMP_MISMATCH: 'نظر متخصص هم‌زمان با کندل تصمیم نیست',
  NO_ELIGIBLE_EXPERT_OPINIONS: 'نظر متخصص واجد شرایط موجود نیست'
}[String(value)] ?? `کد ثبت‌شده: ${text(value, 90)}`);

const validExpertBlend = (value: unknown): AnyRecord | null => {
  const blend = asRecord(value);
  if (
    blend.contractVersion !== 'bounded-demo-expert-blend-v1'
    || blend.demoOnly !== true
    || blend.singleCoordinator !== true
    || blend.executionAuthority !== false
  ) return null;
  return blend;
};

export function formatExpertWeights(value: unknown): string {
  const data = asRecord(value);
  const portfolio = asRecord(data.expertPortfolio);
  const routing = asRecord(portfolio.routing);
  const scopes = list(routing.scopes).map(asRecord);
  const capabilities = new Map(list(portfolio.capabilities).map((item) => {
    const capability = asRecord(item);
    return [String(capability.id ?? ''), text(capability.displayName, 42)] as const;
  }));
  const rows = scopes.flatMap((scope) => list(scope.weights).map((item) => ({
    scope,
    weight: asRecord(item)
  }))).sort((left, right) => {
    const leftWeight = typeof left.weight.demoAdvisoryWeight === 'number' ? left.weight.demoAdvisoryWeight : -1;
    const rightWeight = typeof right.weight.demoAdvisoryWeight === 'number' ? right.weight.demoAdvisoryWeight : -1;
    return rightWeight - leftWeight;
  });
  const nonZero = rows.filter((item) => typeof item.weight.demoAdvisoryWeight === 'number' && item.weight.demoAdvisoryWeight > 0);
  const visible = (nonZero.length ? nonZero : rows).slice(0, 10);
  const lines = [
    '⚖️ وزن مدل‌های متخصص',
    `قرارداد Portfolio: ${ltr(portfolio.contractVersion)} | Router: ${ltr(routing.contractVersion)}`,
    `Scope واقعی: ${num(scopes.length, 0)} | وزن Demo غیرصفر: ${num(nonZero.length, 0)}`,
    'مرجع سفارش فقط Coordinator واحد Unified است؛ این وزن‌ها اختیار مستقل معامله نیستند.'
  ];
  if (!visible.length) lines.push('', 'N/A؛ هنوز Scope هم‌قرارداد با شاهد بالغ ثبت نشده است.');
  for (const { scope, weight } of visible) {
    const evidence = asRecord(weight.evidence);
    const windows = asRecord(evidence.windows);
    const day = asRecord(windows.day);
    const week = asRecord(windows.week);
    const month = asRecord(windows.month);
    const reasons = list(weight.demoColdStartReasons ?? weight.reasons).map(expertReasonFa).slice(0, 2);
    lines.push(
      '',
      `• ${capabilities.get(String(weight.expertId ?? '')) ?? text(weight.expertId, 38)}`,
      `  ${text(scope.symbol, 16)} ${text(scope.horizon, 8)} · ${text(scope.regime, 28)}`,
      `  Demo ${pct(weight.demoAdvisoryWeight)} | Shadow ${pct(weight.weight)} | امتیاز ${num(weight.demoColdStartScore ?? weight.score, 4)}`,
      `  شاهد بالغ: روز ${num(day.maturePredictions, 0)} | هفته ${num(week.maturePredictions, 0)} | ماه ${num(month.maturePredictions, 0)}`,
      `  Hit ${pct(evidence.activeHitRate)} | بازده خالص ${pct(evidence.netDirectionalReturn)} | آخرین شاهد ${timestamp(evidence.lastEvidenceAt)}`,
      ...(typeof weight.demoAdvisoryWeight === 'number' && weight.demoAdvisoryWeight === 0 && reasons.length
        ? [`  علت وزن صفر: ${reasons.join('؛ ')}`]
        : [])
    );
  }
  lines.push('', 'وزن صفر یعنی مدل حذف نشده؛ یعنی در همین Scope، زمان و قرارداد هنوز شاهد کافی/مثبت/تازه ندارد.');
  return trimMessage(lines.join('\n'));
}

export function formatExpertImpact(value: unknown): string {
  const data = asRecord(value);
  const decisions = list(data.decisions).map(asRecord).flatMap((decision) => {
    const blend = validExpertBlend(decision.expertBlend);
    return blend ? [{ decision, blend }] : [];
  });
  const latest = decisions.at(-1);
  const association = asRecord(data.expertPnlAssociation);
  const pnlExperts = list(association.experts).map(asRecord);
  const lines = [
    '🎯 اثر متخصص‌ها در معاملات',
    `Audit معتبر: ${num(decisions.length, 0)} | اعمال‌شده: ${num(decisions.filter((item) => item.blend.applied === true).length, 0)} | تغییر Action: ${num(decisions.filter((item) => item.blend.changedAction === true).length, 0)} | Abstain: ${num(decisions.filter((item) => item.blend.abstain === true).length, 0)}`
  ];
  if (!latest) {
    lines.push('', 'N/A؛ در پنجرهٔ تصمیم فعلی expertBlend معتبر و هم‌زمان ثبت نشده است.');
  } else {
    const baseline = asRecord(latest.blend.baseline);
    const final = asRecord(latest.blend.final);
    const before = asRecord(baseline.probabilities);
    const after = asRecord(final.probabilities);
    lines.push(
      '',
      `آخرین: ${text(latest.decision.symbol, 16)} · ${timestamp(latest.decision.timestamp)}`,
      `وزن خارجی ${pct(latest.blend.effectiveExternalWeight)} | اختلاف‌نظر ${pct(latest.blend.disagreement)}`,
      `Buy: ${pct(before.buy)} → ${pct(after.buy)} | No-trade: ${pct(before.flat)} → ${pct(after.flat)} | Sell: ${pct(before.sell)} → ${pct(after.sell)}`,
      `Action: ${faLabel(baseline.action)} → ${faLabel(final.action)} | Edge: ${num(baseline.edgeR, 3)}R → ${num(final.edgeR, 3)}R`
    );
    for (const horizon of list(latest.blend.perHorizon).map(asRecord)) {
      const experts = list(horizon.experts).map(asRecord).filter((expert) => typeof expert.effectiveWeight === 'number' && expert.effectiveWeight > 0);
      if (experts.length) lines.push(`• ${text(horizon.horizon, 8)}: ${experts.map((expert) => `${text(expert.expertId, 28)} ${pct(expert.effectiveWeight)}`).join(' | ')}`);
    }
    if (latest.blend.effectiveExternalWeight === 0) {
      const reasons = list(latest.blend.reasons).map(expertReasonFa).slice(0, 4);
      lines.push(`علت وزن صفر: ${reasons.length ? reasons.join('؛ ') : 'علت جزئی در Audit ثبت نشده است'}`);
    }
  }
  lines.push('', '📌 ارتباط با نتیجهٔ بسته‌شده Demo');
  if (association.contractVersion !== 'demo-expert-blend-pnl-association-v1' || association.availability !== 'available' || !pnlExperts.length) {
    lines.push(`N/A؛ ${expertReasonFa(association.statusReason ?? 'NO_CLOSED_DEMO_EXPERIENCE_WITH_APPLIED_EXPERT_BLEND')}`);
  } else {
    for (const expert of pnlExperts.slice(0, 6)) lines.push(
      `• ${text(expert.expertId, 30)} | معامله ${num(expert.influencedTrades, 0)} | برد/باخت ${num(expert.wins, 0)}/${num(expert.losses, 0)} | وزن میانگین ${pct(expert.averageEffectiveWeight)} | PnL×وزن ${num(expert.weightedRealizedPnl, 4)}`
    );
  }
  lines.push('این گزارش همبستگی وزنی است، نه اثبات سود علّی یا تضمین عملکرد آینده.');
  return trimMessage(lines.join('\n'));
}

export function formatRlQuality(value: unknown): string {
  const data = asRecord(value);
  const policies = list(data.rlPolicies).map(asRecord).filter((policy) => {
    const config = asRecord(policy.trainingConfig);
    return String(config.timeframe ?? '').toUpperCase() === 'M1' || /-M1-/i.test(String(policy.policyVersion ?? ''));
  });
  const current = policies.find((policy) => {
    const metrics = asRecord(policy.evaluationMetrics);
    return metrics.locked_holdout_evaluated === 1 && typeof metrics.locked_holdout_total_return === 'number';
  });
  const legacy = policies.find((policy) => {
    const metrics = asRecord(policy.evaluationMetrics);
    return typeof metrics.validation_total_return === 'number' && metrics.locked_holdout_evaluated !== 1;
  });
  const lines = ['🧪 کیفیت RL — انتخاب و آزمون مستقل'];
  if (!current) {
    lines.push('Locked holdout مستقل: N/A؛ هنوز policy جدید با قرارداد آزمون قفل‌شده در پنجرهٔ اخیر ثبت نشده است.');
  } else {
    const metrics = asRecord(current.evaluationMetrics);
    lines.push(
      `نسخه: ${ltr(current.policyVersion, 100)} | ${faLabel(current.status)}`,
      `Selection validation: بازده ${pct(metrics.selection_validation_total_return)} | Sharpe ${num(metrics.selection_validation_mean_sharpe)} | DD ${pct(metrics.selection_validation_max_drawdown)} | معامله ${num(metrics.selection_validation_number_of_trades, 0)}`,
      `Locked holdout: بازده ${pct(metrics.locked_holdout_total_return)} | Sharpe ${num(metrics.locked_holdout_mean_sharpe)} | DD ${pct(metrics.locked_holdout_max_drawdown)} | معامله ${num(metrics.locked_holdout_number_of_trades, 0)}`,
      `Locked stress: بازده ${pct(metrics.locked_holdout_stress_total_return)} | Sharpe ${num(metrics.locked_holdout_stress_mean_sharpe)} | DD ${pct(metrics.locked_holdout_stress_max_drawdown)} | معامله ${num(metrics.locked_holdout_stress_number_of_trades, 0)}`
    );
  }
  if (legacy) {
    const metrics = asRecord(legacy.evaluationMetrics);
    lines.push(
      '',
      '⚪ رکورد Legacy (فقط برای تاریخ؛ با Locked holdout جدید قابل‌قیاس نیست)',
      `${ltr(legacy.policyVersion, 90)} | Validation ${pct(metrics.validation_total_return)} | Stress ${pct(metrics.stress_cost_total_return)}`
    );
  }
  lines.push('', 'Policy با Train + Selection validation انتخاب می‌شود؛ Locked holdout و Stress آن نباید در انتخاب یا تنظیم policy مصرف شوند.');
  return trimMessage(lines.join('\n'));
}

export function formatModelFeedback(value: unknown): string {
  const data = asRecord(value);
  const overall = asRecord(data.overall);
  const models = list(data.models).map(asRecord);
  const lines = [
    '🎯 بازخورد واقعی مدل‌ها',
    `Prediction برچسب‌خورده: ${num(overall.labeledPredictions, 0)} | فعال: ${num(overall.activePredictions, 0)} | پوشش: ${pct(overall.coverage)}`,
    `Hit-rate کل: ${pct(overall.hitRate)} | Hit-rate فعال: ${pct(overall.activeHitRate)}`,
    `بازده جهت‌دار خالص: ${pct(overall.netDirectionalReturn)} | میانگین: ${pct(overall.averageDirectionalReturn)}`
  ];
  if (models.length) {
    lines.push('', 'مدل‌های دارای بازخورد:');
    for (const model of models.slice(0, 7)) lines.push(`• ${text(model.modelType, 28)} | ${text(model.modelVersion, 45)}\n  labels ${num(model.labeledPredictions, 0)} | active ${num(model.activePredictions, 0)} | active hit ${pct(model.activeHitRate)} | net ${pct(model.netDirectionalReturn)}`);
  }
  lines.push('', `نوع استفاده: ${text(data.use)} | ارتقای خودکار: ${data.autoApprovalAllowed === true ? 'فعال' : 'غیرفعال'}`);
  return trimMessage(lines.join('\n'));
}

export function formatDecisionJournal(value: unknown): string {
  const data = asRecord(value);
  const summary = asRecord(data.summary);
  const decisions = list(data.decisions).map(asRecord);
  const factorLabels: Record<string, string> = {
    trendSupport: 'روند',
    momentumSupport: 'مومنتوم',
    momentumAccelerationSupport: 'شتاب مومنتوم',
    volumeConfirmation: 'تأیید حجم',
    volumeDivergenceRisk: 'ریسک واگرایی حجم',
    rangeImpulseSupport: 'حرکت ضربه‌ای',
    crossMarketConfirmation: 'تأیید بین‌بازاری',
    newsSupport: 'خبر',
    numericEventSupport: 'عدد اقتصادی',
    horizonAgreement: 'توافق افق‌ها',
    volatilityLevel: 'نوسان',
    liquidityCostR: 'هزینه/اسپرد',
    calendarRisk: 'ریسک تقویم',
    confidence: 'اطمینان',
    edgeR: 'لبه موردانتظار',
    directionalMass: 'جرم جهت‌دار',
    conditionalConfidence: 'اطمینان شرطی',
    regimeTransitionRisk: 'ریسک تغییر رژیم',
    liquiditySweepSupport: 'Sweep هم‌جهت',
    liquiditySweepRisk: 'ریسک Sweep خلاف‌جهت',
    liquidityPoolSupport: 'خوشه نقدینگی',
    displacementSupport: 'جابجایی سریع',
    imbalanceSupport: 'عدم‌تعادل سه‌کندلی',
    fastMovePrecursorSupport: 'پیش‌نشانگر حرکت سریع',
    entryTimingQuality: 'کیفیت زمان ورود',
    marketStructureQuality: 'کیفیت ساختار بازار'
  };
  const actionLabel = (action: unknown): string => ({
    buy: '🟢 خرید',
    sell: '🔴 فروش',
    no_trade: '⚪ بدون معامله',
    waiting: '🟡 در انتظار'
  }[String(action)] ?? text(action));
  const lines = [
    '🧭 دفتر تصمیم‌های مدل',
    `بازهٔ نمایش: ${num(summary.total, 0)} تصمیم | خرید ${num(summary.buy, 0)} | فروش ${num(summary.sell, 0)} | بدون معامله ${num(summary.noTrade, 0)}`,
    `اجراشده ${num(summary.executed, 0)} | بسته ${num(summary.closed, 0)} | بلوک ${num(summary.blocked, 0)} | بازخورد بالغ ${num(summary.feedbackMatured, 0)}`,
    'هر پرونده ورودی‌های همان لحظه را نگه می‌دارد؛ نتیجهٔ بعدی جدا ثبت می‌شود تا نشت آینده وارد دلیل تصمیم نشود.'
  ];
  if (!decisions.length) {
    lines.push('', 'هنوز پروندهٔ تصمیمی ثبت نشده است.');
    return trimMessage(lines.join('\n'));
  }
  for (const decision of decisions.slice(0, 5)) {
    const factors = asRecord(asRecord(decision.factorSnapshot).factors);
    const market = asRecord(decision.marketSnapshot);
    const execution = asRecord(decision.execution);
    const order = asRecord(execution.order);
    const trade = asRecord(execution.trade);
    const feedback = asRecord(decision.feedback);
    const noTradeFeedback = asRecord(feedback.noTrade);
    const directionalFeedback = asRecord(feedback.directional);
    const heads = list(decision.heads).map(asRecord);
    const failedGates = list(decision.gateChecks)
      .map(asRecord)
      .filter((gate) => gate.passed !== true);
    const blockers = list(decision.blockingReasons).map(formatReason);
    const featureSnapshot = asRecord(decision.featureSnapshot);
    const factorText = Object.entries(factors)
      .filter(([, item]) => typeof item === 'number' && Number.isFinite(item))
      .sort((left, right) => Math.abs(Number(right[1])) - Math.abs(Number(left[1])))
      .slice(0, 7)
      .map(([name, item]) => `${factorLabels[name] ?? name} ${Number(item) >= 0 ? '+' : ''}${num(item, 3)}`)
      .join(' | ');
    const headText = heads.map((head) =>
      `${num(head.horizonMinutes, 0)}m: B ${pct(head.pUp)} / N ${pct(head.pFlat)} / S ${pct(head.pDown)}`
    ).join('\n  ');
    const feedbackText = decision.action === 'no_trade' && typeof noTradeFeedback.protectedFromNoise === 'boolean'
      ? noTradeFeedback.protectedFromNoise
        ? 'بازخورد ۵m: عدم معامله درست بود؛ حرکت خالص معناداری ایجاد نشد.'
        : `بازخورد ۵m: فرصت جهت‌دار از دست رفت | جهت واقعی ${num(noTradeFeedback.actualDirection, 0)} | حرکت ${pct(noTradeFeedback.rawReturn)}`
      : typeof directionalFeedback.correct === 'boolean'
        ? `بازخورد ۵m: ${directionalFeedback.correct ? 'جهت درست' : 'جهت نادرست'} | حرکت ${pct(directionalFeedback.rawReturn)}`
        : 'بازخورد: هنوز افق تصمیم بالغ نشده است.';
    const executionText = trade.tradeId
      ? `نتیجه: ${faLabel(trade.result)} | PnL ${num(trade.pnl)} | ${num(trade.rMultiple)}R | خروج: ${text(trade.exitReason, 80)}`
      : order.orderId
        ? `سفارش: ${faLabel(execution.status)} | RR مؤثر ${num(order.effectiveRiskReward)} | Entry ${num(order.entryPrice, 5)} | SL ${num(order.stopLoss, 5)} | TP ${num(order.takeProfit, 5)}`
        : `اجرا: ${faLabel(execution.status)}`;
    lines.push(
      '',
      `${actionLabel(decision.action)} | ${ltr(decision.symbol, 20)} | ${timestamp(decision.timestamp)}`,
      `طرف ترجیحی: ${faLabel(decision.dominantDirection)} | اطمینان ${pct(decision.confidence)} | Edge ${num(decision.edgeR, 3)}R | مسیر ${text(decision.lane, 32)}`,
      `احتمال‌ها:\n  ${headText || 'Head ثبت نشده'}`,
      `عوامل: ${factorText || 'snapshot عوامل در نسخه قدیمی موجود نیست'}`,
      failedGates.length
        ? `گیت‌های ردشده: ${failedGates.slice(0, 4).map((gate) => `${text(gate.code, 55)} (${num(gate.actual, 3)} < ${num(gate.threshold, 3)})`).join(' | ')}`
        : `گیت تصمیم: ${decision.gatePassed === true ? '✅ عبور' : blockers.length ? `⛔ ${blockers.slice(0, 4).join(' | ')}` : 'ثبت قدیمی/نامشخص'}`,
      `بازار: Spread ${num(market.spreadPoints, 2)}pt | Cost ${num(market.costR, 3)}R | هدف ${num(market.grossTargetR, 2)}R`,
      executionText,
      feedbackText,
      `Featureها: ${num(featureSnapshot.count, 0)} | hash ${ltr(String(featureSnapshot.hash ?? '').slice(0, 12), 16)}`
    );
  }
  lines.push(
    '',
    `کیفیت تصمیم جهت‌دار: ${pct(summary.directionalHitRate)} از ${num(summary.directionalFeedbackSamples, 0)} نمونه | جهت ترجیحی No-trade درست: ${pct(summary.noTradePreferredSideHitRate)} | نرخ فرصت ازدست‌رفته: ${pct(summary.noTradeMissedMoveRate)}`,
    'امتیاز عوامل مستقیماً مدل فعال را دستکاری نمی‌کند؛ ابتدا وارد Challenger، تست زمانی و Holdout می‌شود.'
  );
  return trimMessage(lines.join('\n'));
}

export function formatTradeLearning(value: unknown): string {
  const data = asRecord(value);
  const scorecards = asRecord(data.learningScorecards);
  const windows = asRecord(scorecards.windows);
  const outcomeAttribution = asRecord(scorecards.outcomeAttribution);
  const recentTradeReviews = list(scorecards.recentTradeReviews).map(asRecord);
  const rawFeatureLearning = asRecord(data.rawFeatureLearning);
  const exit = asRecord(data.exitLearning);
  const tradeCounts = asRecord(data.tradeCounts);
  const decisionFeedback = asRecord(data.decisionFeedback);
  const replayEvidence = asRecord(data.replayEvidence);
  const profitProtection = asRecord(data.profitProtection);
  const metric = (item: unknown, digits = 2, suffix = ''): string =>
    typeof item === 'number' && Number.isFinite(item)
      ? `${num(item, digits)}${suffix}`
      : 'N/A';
  const metricPercent = (item: unknown): string =>
    typeof item === 'number' && Number.isFinite(item) ? pct(item) : 'N/A';
  const metricDuration = (item: unknown): string => formatDuration(item) ?? 'N/A';
  const metricTimestamp = (item: unknown): string => {
    const formatted = timestamp(item);
    return formatted === dash ? 'N/A' : formatted;
  };
  const factorLabels: Record<string, string> = {
    trendSupport: 'هم‌جهتی روند',
    momentumSupport: 'هم‌جهتی مومنتوم',
    momentumAccelerationSupport: 'شتاب مومنتوم',
    volumeConfirmation: 'تأیید حجم',
    volumeDivergenceRisk: 'ریسک واگرایی حجم',
    m1VolumeIntensity: 'شدت حجم M1',
    m5VolumeIntensity: 'شدت حجم M5',
    m15VolumeIntensity: 'شدت حجم M15',
    h1VolumeIntensity: 'شدت حجم H1',
    h4VolumeIntensity: 'شدت حجم H4',
    d1VolumeIntensity: 'شدت حجم D1',
    rangeImpulseSupport: 'تأیید حرکت ضربه‌ای',
    crossMarketConfirmation: 'تأیید بین‌بازاری',
    crossMarketCoverage: 'پوشش بین‌بازاری',
    crossMarketDispersion: 'پراکندگی بین‌بازاری',
    spreadStress: 'فشار اسپرد',
    newsSupport: 'هم‌جهتی خبر',
    numericEventSupport: 'هم‌جهتی عدد رویداد',
    horizonAgreement: 'توافق تایم‌فریم‌ها',
    volatilityLevel: 'سطح نوسان',
    liquidityCostR: 'هزینه اسپرد/نقدشوندگی',
    calendarRisk: 'ریسک تقویم',
    confidence: 'اطمینان مدل',
    edgeR: 'لبه موردانتظار',
    directionalMass: 'جرم احتمال جهت‌دار',
    conditionalConfidence: 'اطمینان شرطی',
    triggerWeight: 'وزن Trigger پنج‌دقیقه',
    setupWeight: 'وزن Setup پانزده‌دقیقه',
    regimeWeight: 'وزن Regime سی‌دقیقه',
    regimeTransitionRisk: 'ریسک تغییر رژیم',
    regimeDirectionalShift: 'تغییر جهت رژیم',
    regimeVolatilityShift: 'تغییر نوسان رژیم',
    regimeLiquidityShift: 'تغییر نقدشوندگی رژیم',
    liquiditySweepSupport: 'Sweep هم‌جهت ورود',
    liquiditySweepRisk: 'ریسک Sweep خلاف ورود',
    liquidityPoolSupport: 'حمایت استخر نقدینگی',
    displacementSupport: 'تأیید Displacement',
    imbalanceSupport: 'تأیید Imbalance',
    fastMovePrecursorSupport: 'پیش‌نشانگر حرکت سریع',
    entryTimingQuality: 'کیفیت زمان ورود',
    marketStructureQuality: 'کیفیت داده ساختار بازار',
    evidenceReliability: 'قابلیت اعتماد شواهد',
    evidenceConflictRisk: 'تعارض شواهد',
    marketTrapRiskProxy: 'پراکسی ریسک تله بازار'
  };
  const directionOutcomeLabels: Record<string, string> = {
    direction_opportunity_confirmed: 'جهت ورود فرصت سود ساخت',
    direction_failed: 'جهت ورود ناموفق بود',
    direction_inconclusive: 'نتیجه جهت نامشخص است'
  };
  const timingOutcomeLabels: Record<string, string> = {
    entry_timing_efficient: 'زمان ورود مناسب بود',
    entry_timing_adverse: 'زمان ورود نامناسب بود',
    entry_timing_mixed: 'زمان‌بندی نتیجه قطعی ندارد',
    entry_timing_unavailable: 'دادهٔ مسیر برای سنجش زمان ورود موجود نیست'
  };
  const exitOutcomeLabels: Record<string, string> = {
    exit_giveback_failure: 'خروج ضعیف؛ سود پس داده شد',
    profit_capture_effective: 'حفظ سود مؤثر بود',
    no_conclusive_exit_label: 'نتیجه خروج هنوز قطعی نیست'
  };
  const speedLabels: Record<string, string> = {
    fast: 'سریع',
    normal: 'عادی',
    slow: 'فرسایشی',
    target_not_reached: 'به 0.5R نرسید',
    unavailable: 'N/A'
  };
  const localizedOutcome = (
    item: unknown,
    dictionary: Record<string, string>
  ): string => dictionary[String(item)]
    ?? (typeof item === 'string' && item.trim() ? text(item) : 'N/A');
  const windowLabels: Array<[string, string]> = [
    ['daily', '۲۴ ساعت'],
    ['weekly', '۷ روز'],
    ['monthly', '۳۰ روز']
  ];
  const lines = [
    '🧠 یادگیری از معاملات و مدیریت خروج',
    `منبع نتیجه: Demo ${metric(tradeCounts.demo, 0)} | Paper ${metric(tradeCounts.paper, 0)} | کل ${metric(tradeCounts.total, 0)}`,
    `بازخورد همه تصمیم‌ها: ${metric(decisionFeedback.feedbackMatured, 0)} بالغ | Hit جهت‌دار ${metricPercent(decisionFeedback.directionalHitRate)} | خطای فرصت No-trade ${metricPercent(decisionFeedback.noTradeMissedMoveRate)}`,
    `تجربه Demo آمادهٔ پژوهش Challenger: ${metric(replayEvidence.unifiedCandidateDemoExperiencesReady, 0)} | تغییر مستقیم مدل فعال: ${replayEvidence.directlyChangesCurrentModel === true ? 'بله' : replayEvidence.directlyChangesCurrentModel === false ? 'خیر' : 'N/A'}`,
    `معامله واجد snapshot: ${metric(scorecards.eligibleTrades, 0)} | قدیمی/بدون snapshot: ${metric(scorecards.excludedWithoutSnapshot, 0)}`,
    'روش: ارزیابی ترتیبی خارج‌از‌نمونه؛ امتیازها رابطه آماری‌اند، نه اثبات علت.'
  ];
  for (const [key, label] of windowLabels) {
    const window = asRecord(windows[key]);
    const factors = list(window.factors).map(asRecord);
    lines.push(
      '',
      `📅 ${label} | نمونه ${metric(window.eligibleTrades, 0)} | وضعیت ${typeof window.status === 'string' ? text(window.status) : 'N/A'} | میانگین ${metric(window.meanR, 2, 'R')} | برد ${metricPercent(window.winRate)}`
    );
    if (!factors.length || Number(window.eligibleTrades ?? 0) === 0) {
      lines.push('• هنوز معامله جدیدِ دارای snapshot برای این بازه نداریم.');
      continue;
    }
    for (const factor of factors.slice(0, 4)) {
      lines.push(
        `• ${factorLabels[String(factor.factor)] ?? text(factor.factor)}: امتیاز ${metric(factor.score, 4)} | اطمینان داده ${metricPercent(factor.reliability)} | n=${metric(factor.samples, 0)}`
      );
    }
  }
  const rawCoverage = asRecord(rawFeatureLearning.coverage);
  const rawSplit = asRecord(rawFeatureLearning.timeSplit);
  const rawIndividual = asRecord(rawFeatureLearning.individualFeatures);
  const rawInteractions = asRecord(rawFeatureLearning.pairInteractions);
  const rawBasket = asRecord(rawFeatureLearning.prequentialFeatureBasket);
  const rawCalibration = asRecord(rawFeatureLearning.priorCalibrationEvaluation);
  const rawTopFeatures = list(rawIndividual.topFeatures).map(asRecord).slice(0, 2);
  const rawTopPairs = list(rawInteractions.topInteractions).map(asRecord).slice(0, 2);
  const hasRawExclusionBreakdown = rawCoverage.excludedRecords !== null
    && typeof rawCoverage.excludedRecords === 'object'
    && !Array.isArray(rawCoverage.excludedRecords);
  const rawExcludedValues = Object.values(asRecord(rawCoverage.excludedRecords))
    .filter((item): item is number => typeof item === 'number' && Number.isFinite(item));
  const rawExcluded = hasRawExclusionBreakdown
    ? rawExcludedValues.reduce((sum, item) => sum + item, 0)
    : null;
  const rawName = (item: unknown, maximum = 44): string =>
    typeof item === 'string' && item.trim() ? ltr(item, maximum) : 'N/A';
  const rawFeatureText = rawTopFeatures.length
    ? rawTopFeatures.map((feature) =>
      `${rawName(feature.feature)}: قبل ${metric(feature.discoveryAssociation, 3)} → بعد ${metric(feature.laterAssociation, 3)} | پایایی ${metricPercent(feature.reliability)}`
    ).join(' ؛ ')
    : 'N/A';
  const rawPairText = rawTopPairs.length
    ? rawTopPairs.map((pair) =>
      `${rawName(pair.featureA, 28)} × ${rawName(pair.featureB, 28)}: بعد ${metric(pair.laterResidualAssociation, 3)} | بهبود MSE ${metricPercent(pair.laterRelativeMseImprovement)}`
    ).join(' ؛ ')
    : 'N/A';
  lines.push(
    '',
    '🧬 شواهد خام ۲۴۲ ویژگی (Research)',
    Object.keys(rawFeatureLearning).length
      ? `وضعیت ${typeof rawFeatureLearning.status === 'string' ? text(rawFeatureLearning.status, 45) : 'N/A'} | پوشش معتبر ${metric(rawCoverage.validExpectedContractRecords, 0)}/${metric(rawCoverage.inputRecords, 0)} | حذف ${metric(rawExcluded, 0)}`
      : 'وضعیت N/A؛ rawFeatureLearning واقعی هنوز از API دریافت نشده است.',
    `تقسیم زمانی: کشف قبلی ${metric(rawSplit.discoverySamples, 0)} | حائل ${metric(rawSplit.embargoedOverlappingTrades, 0)} | ارزیابی واقعاً بعدی ${metric(rawSplit.laterEvaluationSamples, 0)} | روز مستقل بعدی ${metric(rawSplit.laterIndependentDays, 0)}`,
    `ویژگی‌های بالاتر: ${rawFeatureText}`,
    `تعامل جفت‌ها: ${rawPairText}`,
    `سبد روی معاملات بعدی: اثر ${metric(rawBasket.scoreOutcomeAssociation, 3)} | اختلاف سبد بالا/پایین ${metric(rawBasket.highMinusLowMeanRobustR, 3, 'R')} | n=${metric(rawBasket.laterSamples, 0)}`,
    `کالیبراسیون ثبت‌شده روی بخش بعدی: بهبود Brier ${metric(rawCalibration.brierImprovement, 4)} | بهبود Log-loss ${metric(rawCalibration.logLossImprovement, 4)} | n=${metric(rawCalibration.laterAppliedSamples, 0)}`,
    'این بخش فقط association روی دادهٔ قبل/بعد است؛ علت، SHAP، تغییر خودکار وزن یا مجوز اجرا نیست. مقدار ناموجود N/A می‌ماند.'
  );
  const directionOutcomes = asRecord(outcomeAttribution.directionOutcomes);
  const timingOutcomes = asRecord(outcomeAttribution.timingOutcomes);
  const exitOutcomes = asRecord(outcomeAttribution.exitOutcomes);
  const speedClasses = asRecord(outcomeAttribution.speedClasses);
  lines.push(
    '',
    '🎯 تفکیک نتیجه ورود، زمان‌بندی و خروج',
    `منبع: ${typeof outcomeAttribution.source === 'string' ? ltr(outcomeAttribution.source, 90) : 'N/A'} | نمونه ${metric(outcomeAttribution.samples, 0)}`,
    `زمان: میانه مدت ${metricDuration(outcomeAttribution.medianDurationSeconds)} | میانه رسیدن به 0.5R ${metricDuration(outcomeAttribution.medianTimeTo05RSeconds)} | سرعت سود ${metric(outcomeAttribution.meanProfitVelocityRPerMinute, 3, 'R/min')}`,
    `جهت: فرصت تأیید ${metric(directionOutcomes.direction_opportunity_confirmed, 0)} | شکست ${metric(directionOutcomes.direction_failed, 0)} | نامشخص ${metric(directionOutcomes.direction_inconclusive, 0)}`,
    `زمان ورود: مناسب ${metric(timingOutcomes.entry_timing_efficient, 0)} | نامناسب ${metric(timingOutcomes.entry_timing_adverse, 0)} | ترکیبی ${metric(timingOutcomes.entry_timing_mixed, 0)}`,
    `خروج: حفظ مؤثر ${metric(exitOutcomes.profit_capture_effective, 0)} | پس‌دادن سود ${metric(exitOutcomes.exit_giveback_failure, 0)} | نامشخص ${metric(exitOutcomes.no_conclusive_exit_label, 0)}`,
    `سرعت معامله: سریع ${metric(speedClasses.fast, 0)} | عادی ${metric(speedClasses.normal, 0)} | فرسایشی ${metric(speedClasses.slow, 0)} | نرسیده به 0.5R ${metric(speedClasses.target_not_reached, 0)}`
  );
  if (recentTradeReviews.length === 0) {
    lines.push('', '🔎 مرور معاملات اخیر: N/A؛ هنوز outcome ثبت‌شده‌ای برای تحلیل نداریم.');
  } else {
    lines.push('', '🔎 مرور معاملات اخیر (ورود و خروج جداگانه)');
    for (const review of recentTradeReviews.slice(0, 2)) {
      const liquidity = asRecord(review.liquidityContext);
      const untrusted = asRecord(review.untrustedEvidence);
      const evidence = asRecord(review.evidence);
      const missingEvidenceInputs = Array.isArray(untrusted.missingInputs)
        ? untrusted.missingInputs
          .filter((item): item is string => typeof item === 'string' && item.trim().length > 0)
          .slice(0, 8)
          .join(' | ')
        : '';
      const topFactors = list(review.topEntryFactors)
        .map(asRecord)
        .filter((factor) => typeof factor.value === 'number' && Number.isFinite(factor.value))
        .slice(0, 3)
        .map((factor) => `${factorLabels[String(factor.factor)] ?? text(factor.factor)} ${Number(factor.value) >= 0 ? '+' : ''}${metric(factor.value, 3)}`)
        .join(' | ');
      const factorEvidence = evidence.factorSnapshot === 'recorded'
        ? 'snapshot ثبت‌شده'
        : 'N/A';
      const pathEvidence = evidence.path === 'derived_from_persisted_observations'
        ? `مسیر استخراج‌شده از ${metric(evidence.pathObservations, 0)} مشاهده ثبت‌شده`
        : 'مسیر N/A';
      lines.push(
        '',
        `• ${ltr(review.symbol, 20)} | ${faLabel(review.direction)} | ${faLabel(review.source)} | بسته‌شدن ${metricTimestamp(review.closedAt)}`,
        `  نتیجه: ${metric(review.realizedR, 3, 'R')} | MFE ${metric(review.maxFavorableR, 3, 'R')} | MAE ${metric(review.maxAdverseR, 3, 'R')} | Giveback ${metric(review.givebackR, 3, 'R')}`,
        `  زمان: مدت ${metricDuration(review.durationSeconds)} | تا 0.5R ${metricDuration(review.timeTo05RSeconds)} | زیر آب ${metricDuration(review.timeUnderWaterSeconds)} | سرعت ${speedLabels[String(review.speedClass)] ?? 'N/A'}`,
        `  تشخیص: ${localizedOutcome(review.directionOutcome, directionOutcomeLabels)} | ${localizedOutcome(review.timingOutcome, timingOutcomeLabels)} | ${localizedOutcome(review.exitOutcome, exitOutcomeLabels)}`,
        `  امتیاز تفکیکی: جهت ${metric(review.directionOpportunityScore, 3)} | زمان ورود ${metric(review.entryTimingScore, 3)} | سرعت سود ${metric(review.profitVelocityRPerMinute, 3, 'R/min')}`,
        `  نقدینگی مشاهده‌پذیر: Sweep موافق ${metric(liquidity.sweepSupport, 3)} | Sweep مخالف ${metric(liquidity.sweepRisk, 3)} | Pool ${metric(liquidity.poolSupport, 3)} | Displacement ${metric(liquidity.displacementSupport, 3)} | Imbalance ${metric(liquidity.imbalanceSupport, 3)} | پیش‌نشانگر سریع ${metric(liquidity.fastMovePrecursorSupport, 3)} | کیفیت ${metric(liquidity.quality, 3)}`,
        `  اعتماد شواهد: قابلیت اعتماد ${metric(untrusted.reliability, 3)} | تعارض ${metric(untrusted.conflictRisk, 3)} | پراکسی ریسک تله ${metric(untrusted.marketTrapRiskProxy, 3)} | وضعیت ${typeof untrusted.status === 'string' ? text(untrusted.status, 30) : 'N/A'}`,
        `  ورودی شواهد ناموجود: ${missingEvidenceInputs || 'هیچ‌کدام/ثبت نشده'}`,
        `  عوامل قوی: ${topFactors || 'N/A'}`,
        `  منشأ داده: ${factorEvidence} | ${pathEvidence} | اینها پروکسی رفتار قیمت/حجم‌اند، نه اثبات نیت بانک.`
      );
    }
  }
  lines.push(
    '',
    '🛡 یادگیری خروج و حفظ سود (Shadow)',
    `مشاهده بالغ: ${metric(exit.maturedObservations, 0)} | در انتظار نتیجه: ${metric(exit.pendingObservations, 0)} | پوزیشن مستقل: ${metric(exit.distinctMaturedPositions, 0)}`,
    `پیشنهاد خروج: ${metric(exit.shadowRecommendations, 0)} | دقت «خروج بهتر بود»: ${metricPercent(exit.recommendationPrecision)} | میانگین مزیت: ${metric(exit.meanExitAdvantageR, 2, 'R')}`,
    `آماده آموزش: ${exit.trainingReady === true ? 'بله؛ فقط برای walk-forward' : exit.trainingReady === false ? 'خیر؛ هنوز نمونه/تنوع کافی نیست' : 'N/A'}`,
    `محافظ قطعی Demo: ${profitProtection.enabled === true ? 'فعال' : profitProtection.enabled === false ? 'خاموش' : 'N/A'} | شروع ${metric(profitProtection.activationR, 2, 'R')} | تریل کامل ${metric(profitProtection.fullActivationR, 2, 'R')} | نسخه ${typeof profitProtection.policyVersion === 'string' ? text(profitProtection.policyVersion, 60) : 'N/A'}`,
    '',
    'توصیه ML خروج فعلاً Shadow است؛ اما محافظ قطعی مستقل، بعد از عبور سود از آستانه، SL بروکر را فقط به سمت سود حرکت می‌دهد و در صورت giveback تأییدشده و هزینهٔ کامل، خروج سود را اجرا می‌کند.'
  );
  return trimMessage(lines.join('\n'));
}

export function formatAgents(value: unknown): string {
  const data = asRecord(value);
  const summary = asRecord(data.summary);
  const agents = list(data.agents).map(asRecord);
  const presentations = agents.map(agentPresentation);
  const heartbeatAlive = typeof summary.heartbeatAlive === 'number'
    ? summary.heartbeatAlive
    : typeof summary.online === 'number'
      ? summary.online
      : presentations.filter((item) => item.heartbeat === 'alive').length;
  const enabled = typeof summary.enabled === 'number'
    ? summary.enabled
    : presentations.filter((item) => item.activation === 'enabled').length;
  const running = typeof summary.running === 'number'
    ? summary.running
    : agents.filter((agent, index) => presentations[index]?.activation === 'enabled' && agent.status === 'running').length;
  const waiting = typeof summary.waiting === 'number'
    ? summary.waiting
    : agents.filter((agent, index) => presentations[index]?.activation === 'enabled' && agent.status === 'waiting').length;
  const superseded = typeof summary.superseded === 'number'
    ? summary.superseded
    : presentations.filter((item) => item.activation === 'superseded').length;
  const disabledByConfig = typeof summary.disabledByConfig === 'number'
    ? summary.disabledByConfig
    : presentations.filter((item) => item.activation === 'disabled_by_config').length;
  const lines = [
    '👥 اتاق کنترل ایجنت‌ها',
    `کل: ${num(summary.total, 0)} | heartbeat زنده: ${num(heartbeatAlive, 0)} | فعال در معماری: ${num(enabled, 0)}`,
    `همین لحظه مشغول: ${num(running, 0)} | منتظر: ${num(waiting, 0)} | جایگزین‌شده: ${num(superseded, 0)} | خاموش در تنظیمات: ${num(disabledByConfig, 0)} | خطا/Stale: ${num(summary.errors, 0)}`
  ];
  for (const agent of agents) {
    const presentation = agentPresentation(agent);
    const agentMetrics = asRecord(agent.metrics);
    const completedHeads = typeof agentMetrics.completedHeads === 'number' && Number.isInteger(agentMetrics.completedHeads) && agentMetrics.completedHeads >= 0
      ? agentMetrics.completedHeads
      : null;
    const totalHeads = typeof agentMetrics.totalHeads === 'number' && Number.isInteger(agentMetrics.totalHeads) && agentMetrics.totalHeads > 0
      ? agentMetrics.totalHeads
      : null;
    const headLevelProgress = completedHeads !== null && totalHeads !== null && completedHeads <= totalHeads
      ? `\nپیشرفت سطح Head: ${num(completedHeads, 0)}/${num(totalHeads, 0)} Head کامل‌شده | پیشرفت epoch داخل Head فعلی: N/A`
      : '';
    const metrics = Object.entries(asRecord(agent.metrics)).slice(0, 5).map(([key, value]) => `${key}=${typeof value === 'number' ? num(value) : text(value, 30)}`);
    lines.push(
      '',
      `${statusIcon(presentation.visualStatus)} ${text(agent.label, 70)}`,
      `وضعیت: ${presentation.stateLabel} | فعالیت: ${faLabel(agent.activityState ?? agent.status)}`,
      `Heartbeat: ${presentation.heartbeatLabel} · ${timestamp(agent.lastHeartbeatAt)} | فاز: ${text(presentation.phaseLabel, 70)}`,
      `شرح: ${text(agent.detail, 190)}${headLevelProgress}${agent.error ? `\nخطا: ${text(agent.error, 180)}` : ''}${metrics.length ? `\nMetrics: ${metrics.join(' | ')}` : ''}`
    );
  }
  return trimMessage(lines.join('\n'));
}

export function formatHealth(value: unknown): string {
  const data = asRecord(value);
  const services = list(data.pythonServices).map(asRecord);
  const lines = [
    '🖥 سلامت سرویس‌های سیستم',
    `API: ${statusIcon(data.api === 'ok' ? 'healthy' : 'error')} ${text(data.api)} | MongoDB: ${statusIcon(data.mongodb === 'ok' ? 'healthy' : 'error')} ${text(data.mongodb)}`,
    `Redis: ${text(data.redis)} | زمان بررسی: ${timestamp(data.timestamp)}`
  ];
  for (const service of services) lines.push(`${service.status === 'ok' ? '🟢' : '🔴'} ${text(service.name)} — ${text(service.status)}${service.httpStatus ? ` (${num(service.httpStatus, 0)})` : ''}`);
  return trimMessage(lines.join('\n'));
}

export function formatResearch(value: unknown): string {
  const data = asRecord(value);
  return trimMessage([
    '🧪 وضعیت دیتاست و پژوهش',
    `کندل‌ها: ${num(data.candles, 0)} | تیک‌ها: ${num(data.ticks, 0)} | ویژگی‌های تکنیکال: ${num(data.technicalFeatures, 0)}`,
    `خوشه خبری: ${num(data.newsClusters, 0)} | واکنش خبری: ${num(data.newsReactions, 0)}`,
    `Manifest دیتاست: ${num(data.datasetManifests, 0)} | نسخه متادیتای بروکر: ${num(data.brokerMetadataVersions, 0)}`,
    `آخرین کندل: ${timestamp(data.latestCandleAt)} | آخرین تیک: ${timestamp(data.latestTickAt)} | آخرین واکنش: ${timestamp(data.latestReactionAt)}`,
    `قرارداد داده: ${text(data.marketObservationSchemaVersion)} | state: ${text(data.unifiedStateVersion)}`,
    `دیتاست بازار برای آموزش: ${data.unifiedTrainingDataReady === true || (data.unifiedTrainingDataReady === undefined && data.datasetReady === true) ? '🟢 آماده' : '🟡 هنوز کامل نیست یا وضعیت گزارش نشده'}`,
    `زمینه خبری ساختاریافته: ${data.newsContextReady === true ? '🟢 آماده' : '🟡 هنوز کامل نیست یا وضعیت گزارش نشده'}`,
    `دیتاست واکنش تاریخی خبر: ${data.newsReactionDatasetReady === true ? '🟢 آماده' : '🟡 در حال تکمیل'}`
  ].join('\n'));
}

export function formatOperationalReadiness(value: unknown): string {
  const summary = summarizeOperationalPayload(value);
  const freshnessLabel: Record<string, string> = {
    fresh: '🟢 تازه',
    delayed: '🟡 با تأخیر',
    stale: '🔴 قدیمی',
    missing: '⚫ زمان ثبت نشده',
    future: '🟠 ناهماهنگی ساعت'
  };
  const gateLabel: Record<string, string> = {
    ready: '✅ آماده',
    blocked: '❌ مسدود',
    unknown: '❔ نامشخص'
  };
  const lines = [
    '📊 آمادگی عملیاتی و Telemetry',
    `زمان snapshot: ${timestamp(summary.generatedAt)}`,
    '',
    '⏱ تازگی داده'
  ];
  for (const item of summary.freshness) {
    const ageLabel = item.ageMinutes === null
      ? 'سن نامشخص'
      : `${num(Math.abs(item.ageMinutes), item.ageMinutes < 10 ? 1 : 0)} دقیقه`;
    lines.push(`• ${item.label}: ${freshnessLabel[item.state] ?? item.state} | ${ageLabel} | ${timestamp(item.observedAt)}`);
  }
  lines.push('  نکته: این سنجش session-aware نیست؛ stale بیرون ساعت بازار الزاماً خرابی نیست.', '', '🚦 گیت‌های مستقل');
  for (const gate of summary.gates) lines.push(`• ${gateLabel[gate.state] ?? gate.state} — ${gate.label}\n  ${gate.detail}`);
  const telemetry = summary.telemetry;
  lines.push(
    '',
    '🧭 آخرین تصمیم هماهنگ',
    telemetry.timestamp
      ? `${text(telemetry.symbol)} | ${faLabel(telemetry.decision)} | ${timestamp(telemetry.timestamp)}`
      : 'تصمیم ثبت‌شده‌ای وجود ندارد؛ telemetry نمونه‌سازی نمی‌شود.',
    `Confidence خام: ${pct(telemetry.confidence)} | عدم‌قطعیت: ${pct(telemetry.uncertainty)} | اختلاف ensemble: ${pct(telemetry.disagreement)}`,
    `منبع عدم‌قطعیت: ${telemetry.uncertaintySource === 'head_probability_entropy' ? 'Entropy مشتق از pUp/pFlat/pDown' : telemetry.uncertaintySource === 'reported_uncertainty' ? 'مقدار گزارش‌شدهٔ uncertainty' : 'ثبت نشده'}`,
    `Regime: ${text(telemetry.regime)}${telemetry.regimeConfidence === null ? ' (regimeProbabilities ثبت نشده)' : ` | اطمینان ${pct(telemetry.regimeConfidence)}`}`,
    `Risk decision: ${text(telemetry.riskDecision)} | policy: ${text(telemetry.riskPolicyVersion)}`,
    `کیفیت خبر: ${text(telemetry.newsQuality)} | کلندر: ${text(telemetry.calendarQuality)}`,
    '',
    '🔎 شواهد',
    `Feedback بالغ: ${num(summary.evidence.labeledPredictions, 0)} | Active hit-rate: ${pct(summary.evidence.activeHitRate)}`,
    `Signal مسدود ۲۴h: ${num(summary.evidence.blockedSignalsLast24h, 0)} | Agent error/stale: ${num(summary.evidence.agentErrors, 0)} | آنلاین: ${num(summary.evidence.onlineAgents, 0)}/${num(summary.evidence.totalAgents, 0)}`,
    `Data contract: ${text(summary.evidence.dataSchemaVersion)} | State: ${text(summary.evidence.stateVersion)}`,
    '',
    `LIVE READINESS: ${summary.liveReady ? '✅ READY' : '❌ NOT READY'}`,
    'آماده‌بودن Paper یا مدل به‌تنهایی مجوز اجرای واقعی نیست.'
  );
  return trimMessage(lines.join('\n'));
}

export function formatAlertsStatus(value: unknown): string {
  const data = asRecord(value);
  return trimMessage([
    '🔔 مرکز اعلان‌های تلگرام',
    `وضعیت: ${data.paused === true ? '⏸ متوقف' : '▶️ فعال'}`,
    `آخرین تغییر: ${timestamp(data.updatedAt)}`,
    '', 'این کلید فقط ارسال اعلان‌ها را متوقف/فعال می‌کند و روی معامله خودکار یا Risk Engine اثری ندارد.'
  ].join('\n'));
}

const trainingQualityReasonLabels: Record<string, string> = {
  PURGED_WALK_FORWARD_REQUIRED: 'آزمون Purged Walk-forward اجرا نشده',
  WALK_FORWARD_FOLDS_BELOW_MINIMUM: 'تعداد Foldهای Walk-forward کمتر از حداقل است',
  WALK_FORWARD_SEEDS_BELOW_MINIMUM: 'تعداد Seedهای آزمون کمتر از حداقل است',
  LOCKED_HOLDOUT_SELECTION_LEAKAGE: 'نشت اطلاعات از Locked holdout به انتخاب مدل تشخیص داده شد',
  RETURN_METRICS_REQUIRED: 'متریک‌های بازده برای تصمیم گیت ثبت نشده‌اند',
  VALIDATION_NET_RETURN_NOT_POSITIVE: 'بازده خالص Validation مثبت نیست',
  TEST_NET_RETURN_NOT_POSITIVE: 'بازده خالص Locked holdout مثبت نیست',
  TEST_SHARPE_BELOW_MINIMUM: 'Sharpe در Locked holdout کمتر از حداقل است',
  STRESS_TEST_RETURN_NOT_ABOVE_MINIMUM: 'بازده Stress test از حداقل عبور نکرد',
  TEST_DRAWDOWN_ABOVE_MAXIMUM: 'افت سرمایه در Locked holdout بیشتر از سقف است',
  VALIDATION_ACTIVE_TRADES_BELOW_MINIMUM: 'تعداد معاملات فعال Validation کمتر از حداقل است',
  TEST_ACTIVE_TRADES_BELOW_MINIMUM: 'تعداد معاملات Locked holdout کمتر از حداقل است',
  TREND_BASELINE_UNAVAILABLE: 'Baseline روند برای مقایسه در دسترس نیست',
  TEST_RETURN_DID_NOT_BEAT_TREND_BASELINE: 'بازده Locked holdout از Baseline روند بهتر نیست',
  TEST_BALANCED_ACCURACY_BELOW_MINIMUM: 'Balanced accuracy در Locked holdout کمتر از حداقل است',
  TEST_ROC_AUC_BELOW_MINIMUM: 'ROC-AUC در Locked holdout کمتر از حداقل است',
  VALIDATION_DIRECTIONAL_HIT_RATE_BELOW_MINIMUM: 'Hit rate جهت در Validation کمتر از حداقل است',
  TEST_DIRECTIONAL_HIT_RATE_BELOW_MINIMUM: 'Hit rate جهت در Locked holdout کمتر از حداقل است',
  NON_FINITE_EVALUATION_METRICS: 'یک یا چند متریک ارزیابی عدد معتبر نیست'
};

const finiteMetric = (record: AnyRecord, ...keys: string[]): number | null => {
  for (const key of keys) {
    const value = record[key];
    if (typeof value === 'number' && Number.isFinite(value)) return value;
  }
  return null;
};

const formatDuration = (value: unknown): string | null => {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) return null;
  const totalSeconds = Math.round(value);
  const days = Math.floor(totalSeconds / 86_400);
  const hours = Math.floor((totalSeconds % 86_400) / 3_600);
  const minutes = Math.floor((totalSeconds % 3_600) / 60);
  const seconds = totalSeconds % 60;
  const parts = [
    days > 0 ? `${num(days, 0)} روز` : null,
    hours > 0 ? `${num(hours, 0)} ساعت` : null,
    minutes > 0 ? `${num(minutes, 0)} دقیقه` : null,
    seconds > 0 || totalSeconds === 0 ? `${num(seconds, 0)} ثانیه` : null
  ].filter((part): part is string => Boolean(part));
  return parts.slice(0, 3).join(' و ');
};

const formatEvaluationMetrics = (label: string, value: unknown): string => {
  const metrics = asRecord(value);
  const netReturn = finiteMetric(metrics, 'netReturn', 'net_return', 'netReturnProxy');
  const sharpe = finiteMetric(metrics, 'sharpe', 'sharpeRatio', 'sharpe_proxy');
  const hitRate = finiteMetric(metrics, 'hitRate', 'directionalHitRate', 'directional_hit_rate');
  const activeTrades = finiteMetric(metrics, 'activeTrades', 'trades', 'activeTradeCount', 'active_trade_count');
  const maxDrawdown = finiteMetric(metrics, 'maxDrawdown', 'drawdown', 'max_drawdown');
  const balancedAccuracy = finiteMetric(metrics, 'balancedAccuracy', 'balanced_accuracy');
  const costMultiplier = finiteMetric(metrics, 'costMultiplier', 'stressCostMultiplier', 'cost_multiplier');
  const parts = [
    netReturn === null ? null : `بازده ${pct(netReturn)}`,
    sharpe === null ? null : `Sharpe ${num(sharpe, 3)}`,
    hitRate === null ? null : `Hit ${pct(hitRate)}`,
    activeTrades === null ? null : `معامله ${num(activeTrades, 0)}`,
    maxDrawdown === null ? null : `Max DD ${pct(maxDrawdown)}`,
    balancedAccuracy === null ? null : `Balanced accuracy ${pct(balancedAccuracy)}`,
    costMultiplier === null ? null : `هزینه ${num(costMultiplier, 2)}×`
  ].filter((part): part is string => Boolean(part));
  return `  ${ltr(label)}: ${parts.length ? parts.join(' | ') : 'دادهٔ معتبر ثبت نشده'}`;
};

const formatEvaluationPlan = (value: unknown, prefix = 'طرح آزمون'): string | null => {
  const evaluation = asRecord(value);
  const folds = finiteMetric(evaluation, 'folds', 'targetFolds', 'walkForwardFolds');
  const seeds = finiteMetric(evaluation, 'seeds', 'targetSeeds', 'seedsPerFold', 'walkForwardSeeds');
  const evaluations = finiteMetric(evaluation, 'evaluations', 'evaluationsPerHead', 'totalEvaluations', 'walkForwardEvaluations');
  const trainSamples = finiteMetric(evaluation, 'trainSamples', 'trainingSamples');
  const validationSamples = finiteMetric(evaluation, 'validationSamples', 'oosValidationSamples');
  const holdoutSamples = finiteMetric(evaluation, 'holdoutSamples', 'testSamples', 'lockedHoldoutSamples');
  const parts = [
    folds === null ? null : ltr(`${num(folds, 0)} fold`),
    seeds === null ? null : ltr(`${num(seeds, 0)} seed`),
    evaluations === null ? null : `${num(evaluations, 0)} ارزیابی ${ltr('OOS')}`,
    trainSamples === null ? null : ltr(`train ${num(trainSamples, 0)}`),
    validationSamples === null ? null : ltr(`validation ${num(validationSamples, 0)}`),
    holdoutSamples === null ? null : ltr(`locked holdout ${num(holdoutSamples, 0)}`)
  ].filter((part): part is string => Boolean(part));
  return parts.length ? `${prefix}: ${parts.join(' | ')}` : null;
};

const formatTrainingBudget = (value: unknown): string | null => {
  const budget = asRecord(value);
  if (!Object.keys(budget).length) return null;
  const epochs = finiteMetric(budget, 'epochs', 'epochCount');
  const datasetLimit = finiteMetric(budget, 'datasetLimit', 'maxSamples');
  const folds = finiteMetric(budget, 'targetFolds', 'folds', 'walkForwardFolds');
  const seeds = finiteMetric(budget, 'targetSeeds', 'seeds', 'seedsPerFold', 'walkForwardSeeds');
  const sequenceLength = finiteMetric(budget, 'sequenceLength', 'sequenceWindow');
  const batchSize = finiteMetric(budget, 'batchSize');
  const parts = [
    typeof budget.algorithm === 'string' && budget.algorithm.trim() ? `الگوریتم ${ltr(budget.algorithm, 60)}` : null,
    epochs === null ? null : ltr(`${num(epochs, 0)} epoch`),
    datasetLimit === null ? null : `سقف داده ${num(datasetLimit, 0)}`,
    batchSize === null ? null : ltr(`batch ${num(batchSize, 0)}`),
    folds === null ? null : `${ltr(`${num(folds, 0)} fold`)} هدف`,
    seeds === null ? null : `${ltr(`${num(seeds, 0)} seed`)} هدف`,
    sequenceLength === null ? null : ltr(`sequence ${num(sequenceLength, 0)} bars`)
  ].filter((part): part is string => Boolean(part));
  return parts.length ? `بودجهٔ آموزش: ${parts.join(' | ')}` : null;
};

const formatTrainingReason = (value: unknown): string => {
  const code = text(value, 120);
  const translation = trainingQualityReasonLabels[code];
  return translation ? `${translation} (${ltr(code, 120)})` : ltr(code, 120);
};

const describeTrainingError = (value: unknown): { summary: string; code: string } => {
  const code = text(value, 280);
  if (code.includes('WALK_FORWARD_TRAINING_SPLIT_MISSING_LABEL_CLASS')) {
    return {
      summary: `در یکی از تقسیم‌های زمانی ${ltr('Walk-forward')} حداقل یکی از کلاس‌های خرید، خنثی یا فروش وجود نداشت.`,
      code
    };
  }
  const memory = code.match(/AVAILABLE_MEMORY_(\d+)MB_BELOW_(\d+)MB/);
  if (memory) {
    return {
      summary: `حافظهٔ آزاد برای آموزش کافی نبود: ${ltr(`${memory[1]} MB`)} موجود بود و حداقل ${ltr(`${memory[2]} MB`)} لازم است.`,
      code
    };
  }
  if (code.includes('ATTRIBUTE_ERROR')) {
    return {
      summary: 'آموزش به‌دلیل خطای داخلی در دسترسی به یکی از ویژگی‌ها یا خروجی‌های مدل متوقف شد.',
      code
    };
  }
  return {
    summary: 'آموزش با یک خطای فنی متوقف شد؛ کد زیر برای بررسی دقیق ثبت شده است.',
    code
  };
};

const appendUnifiedTrainingResults = (lines: string[], payload: AnyRecord, stage: string): void => {
  const duration = formatDuration(payload.durationSeconds);
  if (duration) lines.push(`مدت چرخه: ${duration}`);
  const budget = formatTrainingBudget(payload.trainingBudget);
  if (budget) lines.push(budget);
  const summary = formatEvaluationPlan(payload.evaluationSummary);
  if (summary) lines.push(summary);

  const heads = list(payload.headResults).map(asRecord);
  if (heads.length) {
    lines.push(
      '',
      `نتیجهٔ واقعی هر ${ltr('Head')}:`,
      `${ltr('Holdout')} = بخش دست‌نخوردهٔ تاریخ بازار؛ ${ltr('Stress')} = همان بخش با هزینهٔ اجرای بالاتر.`
    );
  }
  if (heads.some((head) => head.status === 'failed' || head.status === 'invalid')) {
    lines.push(`برای ${ltr('Head')}های خطادار آموزش کامل نشد؛ بنابراین تست معتبر ${ltr('Validation/Holdout/Stress')} تولید نشد.`);
  }
  for (const head of heads.slice(0, 8)) {
    const status = String(head.status ?? 'unknown');
    const statusPresentation = ({
      trained: `✅ قبول پژوهشی — فقط ${ltr('Shadow')}`,
      rejected: '🟠 رد گیت کیفیت',
      failed: '🔴 خطای آموزش',
      skipped: '⚪ اجرا نشد',
      invalid: '🔴 خروجی نامعتبر'
    } as Record<string, string>)[status] ?? `• ${text(status, 50)}`;
    const horizon = finiteMetric(head, 'horizonMinutes', 'horizon');
    const identity = [
      horizon === null ? 'افق نامشخص' : `افق ${num(horizon, 0)} دقیقه`,
      statusPresentation,
      typeof head.version === 'string' && head.version ? `نسخه ${ltr(head.version, 80)}` : null,
      typeof head.samples === 'number' && Number.isFinite(head.samples) ? `${num(head.samples, 0)} نمونه` : null
    ].filter((part): part is string => Boolean(part));
    lines.push(`• ${identity.join(' | ')}`);

    const distribution = asRecord(head.classDistribution);
    const sellLabels = finiteMetric(distribution, 'sell');
    const flatLabels = finiteMetric(distribution, 'flat');
    const buyLabels = finiteMetric(distribution, 'buy');
    const labelTotal = (sellLabels ?? 0) + (flatLabels ?? 0) + (buyLabels ?? 0);
    const directionalRate = finiteMetric(distribution, 'directionalRate')
      ?? (labelTotal > 0 ? ((sellLabels ?? 0) + (buyLabels ?? 0)) / labelTotal : null);
    if (sellLabels !== null || flatLabels !== null || buyLabels !== null) {
      lines.push(
        `  توزیع برچسب: فروش ${num(sellLabels, 0)} | خنثی ${num(flatLabels, 0)} | خرید ${num(buyLabels, 0)}`
        + (directionalRate === null ? '' : ` | سهم جهت‌دار ${pct(directionalRate)}`)
      );
    }

    if (status === 'failed' || status === 'invalid') {
      const error = head.error ?? head.detail;
      if (error !== undefined && error !== null) {
        const presentation = describeTrainingError(error);
        lines.push(`  علت: ${presentation.summary}`);
        lines.push(`  کد فنی: ${ltr(presentation.code, 280)}`);
      }
    } else if (status === 'skipped') {
      lines.push(`  اجرا نشد: ${text(head.detail, 260)}`);
    } else {
      lines.push(
        formatEvaluationMetrics('Validation OOS', head.validation),
        formatEvaluationMetrics('Locked holdout/test', head.holdout ?? head.test),
        formatEvaluationMetrics('Stress test', head.stress)
      );
      const plan = formatEvaluationPlan(head.evaluation, '  شواهد آزمون');
      if (plan) lines.push(plan);
      const allReasons = list(head.qualityGateReasons ?? head.reasons);
      const reasons = allReasons.slice(0, 4);
      if (reasons.length) {
        const remainder = allReasons.length - reasons.length;
        lines.push(`  دلایل گیت: ${reasons.map(formatTrainingReason).join('؛ ')}${remainder > 0 ? `؛ +${num(remainder, 0)} دلیل دیگر` : ''}`);
      }
      else if (status === 'rejected' && head.detail) lines.push(`  دلیل رد: ${text(head.detail, 280)}`);
    }
  }

  if (stage === 'failed') {
    lines.push('', `نتیجهٔ نهایی: آموزش کامل نشد و این چرخه مدل و تست معتبر کامل تولید نکرد؛ ${ltr('Bundle')} قابل استفاده یا ارتقا نیست.`);
  } else if (stage === 'rejected') {
    lines.push('', `نتیجهٔ نهایی: آموزش و آزمون‌های ${ltr('OOS')}، ${ltr('Locked holdout')} و ${ltr('Stress')} اجرا شد؛ اما حداقل یک گیت کیفیت رد شد و ${ltr('Bundle')} ارتقا یا اجرا نمی‌شود.`);
  } else if (stage === 'completed' && payload.resultStatus !== 'skipped') {
    lines.push('', `نتیجهٔ نهایی: گیت پژوهشی عبور کرده است؛ خروجی همچنان فقط ${ltr('Shadow')} است و مجوز معامله یا استقرار ندارد.`);
  }
};

export function formatNotification(value: unknown): string {
  const item = asRecord(value); const payload = asRecord(item.payload);
  if (item.kind === 'operational_event') {
    const sourceLabel = ({
      news_language_training: 'مدل محلی فهم چندزبانه اخبار',
      unified_training: 'مدل یکپارچه چندافقی',
      impulse_precursor_training: 'مدل فرصت سریع Stage-A',
      rl_training: 'مدل تقویتی PPO',
      foundation_shadow: 'مدل Foundation در حالت Shadow',
      foundation_historical_evaluation: 'ارزیابی تاریخی Foundation'
    } as Record<string, string>)[String(payload.source)] ?? text(payload.source);
    const stage = String(payload.stage);
    const stagePresentation = payload.resultStatus === 'skipped'
      ? ['⚪', 'بدون اجرای مدل پایان یافت (غیرفعال یا داده کافی نبود)']
      : ({
      started: ['🔵', 'شروع شد'],
      completed: ['✅', 'با موفقیت تمام شد'],
      rejected: ['🟠', 'تمام شد، اما گیت کیفیت آن را رد کرد'],
      failed: ['🔴', 'با خطا متوقف شد']
    } as Record<string, [string, string]>)[stage] ?? ['•', text(stage)];
    const lines = [
      `${stagePresentation[0]} اعلان چرخه مدل`,
      `${sourceLabel}: ${stagePresentation[1]}`,
      `زمان: ${timestamp(payload.occurredAt)}`
    ];
    if (payload.source === 'unified_training') {
      if (stage === 'started') {
        lines.push(`افق‌ها: ${list(payload.horizonsMinutes).map((value) => `${num(value, 0)} دقیقه`).join('، ') || dash}`);
        lines.push(`ورودی چندتایم‌فریم: ${list(payload.stateTimeframes).map(String).join('، ') || dash}`);
      } else {
        lines.push(`${ltr('Head')}ها — قبول: ${num(payload.trained, 0)} | رد: ${num(payload.rejected, 0)} | خطا: ${num(payload.failed, 0)}`);
        if (payload.bundleId) lines.push(ltr(`Bundle: ${text(payload.bundleId, 120)}`));
      }
      appendUnifiedTrainingResults(lines, payload, stage);
      appendNeuralTelemetry(lines, payload);
    } else if (payload.source === 'impulse_precursor_training') {
      const metrics = asRecord(payload.metrics);
      const tiers = asRecord(payload.tierCounts);
      const speed = asRecord(payload.speedCounts);
      const xauSix = asRecord(payload.xauSixDollar);
      const weights = asRecord(payload.weightDiagnostics);
      const stability = asRecord(payload.featureStability);
      if (stage === 'started') {
        lines.push(
          'هدف: تشخیص پیش‌نشانگر حرکت هزینه‌آگاه 1R/1.5R/2R در پنج کندل یک‌دقیقه‌ای آینده؛ این مدل به‌تنهایی جهت یا مجوز سفارش تعیین نمی‌کند.'
        );
      } else {
        lines.push(
          `نمونه: ${num(payload.samples, 0)} | فرصت مثبت: ${num(payload.positives, 0)} | نرخ فرصت: ${pct(payload.positiveRate)}`,
          `شدت‌ها — متوسط 1R: ${num(tiers.medium, 0)} | قوی 1.5R: ${num(tiers.strong, 0)} | خیلی‌قوی 2R: ${num(tiers.exceptional, 0)} | آرام: ${num(tiers.quiet, 0)}`,
          `سرعت اولین 1R — فوری ۱–۲ کندل: ${num(speed.immediateOneToTwoBars, 0)} | سریع ۳ کندل: ${num(speed.fastThreeBars, 0)} | دیرهنگام ۴–۵: ${num(speed.lateFourToFiveBars, 0)} | نرسیده: ${num(speed.noFastProfit, 0)}`,
          `طلا XAUUSD — حرکت حداقل ۶ دلار در ۵ کندل: ${num(xauSix.positives, 0)} از ${num(xauSix.eligible, 0)} (${pct(xauSix.positiveRate)})؛ این ۶ دلار تغییر قیمت اونس است، نه سود حساب`,
          `شاهد مؤثر پس از حذف هم‌پوشانی: ${num(weights.effectiveSamples, 0)} از ${num(payload.samples, 0)} | میانگین وزن: ${num(weights.average)}`,
          `ROC-AUC آزمون: ${num(metrics.test_roc_auc)} | Average precision: ${num(metrics.test_average_precision)}`
        );
        const stableFeatures = list(stability.topFeatures)
          .map(asRecord)
          .filter((feature) => feature.name)
          .slice(0, 5);
        if (stableFeatures.length) {
          lines.push(
            `پارامترهای تکرارشونده در ${num(stability.independentFoldCount, 0)} Fold و ${num(stability.seedCount, 0)} Seed: ${stableFeatures.map((feature) => `${ltr(text(feature.name, 90))} (${pct(feature.selectionFrequency)})`).join('، ')}`,
            'این فهرست پایداری انتخاب خارج از یک اجرای شانسی است؛ علت‌ومعلول یا تضمین سود نیست.'
          );
        }
      }
    } else if (payload.source === 'rl_training') {
      if (stage === 'started') {
        lines.push(`الگوریتم: ${text(payload.algorithm)} | نماد: ${text(payload.symbol)} ${text(payload.timeframe)} | Step: ${num(payload.trainSteps, 0)}`);
      } else {
        const metrics = asRecord(payload.metrics);
        lines.push(`نمونه آموزشی: ${num(payload.samples, 0)}${payload.policyVersion ? ` | Policy: ${text(payload.policyVersion, 100)}` : ''}`);
        if (Object.keys(metrics).length) {
          const locked = metrics.locked_holdout_evaluated === 1
            && typeof metrics.locked_holdout_total_return === 'number';
          if (locked) lines.push(
            `Selection validation: بازده ${pct(metrics.selection_validation_total_return)} | Sharpe ${num(metrics.selection_validation_mean_sharpe)} | DD ${pct(metrics.selection_validation_max_drawdown)} | معامله ${num(metrics.selection_validation_number_of_trades, 0)}`,
            `Locked holdout: بازده ${pct(metrics.locked_holdout_total_return)} | Sharpe ${num(metrics.locked_holdout_mean_sharpe)} | DD ${pct(metrics.locked_holdout_max_drawdown)} | معامله ${num(metrics.locked_holdout_number_of_trades, 0)}`,
            `Locked stress: بازده ${pct(metrics.locked_holdout_stress_total_return)} | Sharpe ${num(metrics.locked_holdout_stress_mean_sharpe)} | DD ${pct(metrics.locked_holdout_stress_max_drawdown)}`
          );
          else lines.push(
            'Locked holdout مستقل: N/A',
            `⚪ Legacy فقط برای تاریخ قدیمی: Validation ${pct(metrics.validation_total_return)} | Walk-forward ${pct(metrics.walk_forward_mean_return)} | Stress ${pct(metrics.stress_cost_total_return)}`
          );
        }
      }
    } else if (payload.source === 'news_language_training') {
      const metrics = asRecord(payload.metrics);
      if (stage === 'started') {
        lines.push(
          `معماری: ${text(payload.architecture)} | حداقل کل: ${num(payload.minimumSamples, 0)} | حداقل معلم مستقل: ${num(payload.minimumTrustedSamples, 0)}`,
          'تقسیم داده: زمانی بر اساس لحظهٔ در‌دسترس‌شدن؛ نام منبع ویژگی مدل نیست و برچسب‌های خود مدل از آموزش/آزمون حذف شده‌اند.'
        );
      } else {
        lines.push(
          `کل خبر: ${num(payload.samples, 0)} | آموزش: ${num(payload.trainSamples, 0)} | اعتبارسنجی: ${num(payload.validationSamples, 0)} | آزمون قفل‌شده: ${num(payload.testSamples, 0)}`,
          `Macro-F1 نوع رویداد: ${pct(metrics.locked_test_trusted_teacher_raw_event_type_macro_f1 ?? metrics.locked_test_weak_label_raw_event_type_macro_f1)} | شدت: ${pct(metrics.locked_test_trusted_teacher_raw_impact_level_macro_f1 ?? metrics.locked_test_weak_label_raw_impact_level_macro_f1)} | ارز: ${pct(metrics.locked_test_trusted_teacher_raw_currency_macro_f1 ?? metrics.locked_test_weak_label_raw_currency_macro_f1)} (معلم مستقل)`,
          `معلم مستقل: ${num(metrics.trusted_teacher_documents, 0)} | برچسب خودِ مدل حذف‌شده: ${num(metrics.local_language_self_labels_excluded, 0)}`,
          payload.modelVersion ? `نسخه: ${text(payload.modelVersion, 120)}` : ''
        );
      }
      lines.push('این امتیازها فقط سنجش فهم خبر روی معلم مستقل‌اند؛ نه دقت جهت بازار یا سوددهی و نه تضمین نتیجه.');
    } else if (payload.source === 'foundation_shadow') {
      if (stage === 'started') lines.push(`نمادها: ${list(payload.symbols).map(String).join('، ') || dash} | تایم‌فریم: ${text(payload.timeframe)}`);
      else lines.push(`پیش‌بینی ثبت‌شده: ${num(payload.predicted, 0)} | ردشده/کمبود داده: ${num(payload.skipped, 0)} | خطا: ${num(payload.failed, 0)}`);
    } else if (payload.source === 'foundation_historical_evaluation') {
      if (stage === 'started') {
        lines.push(
          `نمادها: ${list(payload.symbols).map(String).join('، ') || dash} | تایم‌فریم: ${text(payload.timeframe)}`,
          `پنجره: ${num(payload.contextLength, 0)} کندل | آیندهٔ نگه‌داشته‌شده: ${num(payload.predictionLength, 0)} کندل | سقف مبدأ: ${num(payload.maximumOrigins, 0)}`
        );
      } else {
        lines.push(
          `مبدأ این چرخه: ${num(payload.casesSubmitted, 0)} | کل شاهد ذخیره‌شده: ${num(payload.accumulatedPoints, 0)}`,
          `Providerها — ارزیابی‌شده: ${num(payload.evaluatedProviders, 0)} | مسدود: ${num(payload.blockedProviders, 0)} | خطا: ${num(payload.failedProviders, 0)}`
        );
        for (const item of list(payload.providers).map(asRecord).slice(0, 4)) {
          lines.push(
            `• ${ltr(text(item.providerKey, 80))} | ${text(item.status)} | نمونه ${num(item.samples, 0)} | Hit ${pct(item.activeHitRate)} | بازده خالص ${pct(item.netDirectionalReturnAfterCost)} | بهبود MAE ${num(item.maeImprovementVsZeroReturn, 6)} | پوشش ${pct(item.intervalCoverage)}`
          );
        }
        lines.push('این ارزیابی تاریخی فقط تشخیصی است؛ بدون بازخورد زندهٔ بالغ وزن Router یا مجوز سفارش نمی‌سازد.');
      }
    }
    if (payload.detail) lines.push(`جزئیات: ${['unified_training', 'impulse_precursor_training'].includes(String(payload.source)) ? ltr(payload.detail, 500) : text(payload.detail, 500)}`);
    lines.push('', `این چرخه پژوهشی/${ltr('Shadow')} است؛ پایان آموزش به‌تنهایی مجوز معامله یا استقرار مدل نیست.`);
    return trimMessage(lines.join('\n'));
  }
  if (item.kind === 'news') {
    const analysis = asRecord(payload.analysis);
    const hasAnalysis = Boolean(payload.analysis);
    return trimMessage([
      '📰 خبر جدید',
      text(analysis.titleFa ?? payload.title, 500),
      `منبع: ${text(payload.source)} | زمان: ${timestamp(payload.publishedAt)}`,
      hasAnalysis ? `اهمیت: ${faLabel(analysis.impactLevel)} | لحن: ${faLabel(analysis.tone)} | اطمینان: ${pct(analysis.confidence)} | وضعیت: ${faLabel(analysis.tradePermission)}` : 'تحلیل معتبر AI هنوز آماده نیست.',
      hasAnalysis ? `نمادهای درگیر: ${formatBias(analysis)}` : '',
      ...formatStructuredUnderstanding(analysis.structuredSignals),
      hasAnalysis ? `خلاصه: ${text(analysis.summaryFa ?? analysis.summary, 500)}` : '',
      hasAnalysis ? `اثر احتمالی بازار: ${text(analysis.marketImpactFa ?? analysis.reasonFa ?? analysis.reason, 650)}` : '',
      typeof payload.url === 'string' ? payload.url : ''
    ].filter(Boolean).join('\n'));
  }
  if (item.kind === 'news_cluster') return trimMessage([
    '🧩 جمع‌بندی خبرهای هم‌موضوع',
    text(payload.titleFa ?? payload.title, 500),
    `منابع: ${num(payload.sourceCount, 0)} | اهمیت: ${faLabel(payload.impactLevel)} | اطمینان: ${pct(payload.confidence)}`,
    `نمادهای درگیر: ${formatBias(payload)}`,
    ...formatStructuredUnderstanding(payload.structuredSignals),
    `جمع‌بندی: ${text(payload.summaryFa, 600)}`,
    payload.conflicting === true ? 'هشدار: منابع هم‌جهت نیستند؛ تأیید قیمت لازم است.' : '',
    list(payload.sourceNames).map(String).filter(Boolean).length ? `منبع‌ها: ${list(payload.sourceNames).map(String).filter(Boolean).join('، ')}` : ''
  ].filter(Boolean).join('\n'));
  if (item.kind === 'signal') return `📈 سیگنال جدید\n${text(payload.symbol)} ${text(payload.timeframe)} | ${faLabel(payload.direction)}\nاطمینان: ${pct(payload.confidence)} | امتیاز: ${num(payload.finalScore)} | ریسک: ${faLabel(payload.riskStatus)}`;
  if (item.kind === 'paper_trade') return `🧾 نتیجه معامله\n${text(payload.symbol)} ${faLabel(payload.direction)} | ${faLabel(payload.strategy)} | حساب ${faLabel(payload.source)}\nنتیجه: ${faLabel(payload.result)} | PnL: ${num(payload.pnl)} | R: ${num(payload.rMultiple)}\n${timestamp(payload.closedAt)}`;
  if (item.kind === 'economic_event') return `🗓 رویداد اقتصادی مهم\n[${faLabel(payload.impactLevel)}] ${text(payload.currency)} — ${text(payload.eventName)}\nزمان: ${timestamp(payload.scheduledAt)}\nپیش‌بینی: ${text(payload.forecast)} | قبلی: ${text(payload.previous)}\nمنبع: ${text(payload.source)}`;
  return `🛡 رخداد ریسک\n[${text(payload.severity)}] ${text(payload.type)} ${text(payload.symbol)}\n${text(payload.reason, 500)}`;
}

export function formatRuntimeSettingValue(setting: Pick<RuntimeSetting, 'unit'>, value: unknown): string {
  if (setting.unit === 'boolean') return value === true ? '🟢 فعال' : value === false ? '⚪ غیرفعال' : dash;
  if (typeof value !== 'number' || !Number.isFinite(value)) return dash;
  if (setting.unit === 'percent') return `${Number((value * 100).toFixed(2))}%`;
  if (setting.unit === 'r_multiple') return `${num(value, 3)}R`;
  if (setting.unit === 'minutes') {
    if (value % 1_440 === 0) return `${value / 1_440} روز`;
    if (value % 60 === 0) return `${value / 60} ساعت`;
    return `${num(value, 0)} دقیقه`;
  }
  if (setting.unit === 'seconds') {
    if (value % 86_400 === 0) return `${value / 86_400} روز`;
    if (value % 3_600 === 0) return `${value / 3_600} ساعت`;
    return `${num(value, 0)} ثانیه`;
  }
  return num(value, 0);
}

function runtimeSettings(value: unknown, state?: SettingsUiState): RuntimeSetting[] {
  return list(asRecord(value).settings).map(asRecord).filter((setting): setting is RuntimeSetting => (
    typeof setting.key === 'string'
    && isVisibleSettingKey(setting.key)
    && typeof setting.labelFa === 'string'
    && ['risk', 'unified_demo', 'fast_demo', 'rl_demo', 'learning'].includes(String(setting.group))
    && runtimeSettingVisibleForState(setting as RuntimeSetting, state)
  ));
}

export type TradingSettingsContext = {
  system?: unknown;
  risk?: unknown;
  unified?: unknown;
  uiState?: SettingsUiState;
};

export function formatRuntimeSettings(value: unknown, group?: RuntimeSettingGroup, context: TradingSettingsContext = {}): string {
  const data = asRecord(value);
  const system = asRecord(context.system);
  const risk = asRecord(context.risk);
  const unified = asRecord(context.unified);
  const uiState: SettingsUiState = context.uiState ?? {
    legacyExecutionLocked: system.legacyExecutionLocked === true,
    candidateDemoOrderExecutionConfigured: system.candidateDemoOrderExecutionConfigured === true,
    candidateDemoEnvironmentConfigured: unified.candidateDemoEnvironmentConfigured === true
  };
  const settings = runtimeSettings(value, uiState).filter((setting) => !group || setting.group === group);
  const application = asRecord(data.application);
  const apiApplication = asRecord(application.api);
  const engineApplication = asRecord(application.tradingEngine);
  const workerApplication = asRecord(application.workers);
  const title = group ? groupLabels[group] : '⚙️ تنظیمات مؤثر سیستم';
  const candidate = asRecord(risk.candidateDemoLimits);
  const qualityPassed = unified.candidateDemoQualityQualified === true;
  const rejectedExploration = false;
  const lines = [
    title,
    `حالت پیکربندی: ${faLabel(data.configuredMode)} | Live: ${data.liveTradingEnabled === true ? '🔴 فعال' : '🟢 خاموش'}`,
    `Revision: ${num(data.revision, 0)} | API: ${text(apiApplication.status)} r${num(apiApplication.revision, 0)} | Engine: ${text(engineApplication.status)} r${num(engineApplication.revision, 0)} | Workers: ${text(workerApplication.status)} r${num(workerApplication.revision, 0)}`
  ];
  if (!group) {
    lines.push(
      '',
      '🧪 مسیر اجرای فعال: Unified Candidate → MT5 Demo',
      `Broker execution: ${system.brokerOrderExecutionEnabled === true ? '🟢 پیکربندی‌شده؛ تأیید Demo قبل از هر سفارش' : '🟠 مسدود / ناقص'}`,
      `کیفیت Bundle: ${qualityPassed ? '🟢 همه Head‌ها قبول' : rejectedExploration ? '🟠 ردشده؛ فقط exploration کنترل‌شده Demo' : '🟠 ردشده / غیرمجاز برای اجرا'}`,
      'Rejected-model exploration: غیرفعال و غیرقابل‌فعال‌سازی؛ مدل ردشده فقط Shadow است',
      `حدهای مؤثر Unified: معامله/روز ${num(candidate.maxTradesPerDay, 0)} | پوزیشن ${num(candidate.maxOpenPositions, 0)} | باخت متوالی ${num(candidate.maxConsecutiveLosses, 0)} | DD روزانه ${pct(candidate.maxDailyDrawdown)}`
    );
    if (uiState.legacyExecutionLocked === true) lines.push('↪️ Fast Scalp قدیمی قفل است؛ کنترل‌های بی‌اثر آن در این پنل نمایش داده نمی‌شوند.');
  }
  if (engineApplication.error) lines.push(`هشدار همگام‌سازی Engine: ${text(engineApplication.error, 180)}`);
  if (!settings.length) lines.push('', group === 'unified_demo'
    ? 'کنترل Unified Demo از Runtime schema برنگشته است؛ هیچ گزینه ENV-only یا بی‌اثر به‌عنوان قابل ویرایش نمایش داده نمی‌شود.'
    : 'تنظیم مؤثر و قابل‌نمایشی در این گروه برنگشت.');
  for (const setting of settings) {
    const source = setting.source === 'runtime' ? 'Override' : 'ENV';
    const access = isSafeSettingKey(setting.key) ? 'قابل ویرایش دومرحله‌ای' : 'فقط نمایش';
    lines.push('', `${setting.demoOnly ? '🧪' : '•'} ${setting.labelFa}: ${formatRuntimeSettingValue(setting, setting.value)}`, `  منبع: ${source} | ${access} | اعمال روی: ${list(setting.targets).map(String).join('، ') || dash}`);
  }
  lines.push('', 'تغییرات فقط از فهرست محدود و اعتبارسنجی‌شده انجام می‌شوند؛ اطلاعات حساب، Secret و Live در این پنل قابل ویرایش نیستند.');
  return trimMessage(lines.join('\n'));
}

export function formatSettingEditor(setting: RuntimeSetting): string {
  return trimMessage([
    `✏️ ${setting.labelFa}`,
    setting.descriptionFa,
    '',
    `مقدار مؤثر: ${formatRuntimeSettingValue(setting, setting.value)}`,
    `مقدار ENV: ${formatRuntimeSettingValue(setting, setting.envValue)} | منبع فعلی: ${setting.source === 'runtime' ? 'Runtime override' : 'ENV'}`,
    setting.kind === 'boolean'
      ? 'نوع: کلید روشن/خاموش'
      : `بازه مجاز: ${formatRuntimeSettingValue(setting, setting.min)} تا ${formatRuntimeSettingValue(setting, setting.max)} | هر گام: ${formatRuntimeSettingValue(setting, setting.step)}`,
    `سرویس هدف: ${setting.targets.join('، ') || dash}`,
    setting.demoOnly ? '🧪 این گزینه فقط در Demo و با Live خاموش قابل اعمال است.' : '',
    '',
    'با دکمه‌ها مقدار پیشنهادی را بساز؛ قبل از اعمال، پیش‌نمایش و تأیید جداگانه نمایش داده می‌شود.'
  ].filter(Boolean).join('\n'));
}

export function formatSettingIntent(value: SettingIntent): string {
  const setting = value.setting as RuntimeSetting;
  const rejectedExploration = value.setting.key === 'unifiedCandidateDemoAllowRejectedExploration'
    && value.proposedValue === true;
  return trimMessage([
    '🧾 پیش‌نمایش تغییر تنظیم',
    `${text(value.setting.labelFa)}: ${formatRuntimeSettingValue(setting, value.currentValue)} ← ${formatRuntimeSettingValue(setting, value.proposedValue)}`,
    `Revision مورد انتظار: ${num(value.expectedRevision, 0)}`,
    `انقضای درخواست: ${timestamp(value.expiresAt)}`,
    '',
    value.riskIncreasing
      ? '⚠️ این تغییر ظرفیت ریسک/اکتشاف را بیشتر می‌کند. افزایش معامله، یادگیری یا سود را تضمین نمی‌کند.'
      : 'ℹ️ تغییر فقط پس از تأیید نهایی و ثبت در Audit اعمال می‌شود.',
    rejectedExploration
      ? '⚠️ گیت کیفیت رد شده است. روشن‌کردن این گزینه فقط exploration کنترل‌شده روی حساب Demo است؛ مدل را قبول‌شده یا سودده نمی‌کند.'
      : '',
    '',
    'هیچ شمارنده افت سرمایه‌ای ریست نمی‌شود و محدودیت‌های بازار، خبر، کیفیت مدل و اسپرد همچنان برقرارند.'
  ].join('\n'));
}

export function formatAppliedSetting(value: unknown): string {
  const data = asRecord(value);
  const setting = asRecord(data.setting) as RuntimeSetting;
  const application = asRecord(data.application);
  return trimMessage([
    data.applied === true ? '✅ تنظیم با موفقیت اعمال شد' : '⚠️ نتیجه اعمال تنظیم',
    `${text(setting.labelFa)}: ${formatRuntimeSettingValue(setting, setting.value)}`,
    `Revision جدید: ${num(data.revision, 0)} | منبع: ${setting.source === 'runtime' ? 'Runtime override' : text(setting.source)}`,
    `Trading Engine: ${text(application.status)} r${num(application.revision, 0)}`,
    application.error ? `خطای همگام‌سازی: ${text(application.error, 220)}` : '',
    '',
    'اگر یکی از سرویس‌ها revision جدید را نگرفته باشد، تا همگام‌سازی کامل روی مقدار قبلی/حالت امن باقی می‌ماند.'
  ].filter(Boolean).join('\n'));
}

export function formatSettingsAudit(value: unknown): string {
  const items = list(asRecord(value).items).map(asRecord)
    .filter((item) => typeof item.key === 'string' && isVisibleSettingKey(item.key));
  const lines = ['🧾 تاریخچه تغییرات تنظیمات'];
  if (!items.length) lines.push('هنوز تغییری ثبت نشده است.');
  for (const item of items.slice(0, 12)) {
    const normalizedKey = String(item.key).toLowerCase();
    const pseudoSetting = { unit: normalizedKey.includes('drawdown') || normalizedKey.includes('confidence') || normalizedKey.includes('riskpertrade') || normalizedKey.includes('rate') ? 'percent' : normalizedKey.includes('enabled') ? 'boolean' : normalizedKey.includes('minutes') ? 'minutes' : normalizedKey.includes('seconds') ? 'seconds' : 'count' } as Pick<RuntimeSetting, 'unit'>;
    lines.push('', `• ${text(item.key, 65)} | r${num(item.revision, 0)} | ${timestamp(item.timestamp)}`, `  ${formatRuntimeSettingValue(pseudoSetting, item.previousValue)} ← ${formatRuntimeSettingValue(pseudoSetting, item.newValue)}${item.riskIncreasing === true ? ' | ⚠️ افزایش ریسک' : ''}`, `  عامل: ${text(item.actor, 80)} | کانال: ${text(item.channel, 30)}`);
  }
  return trimMessage(lines.join('\n'));
}

const actionStatusLabels: Record<string, string> = {
  pending: '🟡 در صف', running: '🔵 در حال اجرا', completed: '✅ کامل', failed: '🔴 ناموفق'
};

export function formatTrainingActions(value: unknown): string {
  const items = list(asRecord(value).items).map(asRecord)
    .filter((item) => ['standard_training', 'news_language_training'].includes(String(item.action)));
  const lines = [
    '🚀 کنترل آموزش و Feedback',
    'درخواست‌ها وارد صف کم‌حافظه می‌شوند و هم‌زمان اجرا نمی‌شوند.'
  ];
  if (!items.length) lines.push('', 'درخواست آموزشی ثبت نشده است.');
  for (const item of items.slice(0, 10)) {
    const action = item.action as ControlAction;
    lines.push('', `• ${actionLabels[action] ?? text(item.action)} — ${actionStatusLabels[String(item.status)] ?? text(item.status)}`, `  درخواست: ${timestamp(item.requestedAt)}${item.startedAt ? ` | شروع: ${timestamp(item.startedAt)}` : ''}${item.finishedAt ? ` | پایان: ${timestamp(item.finishedAt)}` : ''}`, item.detail ? `  نتیجه: ${text(item.detail, 240)}` : '');
  }
  lines.push('', 'آموزش دوره‌ای آفلاین است؛ تغییر وزن مدل بعد از تک‌تک معاملات Demo انجام نمی‌شود و مدل جدید باید دوباره از گیت کیفیت عبور کند.');
  return trimMessage(lines.filter(Boolean).join('\n'));
}

export function formatTrainingConfirmation(action: ControlAction, expiresAt: number): string {
  return trimMessage([
    `🚀 تأیید ${actionLabels[action]}`,
    `اعتبار درخواست تا: ${timestamp(new Date(expiresAt))}`,
    '',
    'این کار ممکن است CPU/RAM مصرف کند؛ درخواست در صف کم‌حافظه قرار می‌گیرد و اجرای هم‌زمان تکراری حذف می‌شود.',
    'نتیجه آموزش خودکار Deploy نمی‌شود و باید گیت‌های validation، test و drawdown را پاس کند.'
  ].join('\n'));
}

export function formatDemoResetConfirmation(value: unknown, expiresAt: number): string {
  const data = asRecord(value);
  const system = asRecord(data.system);
  const execution = asRecord(data.execution);
  const openPositions = list(execution.openPositions).length;
  return trimMessage([
    '🧹 تأیید ریست امن جلسه Demo',
    `اعتبار درخواست تا: ${timestamp(new Date(expiresAt))}`,
    `حالت: ${faLabel(system.tradingMode)} | Live: ${system.liveTradingEnabled === true ? '🔴 فعال' : '🟢 خاموش'} | پوزیشن MT5 باز: ${openPositions}`,
    '',
    'این action یک epoch پژوهشی Audit‌شدهٔ جدید می‌سازد: شمارندهٔ مؤثر معامله‌های امروز و باخت متوالی جلسه از صفر شروع می‌شود.',
    'تاریخچه خام معاملات Broker و شواهد افت روزانه/کل پاک یا صفر نمی‌شوند.',
    'گیت‌های سخت freshness، کیفیت/edge مدل، اسپرد، خبر، SL/TP، افت سرمایه و پوزیشن باز همچنان برقرارند؛ ریست معامله را اجباری نمی‌کند.',
    '',
    openPositions > 0
      ? '⛔ پوزیشن باز وجود دارد؛ درخواست ارسال نمی‌شود.'
      : 'با تأیید، درخواست در صف کم‌حافظه قرار می‌گیرد.'
  ].join('\n'));
}

export function formatDemoResetStatus(value: unknown): string {
  const items = list(asRecord(value).items)
    .map(asRecord)
    .filter((item) => item.action === 'demo_session_reset');
  const lines = [
    '🧹 وضعیت ریست امن Demo',
    'این گزارش فقط action‌های demo_session_reset را نشان می‌دهد.'
  ];
  if (!items.length) lines.push('', 'هنوز درخواست ریست Demo ثبت نشده است.');
  for (const item of items.slice(0, 8)) {
    const result = asRecord(item.result);
    const boundary = asRecord(result.verifiedBoundary);
    const epoch = asRecord(result.sessionEpoch);
    lines.push(
      '',
      `• ${actionStatusLabels[String(item.status)] ?? text(item.status)} | درخواست: ${timestamp(item.requestedAt)}`,
      item.startedAt ? `  شروع: ${timestamp(item.startedAt)}${item.finishedAt ? ` | پایان: ${timestamp(item.finishedAt)}` : ''}` : '',
      item.detail ? `  نتیجه: ${text(item.detail, 320)}` : '',
      result.contractVersion ? `  قرارداد: ${ltr(result.contractVersion, 60)} | MT5 واقعی: ${faLabel(boundary.actualBrokerMode)}` : '',
      result.effectiveTradesTodayReset === true
        ? `  سهمیه مؤثر معاملهٔ جلسه: ${num(result.effectiveTradesTodayBeforeReset, 0)} ← ${num(result.effectiveTradesTodayAfterReset, 0)}`
        : '',
      result.effectiveConsecutiveLossesReset === true
        ? `  باخت متوالی مؤثر جلسه: ${num(result.effectiveConsecutiveLossesBeforeReset, 0)} ← ${num(result.effectiveConsecutiveLossesAfterReset, 0)}`
        : '',
      Object.keys(epoch).length
        ? `  epoch: ${ltr(epoch.epochId, 80)} | شروع ${timestamp(epoch.startedAt)} | Audit ${epoch.persisted === true && epoch.chainValid === true ? '🟢 ماندگار و معتبر' : '🟠 نیازمند بررسی'}`
        : '',
      Object.keys(result).length
        ? `  تاریخچه خام Broker: ${result.rawBrokerHistoryPreserved === true ? 'حفظ شد' : '⚠️ نامشخص'} | شواهد DD: ${result.drawdownEvidencePreserved === true && result.dailyDrawdownReset === false && result.totalDrawdownReset === false ? 'حفظ شد' : '⚠️ نامشخص'}`
        : '',
      result.hardRiskGatesPreserved === true ? '  گیت‌های سخت حفظ شدند؛ این ریست مجوز یا سفارش اجباری ایجاد نمی‌کند.' : '',
      item.deduplicated === true ? '  درخواست تکراری با action فعال یکی شد.' : ''
    );
  }
  lines.push('', 'ریست فقط سهمیهٔ نرم epoch پژوهشی Demo است؛ تاریخچه و افت خام حساب حذف نمی‌شوند و معامله یا سود را تضمین نمی‌کند.');
  return trimMessage(lines.filter(Boolean).join('\n'));
}

export function formatLearningStatus(value: unknown): string {
  const data = asRecord(value);
  const runtime = asRecord(data.runtime);
  const settings = runtimeSettings(runtime).filter((setting) => setting.group === 'learning');
  const agents = list(asRecord(data.agents).agents).map(asRecord).filter((agent) => (
    ['unified_market_training', 'news_language_training', 'model_feedback'].includes(String(agent.id ?? ''))
  ));
  const actions = list(asRecord(data.actions).items).map(asRecord)
    .filter((action) => ['standard_training', 'news_language_training'].includes(String(action.action)));
  const experience = asRecord(data.experience);
  const reliability = asRecord(experience.reliability);
  const unifiedReliability = asRecord(asRecord(reliability.byStrategy).unified_candidate);
  const lines = [
    '🧠 وضعیت واقعی یادگیری',
    `Settings revision: ${num(runtime.revision, 0)} | حالت: ${faLabel(runtime.configuredMode)}`
  ];
  for (const setting of settings) lines.push(`• ${setting.labelFa}: ${formatRuntimeSettingValue(setting, setting.value)}`);
  if (agents.length) {
    lines.push('', 'ایجنت‌های یادگیری:');
    for (const agent of agents.slice(0, 8)) {
      const presentation = agentPresentation(agent);
      lines.push(`${statusIcon(presentation.visualStatus)} ${text(agent.label, 70)} | ${presentation.stateLabel} | heartbeat ${presentation.heartbeatLabel} | ${text(presentation.phaseLabel, 70)} | ${timestamp(agent.lastHeartbeatAt)}`);
    }
  }
  const active = actions.filter((action) => ['pending', 'running'].includes(String(action.status)));
  lines.push('', `Job فعال/در صف: ${active.length}`);
  lines.push(`Experience دمو: ${num(experience.total, 0)} کل | ${num(experience.trainingReady, 0)} آماده Replay | ${num(experience.pending, 0)} در انتظار بسته‌شدن | ${num(experience.excluded, 0)} مسدود/حذف‌شده`);
  lines.push(`MT5 Demo Unified: ${num(unifiedReliability.closedTrades, 0)} بسته | برد ${pct(unifiedReliability.winRate)} | PF ${num(unifiedReliability.profitFactor)} | PnL ${num(unifiedReliability.totalPnl)} | بلوغ شواهد ${pct(unifiedReliability.sampleMaturity)} | ${text(unifiedReliability.evidenceStatus)}`);
  lines.push('', 'ℹ️ نتیجه هر معامله Unified در ژورنال Demo و ارزیابی قابلیت اتکا ثبت می‌شود. تا حداقل ۱۰۰ معامله وضعیت reviewable نمی‌شود؛ این شواهد Demo تضمین سود Live نیست و وزن مدل بعد از یک معامله به‌صورت آنلاین تغییر نمی‌کند.');
  return trimMessage(lines.join('\n'));
}

export function formatWhyBlocked(value: unknown): string {
  const data = asRecord(value);
  const orders = list(asRecord(data.execution).recentOrders).map(asRecord);
  const blocked = orders.filter((order) => order.status === 'blocked');
  const counts = new Map<string, number>();
  const addReason = (reason: unknown, amount = 1): void => {
    const code = String(reason ?? '').trim();
    if (code) counts.set(code, (counts.get(code) ?? 0) + amount);
  };
  const ensureReason = (reason: unknown): void => {
    const code = String(reason ?? '').trim();
    if (code && !counts.has(code)) counts.set(code, 1);
  };
  for (const order of blocked) for (const reason of list(order.blockReasons)) addReason(reason);
  const risk = asRecord(data.risk);
  if (!counts.size) {
    for (const event of list(risk.recentEvents).map(asRecord)) {
      addReason(event.reason);
    }
  }
  const system = asRecord(data.system);
  const unified = asRecord(data.unified);
  const runtime = asRecord(data.runtime);
  const effective = runtimeSettings(runtime);
  const unifiedDaily = effective.find((setting) => setting.key === 'unifiedCandidateDemoMaxDailyDrawdown');
  const candidateLimits = asRecord(risk.candidateDemoLimits);
  if (system.autoTradeEnabled === false) ensureReason('AUTO_TRADE_DISABLED');
  if (system.tradingMode && String(system.tradingMode).toLowerCase() !== 'demo') ensureReason('DEMO_MODE_REQUIRED');
  if (system.liveTradingEnabled === true) ensureReason('LIVE_MUST_REMAIN_DISABLED');
  if (system.executionReason && system.brokerOrderExecutionEnabled !== true) ensureReason(system.executionReason);
  if (unified.candidateDemoEnvironmentConfigured === false) ensureReason('UNIFIED_CANDIDATE_ENVIRONMENT_NOT_CONFIGURED');
  if (unified.candidateShadowBundle === null) ensureReason('UNIFIED_CANDIDATE_MODEL_MISSING');
  for (const reason of list(unified.candidateDemoBlockReasons)) ensureReason(reason);
  const qualityPassed = unified.candidateDemoQualityQualified === true;
  const rejectedExploration = false;
  if (!qualityPassed) ensureReason('ALL_CANDIDATE_HEADS_MUST_PASS_QUALITY_GATE');
  for (const decision of list(unified.recentDecisions).map(asRecord).slice(0, 12)) {
    for (const reason of list(decision.reasons)) addReason(reason);
    for (const reason of list(asRecord(decision.riskDecision).reasons)) addReason(reason);
  }
  const ranked = [...counts.entries()].sort((left, right) => right[1] - left[1]);
  const lines = [
    '🔍 چرا معامله باز نمی‌شود؟',
    `حالت: ${faLabel(system.tradingMode ?? risk.mode)} | معامله خودکار: ${(system.autoTradeEnabled ?? risk.autoTradeEnabled) === true ? '🟢 فعال' : '🟠 غیرفعال'} | Live: ${system.liveTradingEnabled === true ? '🔴 فعال' : '🟢 خاموش'}`,
    `مسیر Broker: ${system.brokerOrderExecutionEnabled === true ? '🟢 پیکربندی‌شده' : '🟠 مسدود'} | Legacy Fast: ${system.legacyExecutionLocked === true ? 'قفل' : 'باز'}`,
    `کیفیت Unified: ${qualityPassed ? '🟢 قبول' : rejectedExploration ? '🟠 ردشده؛ فقط Shadow' : '🟠 ردشده'} | مجوز rejected exploration: همیشه غیرفعال`,
    `سفارش‌های مسدود در گزارش اخیر: ${blocked.length} از ${orders.length}`,
    `حدهای Unified فعال: معامله/روز ${num(candidateLimits.maxTradesPerDay, 0)} | پوزیشن ${num(candidateLimits.maxOpenPositions, 0)} | باخت متوالی ${num(candidateLimits.maxConsecutiveLosses, 0)} | DD روزانه ${unifiedDaily ? formatRuntimeSettingValue(unifiedDaily, unifiedDaily.value) : pct(candidateLimits.maxDailyDrawdown)}`
  ];
  if (ranked.length) {
    lines.push('', 'دلایل مشاهده‌شده / ساختاری:');
    for (const [reason, count] of ranked.slice(0, 8)) lines.push(`• ${formatReason(reason)}: ${count}`);
  } else lines.push('', 'در سفارش‌های اخیر علت Block ثبت نشده؛ بازار، مدل و سلامت سرویس‌ها را بررسی کن.');
  lines.push('', 'ریست امن Demo تاریخچه بروکر، شواهد DD، پوزیشن باز یا رد کیفیت مدل را پاک نمی‌کند.');
  lines.push('گیت‌های مدل، اسپرد، خبر مهم، تازگی داده و Stop/Take-Profit از تنظیمات قابل دورزدن نیستند.');
  return trimMessage(lines.join('\n'));
}

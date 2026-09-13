import { Input, Telegraf, type Context } from 'telegraf';
import { randomBytes } from 'node:crypto';
import { loadProjectEnvironment } from '@forex-ai/utils';
import { ApiClient } from './api-client';
import { buildLatestDecisionExport } from './decision-export';
import {
  formatAgents,
  formatAlertsStatus,
  formatAppliedSetting,
  formatEconomicEvents,
  formatExecution,
  formatExpertImpact,
  formatExpertWeights,
  formatFastScalp,
  formatHealth,
  formatLearningGrowth,
  formatModelFeedback,
  formatUnifiedModelStatus,
  formatNews,
  formatNewsClusters,
  formatNotification,
  formatOperationalReadiness,
  formatOverview,
  formatPaper,
  formatPositions,
  formatResearch,
  formatRisk,
  formatRlPolicy,
  formatRlQuality,
  formatSignals,
  formatLearningStatus,
  formatRuntimeSettings,
  formatSettingEditor,
  formatSettingIntent,
  formatSettingsAudit,
  formatTrainingActions,
  formatTrainingConfirmation,
  formatDecisionJournal,
  formatDemoResetConfirmation,
  formatDemoResetStatus,
  formatTradeLearning,
  formatWhyBlocked,
  trimMessage
} from './formatters';
import {
  alertsMenu,
  decisionReportMenu,
  demoResetConfirmationMenu,
  demoResetStatusMenu,
  expertObservabilityMenu,
  helpText,
  languageProgressChartMenu,
  learningFeatureChartMenu,
  mainMenu,
  modelsMenu,
  newsMenu,
  notificationMenu,
  operationalChartMenu,
  operationalReportMenu,
  paperChartMenu,
  paperReportMenu,
  pagedReportMenu,
  persistentMenu,
  quickActions,
  reportMenu,
  settingConfirmationMenu,
  settingEditorMenu,
  settingsCategoryMenu,
  settingsMenu,
  trainingProgressChartMenu,
  trainingConfirmationMenu,
  trainingControlMenu,
  tradeLearningReportMenu,
  tradingMenu,
  type InlineMenu
} from './menu';
import { paginatePayload } from './pagination';
import { buildPaperChart, type PaperChartKind } from './paper-charts';
import { buildOperationalChart, type OperationalPayload } from './operational-observability';
import { buildTrainingProgressChart } from './training-progress-chart';
import { buildLanguageProgressChart } from './language-progress-chart';
import { buildLearningFeatureChart } from './learning-feature-chart';
import { dispatchChartCallback } from './chart-callback';
import {
  TradeChannelPublisher,
  formatTradeChannelIdentity,
  isTradeChannelIdCommand,
  parseTradeChannelPublisherConfig,
  tradeChannelMultipartTelegramOptions
} from './trade-channel-publisher';
import { TradeChannelPollTelemetry } from './trade-channel-telemetry';
import {
  PrivateDailyReportPublisher,
  parsePrivateDailyReportConfig
} from './private-daily-report-publisher';
import {
  actionByCode,
  actionLabels,
  adjustedSettingValue,
  findRuntimeSetting,
  isSafeSettingKey,
  runtimeSettingVisibleForState,
  type AdjustmentCode,
  type ControlAction,
  type ControlActionCode,
  type RuntimeSettingGroup,
  type RuntimeSettingsSnapshot,
  type SettingsUiState,
  type SettingIntent
} from './settings-control';

type Notification = {
  kind: 'news' | 'news_cluster' | 'signal' | 'paper_trade' | 'risk_event' | 'economic_event' | 'operational_event';
  id: string;
  payload: unknown;
};
type NotificationResponse = { alertsPaused: boolean; items: Notification[] };
type TelegramHeartbeatStatus = 'offline' | 'running' | 'waiting' | 'error' | 'disabled';
type ReportKey = 'overview' | 'ops' | 'execution' | 'fast' | 'paper' | 'decisions' | 'tradelearn' | 'positions' | 'risk' | 'models' | 'expertweights' | 'expertimpact' | 'rlquality' | 'feedback' | 'rl' | 'health' | 'research' | 'growth' | 'help';
type PageKind = 'signals' | 'news' | 'clusters' | 'events' | 'agents';
type PendingTrainingAction = { action: ControlAction; chatId: string; userId: string; expiresAt: number };

const settingsGroupByCode: Record<string, RuntimeSettingGroup> = {
  risk: 'risk', uni: 'unified_demo', fast: 'fast_demo', rl: 'rl_demo', learn: 'learning'
};

loadProjectEnvironment();

const token = process.env.TELEGRAM_BOT_TOKEN;
const adminId = process.env.TELEGRAM_ADMIN_CHAT_ID;
const alertsEnabled = process.env.TELEGRAM_ALERTS_ENABLED !== 'false';
const newsAlertsEnabled = process.env.TELEGRAM_NEWS_ALERTS_ENABLED !== 'false';
const pollSeconds = Math.max(30, Number.parseInt(process.env.TELEGRAM_ALERT_POLL_INTERVAL_SECONDS ?? '60', 10) || 60);
const baseApiUrl = process.env.API_URL ?? 'http://localhost:4000';
const internalSecret = process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const api = new ApiClient(baseApiUrl, internalSecret);
const heartbeatApiUrl = `${baseApiUrl.replace(/\/$/, '')}/v1/agents/heartbeat`;
const heartbeatSeconds = Math.min(60, Math.max(5, Number.parseInt(process.env.TELEGRAM_AGENT_HEARTBEAT_INTERVAL_SECONDS ?? '10', 10) || 10));
const tradeChannelConfig = parseTradeChannelPublisherConfig(process.env);
const privateDailyReportConfig = parsePrivateDailyReportConfig(process.env);
const tradeChannelTelemetry = new TradeChannelPollTelemetry();

let heartbeatTimer: NodeJS.Timeout | undefined;
let heartbeatInFlight = false;
let telegramReady = false;

function telegramRuntimeMetrics(): Record<string, string | number | boolean> {
  return {
    alertsEnabled,
    newsAlertsEnabled,
    pollIntervalSeconds: pollSeconds,
    tradeChannelEnabled: tradeChannelConfig.enabled,
    tradeChannelSourceCount: tradeChannelConfig.sources.length,
    tradeChannelSources: tradeChannelConfig.sources.join(',') || 'none',
    tradeChannelPollIntervalSeconds: tradeChannelConfig.pollIntervalMs / 1_000,
    ...tradeChannelTelemetry.metrics(),
    privateDailyReportEnabled: privateDailyReportConfig.enabled,
    privateDailyReportPollIntervalSeconds: privateDailyReportConfig.pollIntervalMs / 1_000,
    privateDailyReportBrokerGraceMinutes: privateDailyReportConfig.brokerMidnightGraceMs / 60_000
  };
}

async function postHeartbeat(
  status: TelegramHeartbeatStatus,
  phase: string,
  detail: string,
  metrics?: Record<string, string | number | boolean>
): Promise<void> {
  if (heartbeatInFlight) return;
  heartbeatInFlight = true;
  try {
    await fetch(heartbeatApiUrl, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-internal-secret': internalSecret },
      body: JSON.stringify({ agentId: 'telegram_reporter', status, phase, detail, metrics, pid: process.pid }),
      signal: AbortSignal.timeout(4_000)
    });
  } catch {
    // Heartbeat is best-effort and must never interrupt Telegram polling.
  } finally {
    heartbeatInFlight = false;
  }
}

function startHeartbeat(): void {
  if (heartbeatTimer) return;
  void postHeartbeat(
    'waiting',
    'starting',
    'بات تلگرام در حال راه‌اندازی است',
    telegramRuntimeMetrics()
  );
  heartbeatTimer = setInterval(() => {
    void postHeartbeat(
      telegramReady ? 'running' : 'waiting',
      telegramReady ? 'polling' : 'connecting',
      telegramReady ? 'بات آماده دریافت فرمان و ارسال گزارش است' : 'بات در حال اتصال به Telegram است',
      telegramRuntimeMetrics()
    );
  }, heartbeatSeconds * 1000);
  heartbeatTimer.unref?.();
}

async function stopHeartbeat(reason: string): Promise<void> {
  if (heartbeatTimer) clearInterval(heartbeatTimer);
  heartbeatTimer = undefined;
  await postHeartbeat('offline', 'shutdown', `بات تلگرام متوقف شد: ${reason}`);
}

if (!token) {
  void postHeartbeat('disabled', 'configuration', 'TELEGRAM_BOT_TOKEN در .env تنظیم نشده است');
  console.info(JSON.stringify({ service: 'telegram-bot', event: 'disabled', reason: 'TELEGRAM_BOT_TOKEN_MISSING' }));
  process.exit(0);
}

const bot = new Telegraf(token);
const pendingControlActions = new Map<string, PendingTrainingAction>();

function telegramActor(context: Context): string {
  return `telegram:${String(context.from?.id ?? 'unknown')}`;
}

function createControlNonce(context: Context, action: ControlAction): { nonce: string; expiresAt: number } {
  const now = Date.now();
  const chatId = String(context.chat?.id ?? '');
  const userId = String(context.from?.id ?? '');
  for (const [nonce, pending] of pendingControlActions) {
    if (pending.expiresAt <= now || (pending.chatId === chatId && pending.userId === userId && pending.action === action)) pendingControlActions.delete(nonce);
  }
  const nonce = randomBytes(8).toString('hex');
  const expiresAt = now + 2 * 60_000;
  pendingControlActions.set(nonce, {
    action,
    chatId,
    userId,
    expiresAt
  });
  return { nonce, expiresAt };
}

function hasCallback(context: Context): boolean {
  return Boolean(context.callbackQuery);
}

async function callbackNotice(context: Context, message: string, showAlert = false): Promise<void> {
  if (!hasCallback(context)) return;
  await context.answerCbQuery(message, { show_alert: showAlert }).catch(() => undefined);
}

async function isAllowed(context: Context): Promise<boolean> {
  const chatId = context.chat?.id;
  const userId = context.from?.id;
  const isPrivate = context.chat?.type === 'private';

  if (!adminId) {
    const message = chatId
      ? `ابتدا TELEGRAM_ADMIN_CHAT_ID را در فایل .env روی این مقدار بگذار و بات را ری‌استارت کن:\n${chatId}`
      : 'شناسه مدیر تلگرام در تنظیمات ثبت نشده است.';
    if (hasCallback(context)) await callbackNotice(context, message, true);
    else await context.reply(message);
    return false;
  }

  if (!isPrivate || String(chatId) !== adminId || String(userId) !== adminId) {
    const message = 'این پنل فقط در گفت‌وگوی خصوصی مدیر تعریف‌شده قابل استفاده است.';
    if (hasCallback(context)) await callbackNotice(context, message, true);
    else await context.reply(message);
    return false;
  }
  return true;
}

function controlCenterText(): string {
  return [
    '🤖 مرکز کنترل Unified Forex Trader',
    '',
    'نوار ۹ دکمه‌ای پایین چت ثابت می‌ماند و فقط مسیر اجرایی مدل Unified را کنترل و گزارش می‌کند.',
    `🔔 اعلان خودکار: ${alertsEnabled ? 'فعال' : 'غیرفعال از تنظیمات'} | خبر: ${newsAlertsEnabled ? 'فعال' : 'غیرفعال'}`,
    `🕒 بازه بررسی اعلان‌ها: هر ${pollSeconds} ثانیه`,
    '',
    'Fast، RL و کنترل‌های قدیمی/بی‌اثر از این پنل حذف شده‌اند تا وضعیت و تنظیمات مسیر فعال با هم قاطی نشوند.',
    'هر تغییر با پیش‌نمایش، تأیید دومرحله‌ای و ثبت Audit انجام می‌شود؛ Live و اطلاعات حساب از تلگرام قابل تغییر نیستند.'
  ].join('\n');
}

const navigationViews: Record<'home' | 'trading' | 'news' | 'models' | 'alerts', { text: () => string; menu: () => InlineMenu }> = {
  home: { text: controlCenterText, menu: mainMenu },
  trading: {
    text: () => '💼 معاملات Unified روی MT5 Demo\n\nسفارش‌ها، پوزیشن‌ها، تصمیم‌های Buy/Sell/No-trade و گیت‌های ریسک مسیر فعال را از اینجا ببین.',
    menu: tradingMenu
  },
  news: {
    text: () => '📰 خبر و فاندامنتال\n\nخبرهای فارسی، تحلیل اثر بازار، ترکیب چند خبر، تقویم اقتصادی و وضعیت دیتاست پژوهشی در این بخش است.',
    menu: newsMenu
  },
  models: {
    text: () => '🧠 مدل اصلی Unified\n\nBundle چندافقی، پیشرفت آزمون، تصمیم‌ها و آموزش مسیر فعال را بررسی کن.',
    menu: modelsMenu
  },
  alerts: {
    text: () => '🔔 مرکز اعلان‌ها\n\nوضعیت ارسال خودکار را ببین یا فقط ارسال پیام‌ها را موقتاً متوقف کن. این کلیدها روی معامله و Risk Engine اثری ندارند.',
    menu: alertsMenu
  }
};

function safeError(error: unknown): string {
  if (error instanceof Error && (error.name === 'TimeoutError' || error.name === 'AbortError')) return 'زمان پاسخ API تمام شد؛ چند ثانیه بعد دوباره تلاش کن.';
  if (error instanceof Error && error.message) return error.message.slice(0, 240);
  return 'UNKNOWN_ERROR';
}

const tradeChannelPublisher = new TradeChannelPublisher(tradeChannelConfig, {
  loadPending: (path) => api.getInternal(path),
  acknowledge: (path, payload) => api.postInternal(path, payload),
  sendPhoto: (request) => bot.telegram.sendPhoto(
    request.channelId,
    Input.fromBuffer(request.png, request.filename),
    // Telegraf's type models the JSON request shape, while Buffer uploads use
    // multipart and require this object field to be pre-serialized.
    tradeChannelMultipartTelegramOptions(request) as never
  ),
  deleteMessage: (channelId, messageId) => bot.telegram.deleteMessage(channelId, messageId),
  reportError: (event, error, metadata) => {
    console.error(JSON.stringify({
      service: 'telegram-bot',
      event,
      error: safeError(error),
      ...metadata
    }));
  }
});

const privateDailyReportPublisher = new PrivateDailyReportPublisher(privateDailyReportConfig, {
  loadPending: (path) => api.getInternal(path),
  acknowledge: (path, payload) => api.postInternal(path, payload),
  sendPhoto: (request) => bot.telegram.sendPhoto(
    request.adminChatId,
    Input.fromBuffer(request.png, request.filename),
    { caption: request.caption }
  ),
  sendText: (request) => bot.telegram.sendMessage(request.adminChatId, request.text),
  reportError: (event, error, metadata) => {
    console.error(JSON.stringify({
      service: 'telegram-bot',
      event,
      error: safeError(error),
      ...metadata
    }));
  }
});

function messageWasNotModified(error: unknown): boolean {
  return error instanceof Error && error.message.toLowerCase().includes('message is not modified');
}

async function render(context: Context, value: string, menu: InlineMenu): Promise<void> {
  const message = trimMessage(value);
  if (hasCallback(context)) {
    try {
      await context.editMessageText(message, menu);
      return;
    } catch (error) {
      if (messageWasNotModified(error)) return;
    }
  }
  await context.reply(message, menu);
}

let controlPanelMessageId: number | undefined;

async function sendPinnedControlPanel(context: Context): Promise<void> {
  if (!await isAllowed(context)) return;
  const chatId = context.chat?.id;
  if (!chatId) return;

  if (controlPanelMessageId) {
    try {
      await context.telegram.editMessageText(chatId, controlPanelMessageId, undefined, controlCenterText(), mainMenu());
      await context.telegram.pinChatMessage(chatId, controlPanelMessageId, { disable_notification: true }).catch(() => undefined);
      await context.reply('⌨️ نوار دسترسی سریع پایین چت فعال است.', persistentMenu());
      return;
    } catch {
      controlPanelMessageId = undefined;
    }
  }

  const sent = await context.reply(controlCenterText(), mainMenu());
  controlPanelMessageId = sent.message_id;
  await context.telegram.pinChatMessage(chatId, sent.message_id, { disable_notification: true }).catch(() => undefined);
  await context.reply('⌨️ نوار دسترسی سریع پایین چت فعال شد.', persistentMenu());
}

async function renderNavigation(context: Context, view: keyof typeof navigationViews): Promise<void> {
  const target = navigationViews[view];
  await render(context, target.text(), target.menu());
}

const reportDefinitions: Record<Exclude<ReportKey, 'positions' | 'ops' | 'help'>, {
  path: string;
  internal?: boolean;
  formatter: (value: unknown) => string;
  back: string;
}> = {
  overview: { path: '/reports/overview', formatter: formatOverview, back: 'nav:home' },
  execution: { path: '/execution/status', formatter: formatExecution, back: 'nav:trading' },
  fast: { path: '/models/fast-scalp/status', formatter: formatFastScalp, back: 'nav:models' },
  paper: { path: '/reports/paper', formatter: formatPaper, back: 'nav:trading' },
  decisions: { path: '/reports/decisions?limit=6', formatter: formatDecisionJournal, back: 'nav:trading' },
  tradelearn: { path: '/reports/decision-learning', formatter: formatTradeLearning, back: 'nav:trading' },
  risk: { path: '/reports/risk', formatter: formatRisk, back: 'nav:trading' },
  models: { path: '/models/unified-market/status', formatter: formatUnifiedModelStatus, back: 'nav:models' },
  expertweights: { path: '/models/unified-market/analytics?limit=60', formatter: formatExpertWeights, back: 'nav:models' },
  expertimpact: { path: '/models/unified-market/analytics?limit=60', formatter: formatExpertImpact, back: 'nav:models' },
  rlquality: { path: '/models/recent?compact=true&limit=24', formatter: formatRlQuality, back: 'nav:models' },
  growth: { path: '/models/unified-market/progress?limit=60', formatter: formatLearningGrowth, back: 'nav:models' },
  feedback: { path: '/models/feedback', formatter: formatModelFeedback, back: 'nav:models' },
  rl: { path: '/models/status', formatter: formatRlPolicy, back: 'nav:models' },
  health: { path: '/health', formatter: formatHealth, back: 'nav:home' },
  research: { path: '/research/status', formatter: formatResearch, back: 'nav:news' }
};

async function loadOperationalPayload(): Promise<OperationalPayload> {
  const results = await Promise.allSettled([
    api.get('/system/status'),
    api.get('/research/status'),
    api.get('/models/unified-market/status'),
    api.get('/reports/risk'),
    api.get('/models/feedback'),
    api.get('/agents/status')
  ]);
  if (results.every((result) => result.status === 'rejected')) throw new Error('ALL_OPERATIONAL_SOURCES_UNAVAILABLE');
  const value = (index: number): unknown => {
    const result = results[index];
    return result?.status === 'fulfilled' ? result.value : null;
  };
  return {
    generatedAt: new Date().toISOString(),
    system: value(0),
    research: value(1),
    unified: value(2),
    risk: value(3),
    feedback: value(4),
    agents: value(5)
  };
}

async function renderReport(context: Context, key: ReportKey): Promise<void> {
  if (key === 'help') {
    await render(context, helpText, reportMenu('r:help', 'nav:home'));
    return;
  }
  if (key === 'positions') {
    try {
      const value = await api.get('/reports/paper');
      await render(context, formatPositions(value), reportMenu('r:positions', 'nav:trading'));
    } catch (error) {
      await render(context, `❌ خطا در دریافت پوزیشن‌های پیپر\n${safeError(error)}`, reportMenu('r:positions', 'nav:trading'));
    }
    return;
  }
  if (key === 'ops') {
    try {
      await render(context, formatOperationalReadiness(await loadOperationalPayload()), operationalReportMenu());
    } catch (error) {
      await render(context, `❌ خطا در دریافت snapshot عملیاتی\n${safeError(error)}`, operationalReportMenu());
    }
    return;
  }

  const definition = reportDefinitions[key];
  try {
    const value = definition.internal ? await api.getInternal(definition.path) : await api.get(definition.path);
    await render(
      context,
      definition.formatter(value),
      key === 'paper'
        ? paperReportMenu()
        : key === 'decisions'
          ? decisionReportMenu()
          : key === 'tradelearn'
            ? tradeLearningReportMenu()
            : key === 'expertweights' || key === 'expertimpact' || key === 'rlquality'
              ? expertObservabilityMenu(key)
            : reportMenu(`r:${key}`, definition.back)
    );
  } catch (error) {
    await render(
      context,
      `❌ خطا در دریافت گزارش\n${safeError(error)}`,
      key === 'paper'
        ? paperReportMenu()
        : key === 'decisions'
          ? decisionReportMenu()
          : key === 'tradelearn'
            ? tradeLearningReportMenu()
            : key === 'expertweights' || key === 'expertimpact' || key === 'rlquality'
              ? expertObservabilityMenu(key)
            : reportMenu(`r:${key}`, definition.back)
    );
  }
}

async function exportLatestDecisionJson(context: Context): Promise<void> {
  try {
    const result = buildLatestDecisionExport(await api.get('/reports/decisions?limit=1'));
    if (!result.available) {
      await render(context, 'ℹ️ هنوز تصمیمی برای تهیه خروجی JSON ثبت نشده است.', decisionReportMenu());
      return;
    }
    await context.replyWithDocument(
      Input.fromBuffer(Buffer.from(result.json, 'utf8'), result.filename),
      {
        caption: '📄 خروجی UTF-8 آخرین تصمیم مدل؛ فقط snapshot تصمیم و metadata غیرمحرمانه.',
        ...decisionReportMenu()
      }
    );
  } catch (error) {
    await render(
      context,
      `❌ خطا در دریافت یا ساخت خروجی آخرین تصمیم\n${safeError(error)}`,
      decisionReportMenu()
    );
  }
}

async function renderOperationalChart(context: Context): Promise<void> {
  try {
    const chart = buildOperationalChart(await loadOperationalPayload());
    const file = Input.fromBuffer(Buffer.from(chart.svg, 'utf8'), chart.filename);
    await context.replyWithDocument(file, {
      caption: chart.caption,
      ...operationalChartMenu()
    });
  } catch (error) {
    await render(context, `❌ خطا در ساخت نمودار آمادگی\n${safeError(error)}`, operationalChartMenu());
  }
}

async function renderTrainingProgressChart(context: Context): Promise<void> {
  try {
    const value = await api.get('/models/unified-market/progress?limit=24');
    const result = buildTrainingProgressChart(value);
    if (!result.ok) {
      await render(context, result.message, trainingProgressChartMenu());
      return;
    }
    const file = Input.fromBuffer(Buffer.from(result.chart.svg, 'utf8'), result.chart.filename);
    await context.replyWithDocument(file, {
      caption: result.chart.caption,
      ...trainingProgressChartMenu()
    });
  } catch (error) {
    await render(
      context,
      `❌ خطا در ساخت نمودار پیشرفت آموزش\n${safeError(error)}`,
      trainingProgressChartMenu()
    );
  }
}

async function renderLanguageProgressChart(context: Context): Promise<void> {
  try {
    const value = await api.get('/reports/language-learning?limit=24');
    const result = buildLanguageProgressChart(value);
    if (!result.ok) {
      await render(context, result.message, languageProgressChartMenu());
      return;
    }
    await context.replyWithDocument(
      Input.fromBuffer(Buffer.from(result.chart.svg, 'utf8'), result.chart.filename),
      { caption: result.chart.caption, ...languageProgressChartMenu() }
    );
  } catch (error) {
    await render(context, `❌ خطا در ساخت نمودار مدل زبان\n${safeError(error)}`, languageProgressChartMenu());
  }
}

async function renderLearningFeatureChart(context: Context): Promise<void> {
  try {
    const result = buildLearningFeatureChart(await api.get('/reports/decision-learning'));
    if (!result.ok) {
      await render(context, result.message, learningFeatureChartMenu());
      return;
    }
    await context.replyWithDocument(
      Input.fromBuffer(Buffer.from(result.chart.svg, 'utf8'), result.chart.filename),
      { caption: result.chart.caption, ...learningFeatureChartMenu() }
    );
  } catch (error) {
    await render(
      context,
      `❌ خطا در ساخت نمودار یادگیری ویژگی‌ها\n${safeError(error)}`,
      learningFeatureChartMenu()
    );
  }
}

async function renderPaperChart(context: Context, kind: PaperChartKind): Promise<void> {
  try {
    const value = kind === 'risk' || kind === 'exit'
      ? await Promise.all([
          api.get('/execution/status'),
          api.get('/reports/decision-learning')
        ]).then(([execution, learning]) => ({ execution, learning }))
      : await api.get('/reports/paper');
    const result = buildPaperChart(kind, value);
    if (!result.ok) {
      await render(context, result.message, paperChartMenu(kind));
      return;
    }

    const file = Input.fromBuffer(Buffer.from(result.chart.svg, 'utf8'), result.chart.filename);
    await context.replyWithDocument(file, {
      caption: result.chart.caption,
      ...paperChartMenu(kind)
    });
  } catch (error) {
    await render(
      context,
      `❌ خطا در ساخت یا ارسال نمودار پیپر\n${safeError(error)}`,
      paperChartMenu(kind)
    );
  }
}

const pageDefinitions: Record<PageKind, {
  path: string;
  collectionKey: string;
  pageSize: number;
  formatter: (value: unknown) => string;
  back: string;
}> = {
  signals: { path: '/reports/signals?limit=30', collectionKey: 'signals', pageSize: 7, formatter: formatSignals, back: 'nav:trading' },
  news: { path: '/reports/news?limit=30', collectionKey: 'news', pageSize: 2, formatter: formatNews, back: 'nav:news' },
  clusters: { path: '/reports/news-clusters?limit=30', collectionKey: 'clusters', pageSize: 3, formatter: formatNewsClusters, back: 'nav:news' },
  events: { path: '/reports/economic-events?limit=30', collectionKey: 'events', pageSize: 7, formatter: formatEconomicEvents, back: 'nav:news' },
  agents: { path: '/agents/status', collectionKey: 'agents', pageSize: 4, formatter: formatAgents, back: 'nav:models' }
};

async function renderPagedReport(context: Context, kind: PageKind, requestedPage: number): Promise<void> {
  const definition = pageDefinitions[kind];
  try {
    const raw = await api.get(definition.path);
    const page = paginatePayload(raw, definition.collectionKey, requestedPage, definition.pageSize);
    const body = `${definition.formatter(page.value)}\n\nصفحه ${page.page + 1} از ${page.pages} — مجموع ${page.total} مورد`;
    await render(context, body, pagedReportMenu(kind, page.page, page.pages, definition.back));
  } catch (error) {
    await render(context, `❌ خطا در دریافت گزارش\n${safeError(error)}`, pagedReportMenu(kind, 0, 1, definition.back));
  }
}

async function renderAlertsStatus(context: Context): Promise<void> {
  try {
    await render(context, formatAlertsStatus(await api.getInternal('/reports/alerts/status')), alertsMenu());
  } catch (error) {
    await render(context, `❌ خطا در دریافت وضعیت اعلان‌ها\n${safeError(error)}`, alertsMenu());
  }
}

async function changeAlerts(context: Context, paused: boolean): Promise<void> {
  try {
    const result = await api.postInternal(paused ? '/reports/alerts/pause' : '/reports/alerts/resume');
    await render(context, formatAlertsStatus(result), alertsMenu());
  } catch (error) {
    await render(context, `❌ خطا در تغییر وضعیت اعلان‌ها\n${safeError(error)}`, alertsMenu());
  }
}

type SettingsView = {
  runtime: RuntimeSettingsSnapshot;
  system: Record<string, unknown>;
  risk: Record<string, unknown>;
  unified: Record<string, unknown>;
  uiState: SettingsUiState;
};

function buildSettingsUiState(system: Record<string, unknown>, unified: Record<string, unknown>): SettingsUiState {
  return {
    legacyExecutionLocked: system.legacyExecutionLocked === true,
    candidateDemoOrderExecutionConfigured: system.candidateDemoOrderExecutionConfigured === true,
    candidateDemoEnvironmentConfigured: unified.candidateDemoEnvironmentConfigured === true
  };
}

async function loadSettingsView(): Promise<SettingsView> {
  const [runtime, system, risk, unified] = await Promise.all([
    api.get<RuntimeSettingsSnapshot>('/settings/runtime'),
    api.get<Record<string, unknown>>('/system/status'),
    api.get<Record<string, unknown>>('/reports/risk'),
    api.get<Record<string, unknown>>('/models/unified-market/status')
  ]);
  return { runtime, system, risk, unified, uiState: buildSettingsUiState(system, unified) };
}

const failSafeSettingsMenu = (): InlineMenu => settingsMenu({ legacyExecutionLocked: true });

async function renderSettingsHome(context: Context): Promise<void> {
  try {
    const view = await loadSettingsView();
    await render(
      context,
      formatRuntimeSettings(view.runtime, undefined, view),
      settingsMenu(view.uiState)
    );
  } catch (error) {
    await render(context, `❌ خطا در دریافت تنظیمات مؤثر\n${safeError(error)}`, failSafeSettingsMenu());
  }
}

async function renderSettingsCategory(context: Context, group: RuntimeSettingGroup): Promise<void> {
  try {
    const view = await loadSettingsView();
    await render(
      context,
      formatRuntimeSettings(view.runtime, group, view),
      settingsCategoryMenu(view.runtime, group, view.uiState)
    );
  } catch (error) {
    await render(context, `❌ خطا در دریافت گروه تنظیمات\n${safeError(error)}`, failSafeSettingsMenu());
  }
}

async function renderSettingControl(context: Context, key: string): Promise<void> {
  if (!isSafeSettingKey(key)) {
    await render(context, '❌ کلید تنظیم معتبر نیست.', failSafeSettingsMenu());
    return;
  }
  try {
    const view = await loadSettingsView();
    const setting = findRuntimeSetting(view.runtime, key);
    if (!setting || !runtimeSettingVisibleForState(setting, view.uiState)) throw new Error('SETTING_NOT_EFFECTIVE_ON_ACTIVE_LANE');
    await render(context, formatSettingEditor(setting), settingEditorMenu(setting));
  } catch (error) {
    await render(context, `❌ خطا در دریافت تنظیم\n${safeError(error)}`, failSafeSettingsMenu());
  }
}

async function prepareSettingIntent(context: Context, key: string, adjustment: AdjustmentCode): Promise<void> {
  if (!isSafeSettingKey(key)) {
    await render(context, '❌ کلید تنظیم معتبر نیست.', failSafeSettingsMenu());
    return;
  }
  try {
    const view = await loadSettingsView();
    const setting = findRuntimeSetting(view.runtime, key);
    if (!setting || !runtimeSettingVisibleForState(setting, view.uiState)) throw new Error('SETTING_NOT_EFFECTIVE_ON_ACTIVE_LANE');
    const proposedValue = adjustedSettingValue(setting, adjustment);
    if (proposedValue === null) {
      await render(context, `${formatSettingEditor(setting)}\n\nاین مقدار در مرز مجاز است و بیشتر تغییر نمی‌کند.`, settingEditorMenu(setting));
      return;
    }
    const intent = await api.postInternal<SettingIntent>('/settings/intents', {
      key: setting.key,
      proposedValue,
      actor: telegramActor(context),
      channel: 'telegram',
      reason: `Telegram bounded adjustment ${adjustment}`
    });
    await render(context, formatSettingIntent(intent), settingConfirmationMenu(intent.intentId));
  } catch (error) {
    await render(context, `❌ ساخت پیش‌نمایش تغییر ناموفق بود\n${safeError(error)}`, failSafeSettingsMenu());
  }
}

async function confirmSettingIntent(context: Context, intentId: string): Promise<void> {
  try {
    const result = await api.postInternal(`/settings/intents/${encodeURIComponent(intentId)}/confirm`);
    await render(context, formatAppliedSetting(result), failSafeSettingsMenu());
  } catch (error) {
    await render(context, `❌ تنظیم اعمال نشد\n${safeError(error)}\n\nممکن است درخواست منقضی یا Revision عوض شده باشد؛ مقدار را دوباره بررسی کن.`, failSafeSettingsMenu());
  }
}

async function cancelSettingIntent(context: Context, intentId: string): Promise<void> {
  try {
    await api.postInternal(`/settings/intents/${encodeURIComponent(intentId)}/cancel`);
    await render(context, '❌ تغییر لغو شد و هیچ مقداری اعمال نشد.', failSafeSettingsMenu());
  } catch (error) {
    await render(context, `❌ لغو درخواست ناموفق بود\n${safeError(error)}`, failSafeSettingsMenu());
  }
}

async function renderSettingsAudit(context: Context): Promise<void> {
  try {
    const value = await api.getInternal('/settings/audit?limit=12');
    await render(context, formatSettingsAudit(value), reportMenu('cfg:audit', 'nav:settings'));
  } catch (error) {
    await render(context, `❌ خطا در دریافت Audit\n${safeError(error)}`, reportMenu('cfg:audit', 'nav:settings'));
  }
}

async function renderWhyBlocked(context: Context): Promise<void> {
  try {
    const [execution, risk, runtime, system, unified] = await Promise.all([
      api.get('/execution/status'),
      api.get('/reports/risk'),
      api.get<RuntimeSettingsSnapshot>('/settings/runtime'),
      api.get('/system/status'),
      api.get('/models/unified-market/status')
    ]);
    await render(context, formatWhyBlocked({ execution, risk, runtime, system, unified }), reportMenu('cfg:why', 'nav:settings'));
  } catch (error) {
    await render(context, `❌ خطا در تشخیص علت Block\n${safeError(error)}`, reportMenu('cfg:why', 'nav:settings'));
  }
}

async function renderLearningControl(context: Context): Promise<void> {
  try {
    const [runtime, actions, agents, experience] = await Promise.all([
      api.get<RuntimeSettingsSnapshot>('/settings/runtime'),
      api.get('/settings/actions?limit=10'),
      api.get('/agents/status'),
      api.get('/experiences/demo/status')
    ]);
    await render(context, formatLearningStatus({ runtime, actions, agents, experience }), trainingControlMenu());
  } catch (error) {
    await render(context, `❌ خطا در دریافت وضعیت یادگیری\n${safeError(error)}`, trainingControlMenu());
  }
}

async function renderTrainingActions(context: Context): Promise<void> {
  try {
    const value = await api.get('/settings/actions?limit=10');
    await render(context, formatTrainingActions(value), trainingControlMenu());
  } catch (error) {
    await render(context, `❌ خطا در دریافت صف آموزش\n${safeError(error)}`, trainingControlMenu());
  }
}

async function previewTrainingAction(context: Context, action: ControlAction): Promise<void> {
  const pending = createControlNonce(context, action);
  await render(context, formatTrainingConfirmation(action, pending.expiresAt), trainingConfirmationMenu(pending.nonce));
}

async function submitTrainingAction(context: Context, nonce: string): Promise<void> {
  const pending = pendingControlActions.get(nonce);
  pendingControlActions.delete(nonce);
  const matchesActor = pending
    && pending.expiresAt > Date.now()
    && pending.chatId === String(context.chat?.id ?? '')
    && pending.userId === String(context.from?.id ?? '')
    && pending.action !== 'demo_session_reset';
  if (!pending || !matchesActor) {
    await render(context, '⌛ تأیید آموزش منقضی یا نامعتبر است؛ دوباره درخواست را بساز.', trainingControlMenu());
    return;
  }
  try {
    const result = await api.postInternal('/settings/actions', {
      action: pending.action,
      actor: telegramActor(context),
      channel: 'telegram',
      reason: 'Manual training requested after Telegram confirmation'
    });
    await render(context, `✅ ${actionLabels[pending.action]} در صف کم‌حافظه ثبت شد.\n\n${formatTrainingActions({ items: [result] })}`, trainingControlMenu());
  } catch (error) {
    await render(context, `❌ ثبت درخواست آموزش ناموفق بود\n${safeError(error)}`, trainingControlMenu());
  }
}

async function cancelTrainingAction(context: Context, nonce: string): Promise<void> {
  const pending = pendingControlActions.get(nonce);
  if (pending && pending.chatId === String(context.chat?.id ?? '') && pending.userId === String(context.from?.id ?? '')) pendingControlActions.delete(nonce);
  await render(context, '❌ درخواست اجرای دستی لغو شد.', trainingControlMenu());
}

async function previewDemoReset(context: Context): Promise<void> {
  try {
    const [system, execution] = await Promise.all([
      api.get<Record<string, unknown>>('/system/status'),
      api.get<Record<string, unknown>>('/execution/status')
    ]);
    const openPositions = Array.isArray(execution.openPositions) ? execution.openPositions.length : 0;
    const demoOnly = String(system.tradingMode ?? '').toLowerCase() === 'demo'
      && system.liveTradingEnabled !== true;
    if (!demoOnly || openPositions > 0) {
      await render(
        context,
        formatDemoResetConfirmation({ system, execution }, Date.now() + 2 * 60_000),
        demoResetStatusMenu()
      );
      return;
    }
    const pending = createControlNonce(context, 'demo_session_reset');
    await render(
      context,
      formatDemoResetConfirmation({ system, execution }, pending.expiresAt),
      demoResetConfirmationMenu(pending.nonce)
    );
  } catch (error) {
    await render(context, `❌ پیش‌بررسی ریست Demo ناموفق بود\n${safeError(error)}`, demoResetStatusMenu());
  }
}

async function submitDemoReset(context: Context, nonce: string): Promise<void> {
  const pending = pendingControlActions.get(nonce);
  pendingControlActions.delete(nonce);
  const matchesActor = pending
    && pending.action === 'demo_session_reset'
    && pending.expiresAt > Date.now()
    && pending.chatId === String(context.chat?.id ?? '')
    && pending.userId === String(context.from?.id ?? '');
  if (!pending || !matchesActor) {
    await render(context, '⌛ تأیید ریست Demo منقضی یا نامعتبر است؛ دوباره پیش‌نمایش را باز کن.', demoResetStatusMenu());
    return;
  }
  try {
    const result = await api.postInternal('/settings/actions', {
      action: 'demo_session_reset',
      actor: telegramActor(context),
      channel: 'telegram',
      reason: 'Safe Demo session reset requested after Telegram two-step confirmation'
    });
    await render(context, formatDemoResetStatus({ items: [result] }), demoResetStatusMenu());
  } catch (error) {
    await render(context, `❌ ثبت ریست Demo ناموفق بود\n${safeError(error)}\n\nپوزیشن باز، حساب غیر Demo یا Live فعال باعث fail-closed می‌شود.`, demoResetStatusMenu());
  }
}

async function cancelDemoReset(context: Context, nonce: string): Promise<void> {
  const pending = pendingControlActions.get(nonce);
  if (pending?.action === 'demo_session_reset'
    && pending.chatId === String(context.chat?.id ?? '')
    && pending.userId === String(context.from?.id ?? '')) {
    pendingControlActions.delete(nonce);
  }
  await render(context, '❌ ریست Demo لغو شد؛ هیچ actionی ثبت نشد.', demoResetStatusMenu());
}

async function renderDemoResetStatus(context: Context): Promise<void> {
  try {
    const value = await api.get('/settings/actions?limit=30');
    await render(context, formatDemoResetStatus(value), demoResetStatusMenu());
  } catch (error) {
    await render(context, `❌ دریافت وضعیت ریست Demo ناموفق بود\n${safeError(error)}`, demoResetStatusMenu());
  }
}

async function authorizedAction(context: Context, action: () => Promise<void>): Promise<void> {
  if (!await isAllowed(context)) return;
  await callbackNotice(context, 'در حال به‌روزرسانی…');
  await action();
}

bot.start(sendPinnedControlPanel);
bot.command('menu', sendPinnedControlPanel);
bot.command('help', async (context) => { if (await isAllowed(context)) await renderReport(context, 'help'); });
bot.command('status', async (context) => { if (await isAllowed(context)) await renderReport(context, 'overview'); });
bot.command('trainingchart', async (context) => { if (await isAllowed(context)) await renderTrainingProgressChart(context); });
bot.command('trades', async (context) => { if (await isAllowed(context)) await renderReport(context, 'execution'); });
bot.command('models', async (context) => { if (await isAllowed(context)) await renderReport(context, 'models'); });
bot.command('experts', async (context) => { if (await isAllowed(context)) await renderReport(context, 'expertweights'); });
bot.command('rlquality', async (context) => { if (await isAllowed(context)) await renderReport(context, 'rlquality'); });
bot.command('growth', async (context) => { if (await isAllowed(context)) await renderReport(context, 'growth'); });
bot.command('why', async (context) => { if (await isAllowed(context)) await renderWhyBlocked(context); });
bot.command('training', async (context) => { if (await isAllowed(context)) await renderLearningControl(context); });
bot.command('health', async (context) => { if (await isAllowed(context)) await renderReport(context, 'health'); });
bot.command('settings', async (context) => { if (await isAllowed(context)) await renderSettingsHome(context); });
bot.command('demoreset', async (context) => { if (await isAllowed(context)) await previewDemoReset(context); });
bot.command('news', async (context) => { if (await isAllowed(context)) await renderPagedReport(context, 'news', 0); });
bot.command('tradechannelid', async (context) => {
  if (!adminId || String(context.from?.id ?? '') !== adminId) return;
  const chatId = context.chat?.id;
  if (!chatId) return;
  const message = context.message as { message_thread_id?: unknown } | undefined;
  const messageThreadId = typeof message?.message_thread_id === 'number'
    && Number.isSafeInteger(message.message_thread_id)
    && message.message_thread_id > 0
    ? message.message_thread_id
    : null;
  const identity = formatTradeChannelIdentity(chatId, messageThreadId);
  if (identity) await context.reply(identity);
});

bot.on('channel_post', async (context) => {
  const post = context.channelPost as { text?: unknown; message_thread_id?: unknown };
  if (!adminId || !isTradeChannelIdCommand(post.text)) return;
  const identity = formatTradeChannelIdentity(context.chat?.id, post.message_thread_id);
  if (!identity) return;
  await context.telegram.sendMessage(
    adminId,
    `📣 شناسه مقصد انتشار معاملات\n${identity}`
  ).catch((error) => {
    console.error(JSON.stringify({ service: 'telegram-bot', event: 'trade_channel_identity_send_failed', error: safeError(error) }));
  });
});

async function quickKeyboardAction(context: Context, action: () => Promise<void>): Promise<void> {
  if (!await isAllowed(context)) return;
  await context.deleteMessage().catch(() => undefined);
  await action();
}

bot.hears(quickActions.overview, (context) => quickKeyboardAction(context, () => renderReport(context, 'overview')));
bot.hears(quickActions.execution, (context) => quickKeyboardAction(context, () => renderReport(context, 'execution')));
bot.hears(quickActions.models, (context) => quickKeyboardAction(context, () => renderReport(context, 'models')));
bot.hears(quickActions.whyBlocked, (context) => quickKeyboardAction(context, () => renderWhyBlocked(context)));
bot.hears(quickActions.news, (context) => quickKeyboardAction(context, () => renderPagedReport(context, 'news', 0)));
bot.hears(quickActions.training, (context) => quickKeyboardAction(context, () => renderLearningControl(context)));
bot.hears(quickActions.health, (context) => quickKeyboardAction(context, () => renderReport(context, 'health')));
bot.hears(quickActions.settings, (context) => quickKeyboardAction(context, () => renderSettingsHome(context)));
bot.hears(quickActions.demoReset, (context) => quickKeyboardAction(context, () => previewDemoReset(context)));

bot.action('nav:settings', (context) => authorizedAction(context, () => renderSettingsHome(context)));

bot.action('cfg:view', (context) => authorizedAction(context, () => renderSettingsHome(context)));
bot.action(/^cfg:cat:(risk|uni|learn)$/, (context) => authorizedAction(context, async () => {
  const group = settingsGroupByCode[context.match[1] ?? ''];
  if (group) await renderSettingsCategory(context, group);
}));
bot.action(/^cfg:cat:(fast|rl)$/, (context) => authorizedAction(context, () => render(
  context,
  'ℹ️ این مسیر قدیمی از پنل حذف شده است؛ فقط تنظیمات مؤثر Unified نمایش داده می‌شوند.',
  settingsMenu()
)));
bot.action(/^cfg:e:([A-Za-z][A-Za-z0-9]{0,55})$/, (context) => authorizedAction(context, () => renderSettingControl(context, context.match[1] ?? '')));
bot.action(/^cfg:a:([A-Za-z][A-Za-z0-9]{0,55}):(d5|d1|u1|u5|on|off)$/, (context) => authorizedAction(context, () => (
  prepareSettingIntent(context, context.match[1] ?? '', (context.match[2] ?? 'd1') as AdjustmentCode)
)));
bot.action(/^cfg:c:([0-9a-f-]{36})$/, (context) => authorizedAction(context, () => confirmSettingIntent(context, context.match[1] ?? '')));
bot.action(/^cfg:x:([0-9a-f-]{36})$/, (context) => authorizedAction(context, () => cancelSettingIntent(context, context.match[1] ?? '')));
bot.action('cfg:audit', (context) => authorizedAction(context, () => renderSettingsAudit(context)));
bot.action('cfg:why', (context) => authorizedAction(context, () => renderWhyBlocked(context)));
bot.action('cfg:learning', (context) => authorizedAction(context, () => renderLearningControl(context)));

bot.action('job:view', (context) => authorizedAction(context, () => renderTrainingActions(context)));
bot.action(/^job:ask:(std|lang)$/, (context) => authorizedAction(context, async () => {
  const action = actionByCode[(context.match[1] ?? 'std') as ControlActionCode];
  await previewTrainingAction(context, action);
}));
bot.action(/^job:ask:(fast|rl|fb)$/, (context) => authorizedAction(context, () => render(
  context,
  'ℹ️ اجرای دستی Fast/RL/Feedback از پنل فعال حذف شده است؛ آموزش اصلی Unified را انتخاب کن.',
  trainingControlMenu()
)));
bot.action(/^job:go:([0-9a-f]{16})$/, (context) => authorizedAction(context, () => submitTrainingAction(context, context.match[1] ?? '')));
bot.action(/^job:no:([0-9a-f]{16})$/, (context) => authorizedAction(context, () => cancelTrainingAction(context, context.match[1] ?? '')));

bot.action('demo:ask', (context) => authorizedAction(context, () => previewDemoReset(context)));
bot.action('demo:status', (context) => authorizedAction(context, () => renderDemoResetStatus(context)));
bot.action(/^demo:go:([0-9a-f]{16})$/, (context) => authorizedAction(context, () => submitDemoReset(context, context.match[1] ?? '')));
bot.action(/^demo:no:([0-9a-f]{16})$/, (context) => authorizedAction(context, () => cancelDemoReset(context, context.match[1] ?? '')));

bot.action(/^nav:(home|trading|news|models|alerts)$/, (context) => authorizedAction(context, async () => {
  const view = context.match[1] as keyof typeof navigationViews;
  await renderNavigation(context, view);
}));

bot.action(/^r:(overview|execution|decisions|tradelearn|risk|models|expertweights|expertimpact|rlquality|health|research|growth|help)$/, (context) => authorizedAction(context, async () => {
  await renderReport(context, context.match[1] as ReportKey);
}));
bot.action(/^r:(ops|fast|paper|positions|feedback|rl)$/, (context) => authorizedAction(context, () => render(
  context,
  'ℹ️ این گزارش قدیمی از پنل Unified حذف شده است. از منوی اصلی گزارش مسیر فعال را باز کن.',
  mainMenu()
)));
bot.action('dec:json', (context) => authorizedAction(context, () => exportLatestDecisionJson(context)));

bot.action(/^chart:(performance|equity|outcomes|risk|exit|ops|learning)$/, (context) => authorizedAction(
  context,
  () => dispatchChartCallback(context.match[1], {
    paper: (kind) => renderPaperChart(context, kind),
    operational: () => renderOperationalChart(context),
    learning: () => renderLearningFeatureChart(context)
  })
));
bot.action('chart:training', (context) => authorizedAction(context, () => renderTrainingProgressChart(context)));
bot.action('chart:language', (context) => authorizedAction(context, () => renderLanguageProgressChart(context)));

bot.action(/^page:(news|clusters|events):(\d+)$/, (context) => authorizedAction(context, async () => {
  await renderPagedReport(context, context.match[1] as PageKind, Number.parseInt(context.match[2] ?? '0', 10));
}));
bot.action(/^page:(signals|agents):(\d+)$/, (context) => authorizedAction(context, () => render(
  context,
  'ℹ️ این صفحه از پنل اصلی Unified حذف شده است.',
  mainMenu()
)));

bot.action(/^alerts:(status|pause|resume)$/, (context) => authorizedAction(context, async () => {
  const action = context.match[1];
  if (action === 'status') await renderAlertsStatus(context);
  else await changeAlerts(context, action === 'pause');
}));

bot.action('noop', async (context) => {
  if (await isAllowed(context)) await callbackNotice(context, 'صفحه دیگری در این جهت وجود ندارد.');
});

const legacyReports: Record<string, ReportKey> = {
  overview: 'overview', refresh: 'overview', paper: 'paper', risk: 'risk', positions: 'positions', help: 'help'
};
for (const [callback, report] of Object.entries(legacyReports)) {
  bot.action(callback, (context) => authorizedAction(context, () => renderReport(context, report)));
}
const legacyPages: Record<string, PageKind> = {
  signals: 'signals', news: 'news', news_clusters: 'clusters', economic_events: 'events'
};
for (const [callback, page] of Object.entries(legacyPages)) {
  bot.action(callback, (context) => authorizedAction(context, () => renderPagedReport(context, page, 0)));
}
bot.action('alerts_pause', (context) => authorizedAction(context, () => changeAlerts(context, true)));
bot.action('alerts_resume', (context) => authorizedAction(context, () => changeAlerts(context, false)));

let polling = false;
async function pollNotifications(): Promise<void> {
  if (!adminId || !alertsEnabled || !telegramReady || polling) return;
  polling = true;
  try {
    const result = await api.getInternal<NotificationResponse>('/reports/notifications/undelivered?limit=10');
    if (result.alertsPaused) return;
    for (const item of result.items) {
      const newsItem = item.kind === 'news' || item.kind === 'news_cluster';
      if (newsItem && !newsAlertsEnabled) {
        await api.postInternal(`/reports/notifications/${item.kind}/${item.id}/delivered`);
        continue;
      }
      await bot.telegram.sendMessage(adminId, trimMessage(formatNotification(item)), notificationMenu());
      const payload = item.payload !== null && typeof item.payload === 'object'
        ? item.payload as Record<string, unknown>
        : {};
      if (
        item.kind === 'operational_event'
        && payload.source === 'unified_training'
        && payload.lane === 'unified_market'
        && (payload.stage === 'completed' || payload.stage === 'rejected')
      ) {
        try {
          const progress = await api.get('/models/unified-market/progress?limit=60');
          await bot.telegram.sendMessage(
            adminId,
            trimMessage(formatLearningGrowth(progress)),
            trainingProgressChartMenu()
          );
          const chart = buildTrainingProgressChart(progress);
          if (chart.ok) {
            await bot.telegram.sendDocument(
              adminId,
              Input.fromBuffer(Buffer.from(chart.chart.svg, 'utf8'), chart.chart.filename),
              { caption: chart.chart.caption, ...trainingProgressChartMenu() }
            );
          }
        } catch (chartError) {
          console.error(JSON.stringify({ service: 'telegram-bot', event: 'training_progress_chart_failed', error: safeError(chartError) }));
        }
      }
      if (
        item.kind === 'operational_event'
        && payload.source === 'news_language_training'
        && payload.resultStatus !== 'skipped'
        && (payload.stage === 'completed' || payload.stage === 'rejected')
      ) {
        try {
          const progress = await api.get('/reports/language-learning?limit=24');
          const chart = buildLanguageProgressChart(progress);
          if (chart.ok) {
            await bot.telegram.sendDocument(
              adminId,
              Input.fromBuffer(Buffer.from(chart.chart.svg, 'utf8'), chart.chart.filename),
              { caption: chart.chart.caption, ...languageProgressChartMenu() }
            );
          }
        } catch (chartError) {
          console.error(JSON.stringify({ service: 'telegram-bot', event: 'language_progress_chart_failed', error: safeError(chartError) }));
        }
      }
      await api.postInternal(`/reports/notifications/${item.kind}/${item.id}/delivered`);
    }
  } catch (error) {
    console.error(JSON.stringify({ service: 'telegram-bot', event: 'notification_poll_failed', error: safeError(error) }));
  } finally {
    polling = false;
  }
}

async function pollTradeChannel(): Promise<void> {
  if (!telegramReady || !tradeChannelConfig.enabled) return;
  try {
    const result = await tradeChannelPublisher.poll();
    tradeChannelTelemetry.recordResult(result);
  } catch (error) {
    tradeChannelTelemetry.recordException(error);
    console.error(JSON.stringify({ service: 'telegram-bot', event: 'trade_channel_poll_failed', error: safeError(error) }));
  }
}

async function pollPrivateDailyReport(): Promise<void> {
  if (!telegramReady || !privateDailyReportConfig.enabled) return;
  try {
    await privateDailyReportPublisher.poll();
  } catch (error) {
    console.error(JSON.stringify({ service: 'telegram-bot', event: 'private_daily_report_poll_failed', error: safeError(error) }));
  }
}

bot.catch((error) => {
  console.error(JSON.stringify({ service: 'telegram-bot', event: 'update_error', error: safeError(error) }));
});

const telegramCommands = [
  { command: 'menu', description: 'مرکز کنترل اصلی' },
  { command: 'status', description: 'وضعیت لحظه‌ای ربات' },
  { command: 'trades', description: 'سفارش‌ها و پوزیشن‌های MT5 Demo' },
  { command: 'models', description: 'وضعیت مدل اصلی Unified' },
  { command: 'experts', description: 'وزن و اثر مدل‌های متخصص' },
  { command: 'rlquality', description: 'کیفیت Selection و Locked holdout مدل RL' },
  { command: 'growth', description: 'پیشرفت آموزش و تست Unified' },
  { command: 'why', description: 'علت باز نشدن معامله' },
  { command: 'news', description: 'اخبار و تقویم اقتصادی' },
  { command: 'training', description: 'وضعیت و کنترل آموزش Unified' },
  { command: 'settings', description: 'تنظیمات مؤثر Unified' },
  { command: 'demoreset', description: 'ریست سهمیه نرم جلسه Demo' },
  { command: 'tradechannelid', description: 'شناسه چت یا تاپیک کانال معاملات' },
  { command: 'health', description: 'سلامت سرویس‌ها' },
  { command: 'help', description: 'راهنمای کوتاه پنل' }
];

let launchAttempt = 0;
let launchRetry: NodeJS.Timeout | undefined;
let stopping = false;
let persistentKeyboardAnnounced = false;

async function launchWithRetry(): Promise<void> {
  if (stopping) return;
  try {
    await bot.launch(() => {
      telegramReady = true;
      launchAttempt = 0;
      void bot.telegram.setMyCommands(telegramCommands).catch(() => undefined);
      if (adminId && !persistentKeyboardAnnounced) {
        persistentKeyboardAnnounced = true;
        void bot.telegram.sendMessage(adminId, '⚙️ مرکز تنظیمات امن و کنترل آموزش به نوار ثابت پایین چت اضافه شد.', persistentMenu()).catch(() => {
          persistentKeyboardAnnounced = false;
        });
      }
      void postHeartbeat('running', 'polling', 'بات آماده دریافت فرمان و ارسال گزارش است', {
        ...telegramRuntimeMetrics()
      });
      console.info(JSON.stringify({
        service: 'telegram-bot',
        event: 'started',
        fixedInlineDashboard: true,
        newsAlerts: alertsEnabled && newsAlertsEnabled,
        autoTradeEnableCommand: false,
        tradeChannelEnabled: tradeChannelConfig.enabled,
        tradeChannelSourceCount: tradeChannelConfig.sources.length,
        tradeChannelSources: tradeChannelConfig.sources,
        tradeChannelPollIntervalSeconds: tradeChannelConfig.pollIntervalMs / 1_000,
        ...tradeChannelTelemetry.metrics(),
        privateDailyReportEnabled: privateDailyReportConfig.enabled,
        privateDailyReportPollIntervalSeconds: privateDailyReportConfig.pollIntervalMs / 1_000,
        privateDailyReportBrokerGraceMinutes: privateDailyReportConfig.brokerMidnightGraceMs / 60_000
      }));
      void pollNotifications();
      void pollTradeChannel();
      void pollPrivateDailyReport();
    });
    telegramReady = false;
    if (stopping) return;
    throw new Error('TELEGRAM_POLLING_STOPPED');
  } catch (error) {
    telegramReady = false;
    if (stopping) return;
    launchAttempt += 1;
    const retrySeconds = Math.min(300, 5 * (2 ** Math.min(launchAttempt - 1, 6)));
    void postHeartbeat('waiting', 'launch_retry', `اتصال تلگرام برقرار نشد؛ تلاش بعدی تا ${retrySeconds} ثانیه دیگر`);
    console.error(JSON.stringify({ service: 'telegram-bot', event: 'launch_failed', retrySeconds, error: safeError(error) }));
    launchRetry = setTimeout(() => void launchWithRetry(), retrySeconds * 1000);
  }
}

startHeartbeat();
void launchWithRetry();
const timer = setInterval(() => void pollNotifications(), pollSeconds * 1000);
timer.unref();
const tradeChannelTimer = tradeChannelConfig.enabled
  ? setInterval(() => void pollTradeChannel(), tradeChannelConfig.pollIntervalMs)
  : undefined;
tradeChannelTimer?.unref();
const privateDailyReportTimer = privateDailyReportConfig.enabled
  ? setInterval(() => void pollPrivateDailyReport(), privateDailyReportConfig.pollIntervalMs)
  : undefined;
privateDailyReportTimer?.unref();

function stop(reason: 'SIGINT' | 'SIGTERM'): void {
  stopping = true;
  telegramReady = false;
  clearInterval(timer);
  if (tradeChannelTimer) clearInterval(tradeChannelTimer);
  if (privateDailyReportTimer) clearInterval(privateDailyReportTimer);
  if (launchRetry) clearTimeout(launchRetry);
  try { bot.stop(reason); } catch { /* Bot may still be in its launch retry loop. */ }
  void stopHeartbeat(reason);
}

process.once('SIGINT', () => stop('SIGINT'));
process.once('SIGTERM', () => stop('SIGTERM'));

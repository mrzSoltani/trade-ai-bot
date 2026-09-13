import 'server-only';

import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type {
  ControlActionItem,
  ControlActionName,
  LearningAgent,
  LearningStatus,
  RiskUsage,
  RuntimeSettingsSnapshot,
  SettingIntentPreview,
  SettingsAuditItem,
  SettingsDashboardData
} from './control-contract';
import { constantTimeSecretEqual } from './control-security';

type ApiEnvelope<T> = { success?: boolean; data?: T; error?: string | null };
type UnknownRecord = Record<string, unknown>;

const envCache = new Map<string, string | undefined>();

function parseEnvValue(rawValue: string): string {
  const value = rawValue.trim();
  if (value.length >= 2 && ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'")))) {
    return value.slice(1, -1);
  }
  const commentAt = value.search(/\s+#/);
  return commentAt >= 0 ? value.slice(0, commentAt).trimEnd() : value;
}

function projectEnvValue(name: string): string | undefined {
  if (envCache.has(name)) return envCache.get(name);
  const processValue = process.env[name];
  if (processValue !== undefined) {
    envCache.set(name, processValue);
    return processValue;
  }
  const candidates = [
    resolve(process.cwd(), '.env'),
    resolve(process.cwd(), '..', '.env'),
    resolve(process.cwd(), '..', '..', '.env')
  ];
  const envFile = candidates.find((candidate) => existsSync(candidate));
  if (!envFile) {
    envCache.set(name, undefined);
    return undefined;
  }
  const prefix = `${name}=`;
  const line = readFileSync(envFile, 'utf8')
    .split(/\r?\n/)
    .filter((candidate) => candidate.trimStart().startsWith(prefix))
    .at(-1);
  const result = line ? parseEnvValue(line.trimStart().slice(prefix.length)) : undefined;
  envCache.set(name, result);
  return result;
}

function apiBase(): string {
  return (projectEnvValue('API_URL') ?? projectEnvValue('NEXT_PUBLIC_API_URL') ?? 'http://127.0.0.1:4000').replace(/\/$/, '');
}

function internalSecret(): string {
  return projectEnvValue('API_INTERNAL_SECRET') ?? '';
}

/** Server-only credentials used by bounded, read-only dashboard collectors. */
export function internalApiConnection(): { baseUrl: string; secret: string } {
  return { baseUrl: apiBase(), secret: internalSecret() };
}

function tradingEngineBase(): string {
  return (projectEnvValue('TRADING_ENGINE_URL') ?? 'http://127.0.0.1:5002').replace(/\/$/, '');
}

export function configuredDashboardOrigin(): string | undefined {
  const value = projectEnvValue('DASHBOARD_PUBLIC_URL');
  if (!value) return undefined;
  try { return new URL(value).origin; }
  catch { return undefined; }
}

export function dashboardControlState(): { enabled: boolean; notice: string } {
  if ((projectEnvValue('DASHBOARD_REMOTE_READ_ONLY') ?? 'false').toLowerCase() === 'true') {
    return {
      enabled: false,
      notice: 'دسترسی بیرونی داشبورد فقط برای مشاهده است؛ اجرای آموزش و تغییر تنظیمات از راه دور مسدود شده است.'
    };
  }
  if (!projectEnvValue('DASHBOARD_CONTROL_PIN')) {
    return {
      enabled: false,
      notice: 'کنترل‌ها فقط خواندنی هستند. برای فعال‌سازی، DASHBOARD_CONTROL_PIN را در فایل .env اصلی تنظیم و داشبورد را ری‌استارت کن.'
    };
  }
  if (!internalSecret()) {
    return { enabled: false, notice: 'کلید داخلی API در محیط سرور داشبورد در دسترس نیست؛ کنترل‌ها فقط خواندنی هستند.' };
  }
  return { enabled: true, notice: 'کنترل امن فعال است؛ هر تغییر به PIN، پیش‌نمایش و تأیید نهایی نیاز دارد.' };
}

export function validateDashboardPin(received: string): boolean {
  const expected = projectEnvValue('DASHBOARD_CONTROL_PIN') ?? '';
  return constantTimeSecretEqual(received, expected);
}

export function dashboardActionSigningSecret(): string {
  return internalSecret();
}

export class DashboardControlError extends Error {
  constructor(public readonly status: number, message: string) {
    super(message);
    this.name = 'DashboardControlError';
  }
}

async function apiRequest<T>(
  path: string,
  options: { method?: 'GET' | 'POST'; body?: UnknownRecord; internal?: boolean } = {}
): Promise<T> {
  const headers: Record<string, string> = { accept: 'application/json' };
  if (options.body) headers['content-type'] = 'application/json';
  if (options.internal) {
    const secret = internalSecret();
    if (!secret) throw new DashboardControlError(503, 'DASHBOARD_INTERNAL_API_NOT_CONFIGURED');
    headers['x-internal-secret'] = secret;
  }
  let response: Response;
  try {
    response = await fetch(`${apiBase()}/v1${path}`, {
      method: options.method ?? 'GET',
      headers,
      body: options.body ? JSON.stringify(options.body) : undefined,
      cache: 'no-store',
      signal: AbortSignal.timeout(10_000)
    });
  } catch {
    throw new DashboardControlError(503, 'CONTROL_API_UNAVAILABLE');
  }
  const envelope = await response.json().catch(() => null) as ApiEnvelope<T> | null;
  if (!response.ok || !envelope || envelope.success === false || envelope.data === undefined) {
    throw new DashboardControlError(response.status || 502, envelope?.error ?? `CONTROL_API_HTTP_${response.status}`);
  }
  return envelope.data;
}

/** Read-only server-side access for observability endpoints that require the
 * internal header. The secret never enters props, rendered HTML, or a client
 * bundle. Transport failures intentionally degrade to null so one research
 * chart cannot take down the entire dashboard. */
export async function dashboardInternalApiGet<T>(path: string): Promise<T | null> {
  try {
    return await apiRequest<T>(path, { internal: true });
  } catch {
    return null;
  }
}

function record(value: unknown): UnknownRecord {
  return value && typeof value === 'object' ? value as UnknownRecord : {};
}

function finite(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

async function riskUsage(): Promise<RiskUsage | null> {
  const secret = internalSecret();
  if (!secret) return null;
  try {
    const response = await fetch(`${tradingEngineBase()}/risk-snapshot`, {
      headers: { accept: 'application/json', 'x-execution-secret': secret },
      cache: 'no-store',
      signal: AbortSignal.timeout(8_000)
    });
    const raw = await response.json().catch(() => null) as unknown;
    if (!response.ok || !raw || typeof raw !== 'object') return null;
    const value = record(raw);
    return {
      available: value.available === true,
      balance: finite(value.balance),
      equity: finite(value.equity),
      openPositions: finite(value.openPositions),
      tradesToday: finite(value.tradesToday),
      consecutiveLosses: finite(value.consecutiveLosses),
      realizedPnlToday: finite(value.realizedPnlToday),
      dailyDrawdown: finite(value.dailyDrawdown),
      totalDrawdown: finite(value.totalDrawdown),
      timestamp: typeof value.timestamp === 'string' ? value.timestamp : undefined,
      reason: typeof value.reason === 'string' ? value.reason : undefined
    };
  } catch {
    return null;
  }
}

function cleanAgent(value: unknown): LearningAgent | null {
  const item = record(value);
  if (typeof item.id !== 'string') return null;
  return {
    id: item.id,
    label: typeof item.label === 'string' ? item.label : item.id,
    status: typeof item.status === 'string' ? item.status : 'unknown',
    phase: typeof item.phase === 'string' ? item.phase : 'unknown',
    detail: typeof item.detail === 'string' ? item.detail : '',
    progress: finite(item.progress) ?? null,
    runId: typeof item.runId === 'string' ? item.runId : null,
    metrics: item.metrics && typeof item.metrics === 'object' ? item.metrics as Record<string, string | number | boolean> : {},
    startedAt: typeof item.startedAt === 'string' ? item.startedAt : null,
    lastHeartbeatAt: typeof item.lastHeartbeatAt === 'string' ? item.lastHeartbeatAt : null
  };
}

function learningStatus(agentsRaw: unknown, modelsRaw: unknown, fastRaw: unknown, feedbackRaw: unknown, experienceRaw: unknown): LearningStatus {
  const agents = Array.isArray(record(agentsRaw).agents) ? record(agentsRaw).agents as unknown[] : [];
  const relevant = new Set([
    'orchestrator',
    'unified_market_training',
    'unified_neural_challenger',
    'unified_sequence_challenger',
    'unified_patchtst_challenger',
    'unified_causal_ssm_challenger',
    'news_language_training',
    'fast_scalp_training',
    'fast_scalp_inference',
    'model_feedback',
    'technical_inference',
    'rl_training',
    'rl_demo_trader'
  ]);
  const models = record(modelsRaw);
  const fast = fastRaw && typeof fastRaw === 'object' ? record(fastRaw) : null;
  const feedback = feedbackRaw && typeof feedbackRaw === 'object' ? record(feedbackRaw) : null;
  const experience = experienceRaw && typeof experienceRaw === 'object' ? record(experienceRaw) : null;
  return {
    agents: agents.map(cleanAgent).filter((agent): agent is LearningAgent => Boolean(agent && relevant.has(agent.id))),
    latestModel: models.latestModel && typeof models.latestModel === 'object' ? models.latestModel as LearningStatus['latestModel'] : null,
    latestRlPolicy: models.latestRlPolicy && typeof models.latestRlPolicy === 'object' ? models.latestRlPolicy as LearningStatus['latestRlPolicy'] : null,
    fastScalp: fast ? {
      latest: fast.latest && typeof fast.latest === 'object' ? fast.latest as NonNullable<LearningStatus['fastScalp']>['latest'] : null,
      selectedDemoCandidate: fast.selectedDemoCandidate && typeof fast.selectedDemoCandidate === 'object' ? fast.selectedDemoCandidate as NonNullable<LearningStatus['fastScalp']>['selectedDemoCandidate'] : null,
      demoExploration: fast.demoExploration && typeof fast.demoExploration === 'object' ? fast.demoExploration as NonNullable<LearningStatus['fastScalp']>['demoExploration'] : undefined
    } : null,
    feedback: feedback ? {
      generatedAt: typeof feedback.generatedAt === 'string' ? feedback.generatedAt : undefined,
      overall: feedback.overall && typeof feedback.overall === 'object' ? feedback.overall as Record<string, number> : undefined,
      use: typeof feedback.use === 'string' ? feedback.use : undefined,
      autoApprovalAllowed: feedback.autoApprovalAllowed === true
    } : null,
    demoExperience: experience ? {
      total: finite(experience.total),
      trainingReady: finite(experience.trainingReady),
      pending: finite(experience.pending),
      excluded: finite(experience.excluded),
      byStrategy: experience.byStrategy && typeof experience.byStrategy === 'object' ? experience.byStrategy as Record<string, number> : undefined,
      byExecutionStatus: experience.byExecutionStatus && typeof experience.byExecutionStatus === 'object' ? experience.byExecutionStatus as Record<string, number> : undefined,
      reliability: experience.reliability && typeof experience.reliability === 'object'
        ? experience.reliability as NonNullable<LearningStatus['demoExperience']>['reliability']
        : undefined
    } : null
  };
}

async function optional<T>(label: string, promise: Promise<T>, warnings: string[]): Promise<T | null> {
  try { return await promise; }
  catch (error) {
    const detail = error instanceof DashboardControlError ? error.message : 'UNAVAILABLE';
    warnings.push(`${label}:${detail}`);
    return null;
  }
}

export async function readSettingsDashboard(): Promise<SettingsDashboardData> {
  const warnings: string[] = [];
  const [runtime, actions, audit, risk, agents, models, fast, feedback, experience] = await Promise.all([
    optional('runtime', apiRequest<RuntimeSettingsSnapshot>('/settings/runtime'), warnings),
    optional('actions', apiRequest<{ items?: ControlActionItem[] }>('/settings/actions?limit=20'), warnings),
    optional('audit', apiRequest<{ items?: SettingsAuditItem[] }>('/settings/audit?limit=30', { internal: true }), warnings),
    optional('risk', riskUsage(), warnings),
    optional('agents', apiRequest<unknown>('/agents/status'), warnings),
    optional('models', apiRequest<unknown>('/models/status'), warnings),
    optional('fast', apiRequest<unknown>('/models/fast-scalp/status'), warnings),
    optional('feedback', apiRequest<unknown>('/models/feedback'), warnings),
    optional('demo-experience', apiRequest<unknown>('/experiences/demo/status'), warnings)
  ]);
  const control = dashboardControlState();
  return {
    generatedAt: new Date().toISOString(),
    controlEnabled: control.enabled,
    controlNotice: control.notice,
    runtime,
    riskUsage: risk,
    learning: learningStatus(agents, models, fast, feedback, experience),
    audit: audit?.items ?? [],
    actions: actions?.items ?? [],
    warnings
  };
}

export function createSettingIntent(key: string, proposedValue: boolean | number, reason: string): Promise<SettingIntentPreview> {
  return apiRequest<SettingIntentPreview>('/settings/intents', {
    method: 'POST',
    internal: true,
    body: { key, proposedValue, actor: 'dashboard-admin', channel: 'dashboard', reason: reason.slice(0, 300) }
  });
}

export function confirmSettingIntent(intentId: string): Promise<unknown> {
  return apiRequest(`/settings/intents/${encodeURIComponent(intentId)}/confirm`, { method: 'POST', internal: true, body: {} });
}

export function cancelSettingIntent(intentId: string): Promise<unknown> {
  return apiRequest(`/settings/intents/${encodeURIComponent(intentId)}/cancel`, { method: 'POST', internal: true, body: {} });
}

export function requestControlAction(action: ControlActionName, reason: string): Promise<unknown> {
  return apiRequest('/settings/actions', {
    method: 'POST',
    internal: true,
    body: { action, actor: 'dashboard-admin', channel: 'dashboard', reason: reason.slice(0, 300) }
  });
}

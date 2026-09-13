import { randomUUID } from 'node:crypto';

export type TrainingNotificationSource =
  | 'unified_training'
  | 'impulse_precursor_training'
  | 'rl_training'
  | 'foundation_shadow'
  | 'foundation_historical_evaluation'
  | 'news_language_training';
export type TrainingNotificationStage = 'started' | 'completed' | 'rejected' | 'failed';

export type TrainingLifecycle = {
  source: TrainingNotificationSource;
  runId: string;
  startedAt: string;
};

type FetchLike = (input: string | URL | Request, init?: RequestInit) => Promise<Pick<Response, 'ok' | 'status'>>;

const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const internalSecret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';

export function createTrainingLifecycle(
  source: TrainingNotificationSource,
  now = new Date(),
  nonce = randomUUID()
): TrainingLifecycle {
  const compactTime = now.toISOString().replace(/[-:.TZ]/g, '');
  return { source, runId: `${source}-${compactTime}-${nonce}`, startedAt: now.toISOString() };
}

export function trainingNotificationKey(lifecycle: TrainingLifecycle, stage: TrainingNotificationStage): string {
  return `${lifecycle.source}:${lifecycle.runId}:${stage}`;
}

export function safeTrainingDetail(value: unknown): string {
  const raw = value instanceof Error ? value.message : typeof value === 'string' ? value : 'UNKNOWN_ERROR';
  return raw
    .replace(/(bearer\s+)[^\s]+/gi, '$1[REDACTED]')
    .replace(/((?:password|passwd|secret|api[_-]?key|token)\s*[=:]\s*)[^\s,;]+/gi, '$1[REDACTED]')
    .slice(0, 500);
}

export async function publishTrainingNotification(
  lifecycle: TrainingLifecycle,
  stage: TrainingNotificationStage,
  payload: Record<string, unknown> = {},
  fetchImpl: FetchLike = fetch
): Promise<boolean> {
  const body = {
    eventKey: trainingNotificationKey(lifecycle, stage),
    source: lifecycle.source,
    stage,
    runId: lifecycle.runId,
    occurredAt: stage === 'started' ? lifecycle.startedAt : new Date().toISOString(),
    payload
  };
  try {
    const response = await fetchImpl(`${apiBase()}/v1/reports/notifications/operational`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-internal-secret': internalSecret() },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(5_000)
    });
    if (!response.ok) {
      console.warn(JSON.stringify({ service: 'workers', event: 'training_notification_record_failed', source: lifecycle.source, stage, status: response.status }));
      return false;
    }
    return true;
  } catch (error) {
    // Notifications are observability only. A temporary API restart must not
    // abort or alter research/training.
    console.warn(JSON.stringify({ service: 'workers', event: 'training_notification_record_failed', source: lifecycle.source, stage, error: safeTrainingDetail(error) }));
    return false;
  }
}

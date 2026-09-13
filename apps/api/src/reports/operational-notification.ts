export const operationalNotificationSources = [
  'unified_training',
  'impulse_precursor_training',
  'rl_training',
  'foundation_shadow',
  'foundation_historical_evaluation',
  'news_language_training'
] as const;
export const operationalNotificationStages = ['started', 'completed', 'rejected', 'failed'] as const;

export type OperationalNotificationSource = typeof operationalNotificationSources[number];
export type OperationalNotificationStage = typeof operationalNotificationStages[number];

export type OperationalNotificationInput = {
  eventKey: string;
  source: OperationalNotificationSource;
  stage: OperationalNotificationStage;
  runId: string;
  occurredAt: string;
  payload?: Record<string, unknown>;
};

export type OperationalNotificationStore = {
  updateOne: (
    filter: Record<string, unknown>,
    update: Record<string, unknown>,
    options: Record<string, unknown>
  ) => PromiseLike<{ upsertedCount?: number }>;
};

const sensitiveKey = /(authorization|credential|password|passwd|secret|api[_-]?key|access[_-]?token|refresh[_-]?token)/i;
const credentialText = /(bearer\s+)[^\s]+|((?:password|passwd|secret|api[_-]?key|token)\s*[=:]\s*)[^\s,;]+/gi;

function cleanText(value: string): string {
  return value.replace(credentialText, (_match, bearerPrefix: string | undefined, fieldPrefix: string | undefined) =>
    `${bearerPrefix ?? fieldPrefix ?? ''}[REDACTED]`
  ).slice(0, 1_000);
}

function sanitize(value: unknown, depth: number): unknown {
  if (depth > 4) return '[TRUNCATED]';
  if (typeof value === 'string') return cleanText(value);
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value === 'boolean' || value === null) return value;
  if (Array.isArray(value)) return value.slice(0, 50).map((item) => sanitize(item, depth + 1));
  if (typeof value !== 'object' || !value) return undefined;
  return Object.fromEntries(
    Object.entries(value as Record<string, unknown>)
      .slice(0, 80)
      .map(([key, item]) => [key.slice(0, 80), sensitiveKey.test(key) ? '[REDACTED]' : sanitize(item, depth + 1)])
      .filter((entry) => entry[1] !== undefined)
  );
}

export function sanitizeOperationalPayload(payload: Record<string, unknown> | undefined): Record<string, unknown> {
  return (sanitize(payload ?? {}, 0) ?? {}) as Record<string, unknown>;
}

export function operationalNotificationRecord(input: OperationalNotificationInput): Record<string, unknown> {
  const occurredAt = new Date(input.occurredAt);
  return {
    eventKey: input.eventKey,
    source: input.source,
    stage: input.stage,
    runId: input.runId,
    occurredAt: Number.isNaN(occurredAt.getTime()) ? new Date() : occurredAt,
    payload: sanitizeOperationalPayload(input.payload)
  };
}

export async function upsertOperationalNotification(
  store: OperationalNotificationStore,
  input: OperationalNotificationInput
): Promise<{ eventKey: string; created: boolean }> {
  const result = await store.updateOne(
    { eventKey: input.eventKey },
    { $setOnInsert: operationalNotificationRecord(input) },
    { upsert: true }
  );
  return { eventKey: input.eventKey, created: result.upsertedCount === 1 };
}

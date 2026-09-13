type ApiEnvelope<T> = { success?: boolean; data?: T; error?: string | null };

export type ModelFeedbackSummary = {
  generatedAt: string;
  overall: {
    labeledPredictions: number;
    activePredictions: number;
    noTradePredictions: number;
    coverage: number;
    hitRate: number;
    activeHitRate: number;
    averageConfidence: number;
    netDirectionalReturn: number;
    averageDirectionalReturn: number;
  };
  models: Array<Record<string, unknown>>;
  use: 'shadow_feedback_only';
  autoApprovalAllowed: false;
};

export type ModelFeedbackCycleResult = {
  scanned: number;
  mature: number;
  labeled: number;
  excluded: number;
  notMature: number;
  missingEntryCandle: number;
  missingExitCandle: number;
  concurrentOrAlreadyLabeled: number;
  deferredForRetry?: number;
  terminalMissingCandle?: number;
  generatedAt: string;
  // The mutation path deliberately does not rebuild the global aggregation.
  // A cached value may be returned for bounded logging; dashboard/report
  // readers obtain a fresh summary from the dedicated read endpoint.
  summary: ModelFeedbackSummary | null;
  summaryDeferred?: boolean;
};

const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const internalSecret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';

export async function labelMatureModelPredictions(): Promise<ModelFeedbackCycleResult | null> {
  if ((process.env.MODEL_FEEDBACK_ENABLED ?? 'true').toLowerCase() !== 'true') return null;
  const limit = Math.max(1, Math.min(250, Number.parseInt(process.env.MODEL_FEEDBACK_BATCH_SIZE ?? '50', 10) || 50));
  const timeoutSeconds = Math.max(
    60,
    Math.min(
      600,
      Number.parseInt(process.env.MODEL_FEEDBACK_TIMEOUT_SECONDS ?? '180', 10) || 180
    )
  );
  const response = await fetch(`${apiBase()}/v1/models/feedback/label?limit=${limit}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'x-internal-secret': internalSecret() },
    body: '{}',
    signal: AbortSignal.timeout(timeoutSeconds * 1_000)
  });
  const payload = await response.json().catch(() => null) as ApiEnvelope<ModelFeedbackCycleResult> | null;
  if (!response.ok || !payload?.success || payload.data === undefined) {
    throw new Error(payload?.error ?? `MODEL_FEEDBACK_HTTP_${response.status}`);
  }
  return payload.data;
}

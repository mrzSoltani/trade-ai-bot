type ApiEnvelope<T> = { success?: boolean; data?: T; error?: string | null };

export type DemoStrategy = 'fast_scalp' | 'rl_demo' | 'unified_candidate' | 'unified_learning_canary';

export type DemoExperienceInput = {
  signalId: string;
  decisionKey?: string;
  strategy: DemoStrategy;
  modelVersion: string;
  symbol: string;
  timeframe: 'M1' | 'M15';
  timestamp: string;
  decisionTimestamp: string;
  featureNames: readonly string[];
  features: number[];
  rawPrediction: -1 | 0 | 1;
  executedAction: -1 | 0 | 1;
  probabilities?: Record<string, number>;
  confidence: number;
  entryPrice: number;
  spreadPoints?: number;
  estimatedCostReturn: number;
  executionStatus: 'skipped' | 'blocked' | 'rejected' | 'filled';
  blockReasons?: string[];
  sourceModelVersions?: Record<string, string>;
  trainingSymbol?: string;
  coordinatorBundleId?: string;
  sourceModelVersionsHash?: string;
  featureVectorHash?: string;
  stateVersion?: string;
  featureCount?: number;
  trainingScopeContract?: string;
  experienceUse?: 'explicit_tagged_experience_only';
  expertBlend?: Record<string, unknown>;
  source: 'demo';
};

export type MatureDemoExperience = {
  signalId: string;
  decisionKey?: string;
  strategy: DemoStrategy;
  modelVersion: string;
  symbol: string;
  timeframe: string;
  timestamp: string;
  decisionTimestamp?: string;
  stateTimestamp?: string;
  labelAvailableAt?: string;
  featureNames: string[];
  features: number[];
  rawPrediction: -1 | 0 | 1;
  executedAction: -1 | 0 | 1;
  probabilities?: { '-1': number; '0': number; '1': number };
  confidence?: number;
  entryPrice: number;
  exitPrice?: number;
  marketReturn?: number;
  grossReturn?: number;
  rewardReturn?: number;
  estimatedCostReturn?: number;
  actualCostReturn?: number;
  labelDirection: -1 | 0 | 1;
  closedAt?: string;
  maturedAt?: string;
  stopLoss?: number;
  takeProfit?: number;
  barsHeld?: number;
  maxFavorableR?: number;
  maxAdverseR?: number;
  peakToExitGivebackR?: number;
  rMultiple?: number;
  exitReason?: string;
  exitLearningSummary?: Record<string, unknown>;
  sourceModelVersions?: Record<string, string>;
  expertBlend?: Record<string, unknown>;
};

const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const secret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);

async function parseEnvelope<T>(response: Response): Promise<T> {
  const payload = await response.json().catch(() => null) as ApiEnvelope<T> | null;
  if (!response.ok || !payload?.success || payload.data === undefined) {
    throw new Error(payload?.error ?? `DEMO_EXPERIENCE_HTTP_${response.status}`);
  }
  return payload.data;
}

/**
 * Persisting experience is deliberately best-effort at inference time. The
 * execution path must never be delayed or retried into a duplicate order just
 * because the learning journal is temporarily unavailable.
 */
export async function recordDemoExperience(input: DemoExperienceInput): Promise<boolean> {
  try {
    const executionStatus = input.executionStatus === 'skipped' ? 'not_attempted' : input.executionStatus;
    const fallbackProbabilities = input.executedAction > 0
      ? { '-1': 0, '0': 0, '1': 1 }
      : input.executedAction < 0
        ? { '-1': 1, '0': 0, '1': 0 }
        : { '-1': 0, '0': 1, '1': 0 };
    const response = await fetch(`${apiBase()}/v1/experiences/demo`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-internal-secret': secret() },
      body: JSON.stringify({ ...input, executionStatus, probabilities: input.probabilities ?? fallbackProbabilities, spreadPoints: input.spreadPoints ?? 0, blockReasons: input.blockReasons ?? [] }),
      signal: AbortSignal.timeout(30_000)
    });
    await parseEnvelope<Record<string, unknown>>(response);
    return true;
  } catch (error) {
    console.warn(JSON.stringify({
      service: 'workers',
      event: 'demo_experience_record_failed',
      strategy: input.strategy,
      signalId: input.signalId,
      detail: error instanceof Error ? error.message : 'UNKNOWN_ERROR'
    }));
    return false;
  }
}

function normalizeExperience(value: unknown): MatureDemoExperience | null {
  if (!value || typeof value !== 'object') return null;
  const row = value as Record<string, unknown>;
  const features = Array.isArray(row.features) ? row.features.filter(finite) : [];
  const featureNames = Array.isArray(row.featureNames) ? row.featureNames.filter((item): item is string => typeof item === 'string') : [];
  const action = finite(row.executedAction) && [-1, 0, 1].includes(row.executedAction) ? row.executedAction as -1 | 0 | 1 : 0;
  const prediction = finite(row.rawPrediction) && [-1, 0, 1].includes(row.rawPrediction) ? row.rawPrediction as -1 | 0 | 1 : 0;
  const label = finite(row.labelDirection) && [-1, 0, 1].includes(row.labelDirection) ? row.labelDirection as -1 | 0 | 1 : 0;
  const rawProbabilities = row.probabilities && typeof row.probabilities === 'object' && !Array.isArray(row.probabilities)
    ? row.probabilities as Record<string, unknown>
    : null;
  const probabilityValues = rawProbabilities
    ? [rawProbabilities['-1'], rawProbabilities['0'], rawProbabilities['1']]
    : [];
  const probabilityTotal = probabilityValues.length === 3
    && probabilityValues.every((item) => finite(item) && item >= 0)
    ? probabilityValues.reduce<number>((sum, item) => sum + (item as number), 0)
    : 0;
  const probabilities = probabilityTotal > Number.EPSILON
    ? {
        '-1': (probabilityValues[0] as number) / probabilityTotal,
        '0': (probabilityValues[1] as number) / probabilityTotal,
        '1': (probabilityValues[2] as number) / probabilityTotal
      }
    : undefined;
  if (
    typeof row.signalId !== 'string'
    || (row.strategy !== 'fast_scalp' && row.strategy !== 'rl_demo' && row.strategy !== 'unified_candidate' && row.strategy !== 'unified_learning_canary')
    || typeof row.modelVersion !== 'string'
    || typeof row.symbol !== 'string'
    || typeof row.timestamp !== 'string'
    || !featureNames.length
    || features.length !== featureNames.length
    || !finite(row.entryPrice)
  ) return null;
  return {
    signalId: row.signalId,
    decisionKey: typeof row.decisionKey === 'string' ? row.decisionKey : undefined,
    strategy: row.strategy,
    modelVersion: row.modelVersion,
    symbol: row.symbol.toUpperCase(),
    timeframe: typeof row.timeframe === 'string' ? row.timeframe : '',
    timestamp: row.timestamp,
    decisionTimestamp: typeof row.decisionTimestamp === 'string' ? row.decisionTimestamp : undefined,
    stateTimestamp: typeof row.stateTimestamp === 'string' ? row.stateTimestamp : undefined,
    labelAvailableAt: typeof row.labelAvailableAt === 'string' ? row.labelAvailableAt : undefined,
    featureNames,
    features,
    rawPrediction: prediction,
    executedAction: action,
    probabilities,
    confidence: finite(row.confidence) && row.confidence >= 0 && row.confidence <= 1
      ? row.confidence
      : undefined,
    entryPrice: row.entryPrice,
    exitPrice: finite(row.exitPrice) ? row.exitPrice : undefined,
    marketReturn: finite(row.marketReturn) ? row.marketReturn : undefined,
    grossReturn: finite(row.grossReturn) ? row.grossReturn : undefined,
    rewardReturn: finite(row.rewardReturn) ? row.rewardReturn : undefined,
    estimatedCostReturn: finite(row.estimatedCostReturn) ? row.estimatedCostReturn : undefined,
    actualCostReturn: finite(row.actualCostReturn) ? row.actualCostReturn : undefined,
    labelDirection: label,
    closedAt: typeof row.closedAt === 'string' ? row.closedAt : undefined,
    maturedAt: typeof row.maturedAt === 'string' ? row.maturedAt : undefined,
    stopLoss: finite(row.stopLoss) && row.stopLoss > 0 ? row.stopLoss : undefined,
    takeProfit: finite(row.takeProfit) && row.takeProfit > 0 ? row.takeProfit : undefined,
    barsHeld: finite(row.barsHeld) && row.barsHeld >= 0 ? Math.trunc(row.barsHeld) : undefined,
    maxFavorableR: finite(row.maxFavorableR) ? row.maxFavorableR : undefined,
    maxAdverseR: finite(row.maxAdverseR) ? row.maxAdverseR : undefined,
    peakToExitGivebackR: finite(row.peakToExitGivebackR) && row.peakToExitGivebackR >= 0
      ? row.peakToExitGivebackR
      : undefined,
    rMultiple: finite(row.rMultiple) ? row.rMultiple : undefined,
    exitReason: typeof row.exitReason === 'string' ? row.exitReason : undefined,
    exitLearningSummary: row.exitLearningSummary && typeof row.exitLearningSummary === 'object' && !Array.isArray(row.exitLearningSummary)
      ? row.exitLearningSummary as Record<string, unknown>
      : undefined,
    sourceModelVersions: row.sourceModelVersions && typeof row.sourceModelVersions === 'object' && !Array.isArray(row.sourceModelVersions)
      ? Object.fromEntries(Object.entries(row.sourceModelVersions as Record<string, unknown>)
          .filter((entry): entry is [string, string] => typeof entry[1] === 'string'))
      : undefined,
    expertBlend: row.expertBlend && typeof row.expertBlend === 'object' && !Array.isArray(row.expertBlend)
      ? row.expertBlend as Record<string, unknown>
      : undefined
  };
}

export async function fetchMatureDemoExperiences(strategy: DemoStrategy, limit = 1_000): Promise<MatureDemoExperience[]> {
  const boundedLimit = Math.max(1, Math.min(2_000, Math.trunc(limit)));
  const query = new URLSearchParams({ strategy, limit: String(boundedLimit) });
  const response = await fetch(`${apiBase()}/v1/experiences/demo/training?${query.toString()}`, {
    headers: { 'x-internal-secret': secret() },
    signal: AbortSignal.timeout(60_000)
  });
  const data = await parseEnvelope<unknown>(response);
  const records = Array.isArray(data)
    ? data
    : data && typeof data === 'object' && Array.isArray((data as Record<string, unknown>).experiences)
      ? (data as Record<string, unknown>).experiences as unknown[]
      : [];
  return records.flatMap((value) => {
    const normalized = normalizeExperience(value);
    return normalized ? [normalized] : [];
  });
}

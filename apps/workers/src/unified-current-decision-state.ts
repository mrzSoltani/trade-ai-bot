import {
  FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION,
  NEXT_OPEN_FILL_POLICY
} from './bounded-expert-coordinator';
import { UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION } from './unified-market-training';

export const UNIFIED_CURRENT_DECISION_STATE_CONTRACT_VERSION =
  'unified-current-decision-state-v1' as const;
export const UNIFIED_CURRENT_COST_MODEL_VERSION =
  'spread_plus_max_25pct_spread_3pct_risk_v1' as const;

export type UnifiedCurrentDecisionState = {
  contractVersion: typeof UNIFIED_CURRENT_DECISION_STATE_CONTRACT_VERSION;
  symbol: string;
  timeframe: 'M1';
  timestamp: string;
  eventTime: string;
  availableTime: string;
  horizonMinutes: 5 | 15 | 30;
  featureNames: string[];
  features: number[];
  row: Record<string, unknown>;
  recentRows: Record<string, unknown>[];
  decisionPrice: number;
  riskDistance: number;
  targetDistance: number;
  transactionCost: number;
  minimumRiskReward: number;
  stateVersion: string;
  featureSetVersion: string;
  datasetVersion: string;
  manifestId: string;
  labelContractVersion: typeof UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION;
  fillPolicy: typeof NEXT_OPEN_FILL_POLICY;
  costModelVersion: typeof UNIFIED_CURRENT_COST_MODEL_VERSION;
  feedbackContractVersion: typeof FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION;
  feedbackMaturityAt: string;
};

type UnifiedDecisionDatasetEnvelope = {
  success?: boolean;
  data?: {
    datasetVersion?: unknown;
    featureNames?: unknown;
    manifest?: unknown;
    rows?: unknown;
  };
};

type UnifiedDecisionDataset = NonNullable<UnifiedDecisionDatasetEnvelope['data']>;
type DatasetCacheEntry = {
  expiresAt: number;
  promise: Promise<UnifiedDecisionDataset | null>;
};

const datasetCache = new Map<string, DatasetCacheEntry>();
const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000')
  .replace(/\/$/, '');
const internalSecret = (): string => process.env.API_INTERNAL_SECRET
  ?? 'change_me_internal_secret_please_change';
const record = (value: unknown): Record<string, unknown> =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};
const finite = (value: unknown): number | null => {
  if (
    value === null
    || value === undefined
    || value === ''
    || typeof value === 'boolean'
  ) return null;
  const parsed = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(parsed) ? parsed : null;
};
const exactIso = (value: unknown): string | null => {
  const parsed = new Date(String(value ?? ''));
  return Number.isFinite(parsed.getTime()) ? parsed.toISOString() : null;
};
const exactContractText = (value: unknown, maximum = 512): string | null => {
  const text = String(value ?? '').trim();
  return text
    && text.length <= maximum
    && /^[A-Za-z0-9_.:+/-]+$/.test(text)
    ? text
    : null;
};
const cacheTtlMs = (): number => Math.max(
  120_000,
  Math.min(
    300_000,
    (Number.parseInt(
      process.env.UNIFIED_CURRENT_DECISION_CACHE_SECONDS
        ?? process.env.SPECIALIST_DECISION_CONTRACT_CACHE_SECONDS
        ?? '120',
      10
    ) || 45) * 1_000
  )
);

/**
 * One process-local, single-flight Unified inference slice shared by every
 * current Shadow expert. The limit and query contract deliberately match the
 * live Unified coordinator so the API's own single-flight/TTL cache can reuse
 * an overlapping build as well.
 */
async function unifiedInferenceDataset(
  symbol: string,
  horizonMinutes: 5 | 15 | 30
): Promise<UnifiedDecisionDataset | null> {
  const key = `${symbol}:${horizonMinutes}`;
  const cached = datasetCache.get(key);
  if (cached && cached.expiresAt > Date.now()) return cached.promise;
  const query = new URLSearchParams({
    limit: '100',
    symbol,
    horizonMinutes: String(horizonMinutes),
    includeUnlabeled: 'true'
  });
  const promise = (async (): Promise<UnifiedDecisionDataset | null> => {
    const response = await fetch(
      `${apiBase()}/v1/research/datasets/unified-market?${query.toString()}`,
      {
        headers: { 'x-internal-secret': internalSecret() },
        signal: AbortSignal.timeout(90_000)
      }
    );
    const contentLength = Number.parseInt(
      response.headers.get('content-length') ?? '0',
      10
    );
    if (Number.isFinite(contentLength) && contentLength > 32 * 1024 * 1024) {
      return null;
    }
    const envelope = await response.json().catch(() => null) as
      UnifiedDecisionDatasetEnvelope | null;
    return response.ok && envelope?.success === true && envelope.data
      ? envelope.data
      : null;
  })();
  const entry: DatasetCacheEntry = {
    // An in-flight build is protected from duplicate callers until its own
    // 90-second abort settles. Freshness TTL begins only after completion;
    // otherwise an 80-second cold build would leave merely 40 seconds of a
    // nominal 120-second cache and rebuild on the next 60-second cycle.
    expiresAt: Number.POSITIVE_INFINITY,
    promise
  };
  datasetCache.set(key, entry);
  while (datasetCache.size > 12) {
    const oldest = datasetCache.keys().next().value as string | undefined;
    if (!oldest) break;
    datasetCache.delete(oldest);
  }
  void promise.then((dataset) => {
    if (datasetCache.get(key) !== entry) return;
    if (dataset) {
      entry.expiresAt = Date.now() + cacheTtlMs();
    } else {
      datasetCache.delete(key);
    }
  }).catch(() => {
    if (datasetCache.get(key) === entry) datasetCache.delete(key);
  });
  return promise;
}

/**
 * Return the newest complete, real Unified row at or before an upper clock.
 * No feature, fill, price, risk, target, cost or lineage field is estimated.
 * Any missing/ambiguous/drifted field fails closed with null.
 */
export async function getUnifiedCurrentDecisionState(
  symbol: string,
  horizonMinutes: 5 | 15 | 30,
  upperBoundTimestamp: string,
  options: { waitTimeoutMs?: number } = {}
): Promise<UnifiedCurrentDecisionState | null> {
  const normalizedSymbol = symbol.trim().toUpperCase();
  const upperBound = exactIso(upperBoundTimestamp);
  if (!normalizedSymbol || !upperBound) return null;
  const datasetPromise = unifiedInferenceDataset(
    normalizedSymbol,
    horizonMinutes
  );
  const configuredWait = options.waitTimeoutMs;
  const waitTimeoutMs = configuredWait === undefined
    ? 90_000
    : Math.max(100, Math.min(90_000, Math.trunc(configuredWait)));
  let waitTimer: NodeJS.Timeout | undefined;
  const dataset = await Promise.race([
    datasetPromise,
    new Promise<null>((resolve) => {
      waitTimer = setTimeout(() => resolve(null), waitTimeoutMs);
      waitTimer.unref?.();
    })
  ]).finally(() => {
    if (waitTimer) clearTimeout(waitTimer);
  });
  if (!dataset) return null;
  const manifest = record(dataset.manifest);
  const datasetVersion = exactContractText(dataset.datasetVersion);
  const manifestId = exactContractText(manifest.manifestId);
  const stateVersion = exactContractText(manifest.stateVersion);
  const featureSetVersion = exactContractText(manifest.featureSetVersion);
  if (
    !datasetVersion
    || !manifestId
    || !stateVersion
    || !featureSetVersion
    || manifest.labelContractVersion !== UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION
    || manifest.costModelVersion !== UNIFIED_CURRENT_COST_MODEL_VERSION
    || finite(manifest.horizonMinutes) !== horizonMinutes
  ) return null;
  const featureNames = (Array.isArray(dataset.featureNames)
    ? dataset.featureNames
    : Array.isArray(manifest.featureNames)
      ? manifest.featureNames
      : []).flatMap((value) => {
    const text = exactContractText(value, 240);
    return text ? [text] : [];
  });
  if (!featureNames.length || new Set(featureNames).size !== featureNames.length) {
    return null;
  }
  const rows = Array.isArray(dataset.rows) ? dataset.rows : [];
  const eligible = rows.flatMap((value) => {
    const row = record(value);
    const timestamp = exactIso(row.timestamp);
    const eventTime = exactIso(row.eventTime);
    const availableTime = exactIso(row.availableTime);
    return String(row.symbol ?? '').trim().toUpperCase() === normalizedSymbol
      && String(row.timeframe ?? '').trim().toUpperCase() === 'M1'
      && timestamp !== null
      && eventTime !== null
      && availableTime === timestamp
      && Date.parse(timestamp) <= Date.parse(upperBound)
      && Date.parse(timestamp) - Date.parse(eventTime) === 60_000
      && finite(row.horizonMinutes) === horizonMinutes
      ? [{ row, timestamp, eventTime, availableTime }]
      : [];
  }).sort((left, right) => Date.parse(left.timestamp) - Date.parse(right.timestamp));
  const selected = eligible.at(-1);
  if (
    !selected
    || eligible.filter((item) => item.timestamp === selected.timestamp).length !== 1
  ) return null;
  const features = Array.isArray(selected.row.features)
    ? selected.row.features.map(finite)
    : [];
  const decisionPrice = finite(selected.row.price);
  const riskDistance = finite(selected.row.riskDistance);
  const targetDistance = finite(selected.row.targetDistance);
  const transactionCost = finite(selected.row.transactionCost);
  const minimumRiskReward = Math.max(
    2,
    Number.parseFloat(process.env.MINIMUM_EFFECTIVE_RISK_REWARD ?? '2') || 2
  );
  if (
    features.length !== featureNames.length
    || features.some((value) => value === null)
    || decisionPrice === null || decisionPrice <= 0
    || riskDistance === null || riskDistance <= 0
    || targetDistance === null
    || targetDistance < riskDistance * minimumRiskReward
    || transactionCost === null || transactionCost < 0
    || exactContractText(selected.row.stateVersion) !== stateVersion
  ) return null;
  return {
    contractVersion: UNIFIED_CURRENT_DECISION_STATE_CONTRACT_VERSION,
    symbol: normalizedSymbol,
    timeframe: 'M1',
    timestamp: selected.timestamp,
    eventTime: selected.eventTime,
    availableTime: selected.availableTime,
    horizonMinutes,
    featureNames,
    features: features as number[],
    row: selected.row,
    recentRows: eligible.map((item) => item.row),
    decisionPrice,
    riskDistance,
    targetDistance,
    transactionCost,
    minimumRiskReward,
    stateVersion,
    featureSetVersion,
    datasetVersion,
    manifestId,
    labelContractVersion: UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
    fillPolicy: NEXT_OPEN_FILL_POLICY,
    costModelVersion: UNIFIED_CURRENT_COST_MODEL_VERSION,
    feedbackContractVersion: FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION,
    feedbackMaturityAt: new Date(
      Date.parse(selected.timestamp) + horizonMinutes * 60_000
    ).toISOString()
  };
}

import { executeTradingSignal } from './trading-execution';

type ApiEnvelope<T> = { success?: boolean; data?: T; error?: string | null };
export type ModelVersion = { modelVersion: string; modelType: string; featureSet: string[]; status: string };
type InferenceRow = {
  timestamp: string;
  symbol: string;
  price: number;
  atr: number;
  spreadPoints: number;
  estimatedTotalCostReturn?: number;
  candle: { open: number; high: number; low: number; close: number };
  features: number[];
};
type Dataset = { featureNames: string[]; rows: InferenceRow[] };
type Prediction = {
  model_version: string;
  prediction: -1 | 0 | 1;
  confidence: number;
  probabilities: Record<string, number>;
  features_used: number;
  decision_threshold?: number;
  abstained?: boolean;
};
type NewsCluster = {
  affectedSymbols?: string[];
  expectedBias?: Record<string, string>;
  confidence?: number;
  impactLevel?: string;
  conflicting?: boolean;
  lastSeenAt?: string | null;
};
type EconomicEvent = { currency?: string; impactLevel?: string; scheduledAt?: string | null };
type GeneratedSignal = { signal_id: string; direction: 'buy' | 'sell' | 'wait' | 'no_trade'; confidence: number };
export type InferenceCycleResult = { symbol: string; status: 'predicted' | 'skipped' | 'failed'; detail: string; prediction?: number; confidence?: number; modelVersion?: string };

const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const inferenceBase = (): string => (process.env.MODEL_INFERENCE_URL ?? 'http://localhost:5003').replace(/\/$/, '');
const internalSecret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const clamp = (value: number): number => Math.max(-1, Math.min(1, value));
const finite = (value: unknown, fallback = 0): number => typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const impactWeight = (value: unknown): number => value === 'high' ? 1 : value === 'medium' ? .6 : .3;
const biasValue = (value: unknown): number => value === 'bullish' ? 1 : value === 'bearish' ? -1 : 0;
const ageSeconds = (value: string | null | undefined): number | undefined => {
  if (!value) return undefined;
  const timestamp = new Date(value).getTime();
  return Number.isFinite(timestamp) ? Math.max(0, (Date.now() - timestamp) / 1_000) : undefined;
};
const symbolCurrencies: Record<string, string[]> = {
  EURUSD: ['EUR', 'USD'],
  GBPUSD: ['GBP', 'USD'],
  USDJPY: ['USD', 'JPY'],
  XAUUSD: ['XAU', 'USD'],
  DJIUSD: ['USD']
};
const legacyExecutionLocked = (): boolean => (process.env.LEGACY_EXECUTION_LOCK ?? 'true').toLowerCase() === 'true';

async function getApi<T>(path: string, internal = false): Promise<T> {
  const response = await fetch(`${apiBase()}/v1${path}`, {
    headers: internal ? { 'x-internal-secret': internalSecret() } : undefined,
    signal: AbortSignal.timeout(90_000)
  });
  const payload = await response.json().catch(() => null) as ApiEnvelope<T> | null;
  if (!response.ok || !payload?.success || payload.data === undefined) throw new Error(payload?.error ?? `API_HTTP_${response.status}`);
  return payload.data;
}

async function postApi<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(`${apiBase()}/v1${path}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'x-internal-secret': internalSecret() },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(90_000)
  });
  const payload = await response.json().catch(() => null) as ApiEnvelope<T> | null;
  if (!response.ok || !payload?.success || payload.data === undefined) throw new Error(payload?.error ?? `API_HTTP_${response.status}`);
  return payload.data;
}

function technicalScore(features: number[]): number {
  const rsiCentered = finite(features[0]);
  const emaSpread = finite(features[4]);
  const macdHistogram = finite(features[7]);
  const return4 = finite(features[13]);
  return clamp(
    (.15 * rsiCentered)
    + (.40 * Math.tanh(emaSpread))
    + (.30 * Math.tanh(macdHistogram * 2))
    + (.15 * Math.tanh(return4 * 500))
  );
}

function regimeScore(features: number[], direction: number): number {
  const trend = finite(features[34]);
  const range = finite(features[35]);
  const highVolatility = finite(features[36]);
  const lowVolatility = finite(features[37]);
  const reliability = (trend * 1) + (range * .35) + (highVolatility * .55) + (lowVolatility * .25);
  return clamp(Math.sign(direction) * Math.min(1, Math.abs(direction)) * reliability);
}

function newsContext(symbol: string, clusters: NewsCluster[]): { score: number; confidence: number; conflicting: boolean; count: number } {
  const cutoff = Date.now() - (Math.max(1, Number.parseInt(process.env.NEWS_CONTEXT_LOOKBACK_HOURS ?? '24', 10) || 24) * 60 * 60 * 1000);
  const relevant = clusters.filter((cluster) => {
    const seenAt = cluster.lastSeenAt ? new Date(cluster.lastSeenAt).getTime() : 0;
    return seenAt >= cutoff && (cluster.affectedSymbols ?? []).includes(symbol);
  });
  let weighted = 0;
  let totalWeight = 0;
  let confidence = 0;
  for (const cluster of relevant) {
    const clusterConfidence = finite(cluster.confidence);
    const weight = impactWeight(cluster.impactLevel) * clusterConfidence;
    weighted += biasValue(cluster.expectedBias?.[symbol]) * weight;
    totalWeight += weight;
    confidence = Math.max(confidence, clusterConfidence);
  }
  return {
    score: totalWeight > 0 ? clamp(weighted / totalWeight) : 0,
    confidence,
    conflicting: relevant.some((cluster) => cluster.conflicting === true),
    count: relevant.length
  };
}

function hasNewsBlackout(symbol: string, events: EconomicEvent[]): boolean {
  const currencies = symbolCurrencies[symbol] ?? [];
  const before = Math.max(0, Number.parseInt(process.env.NEWS_BLACKOUT_BEFORE_MINUTES ?? '15', 10) || 15) * 60_000;
  const after = Math.max(0, Number.parseInt(process.env.NEWS_BLACKOUT_AFTER_MINUTES ?? '15', 10) || 15) * 60_000;
  const now = Date.now();
  return events.some((event) => {
    if (event.impactLevel !== 'high' || !currencies.includes(String(event.currency ?? '').toUpperCase()) || !event.scheduledAt) return false;
    const scheduledAt = new Date(event.scheduledAt).getTime();
    return Number.isFinite(scheduledAt) && scheduledAt >= now - after && scheduledAt <= now + before;
  });
}

export function selectPeriodicInferenceModel(
  shadowCandidate: ModelVersion | null,
  executionCandidate: ModelVersion | null
): ModelVersion | null {
  return executionCandidate ?? shadowCandidate;
}

async function latestPeriodicModelVersion(): Promise<ModelVersion | null> {
  const [shadowCandidate, executionCandidate] = await Promise.all([
    getApi<ModelVersion | null>('/models/latest?modelType=technical_direction_model&allowTrained=true'),
    getApi<ModelVersion | null>('/models/latest?modelType=technical_direction_model&allowTrained=false')
  ]);
  return selectPeriodicInferenceModel(shadowCandidate, executionCandidate);
}

export async function runModelInference(modelVersionOverride?: string): Promise<InferenceCycleResult[]> {
  if ((process.env.MODEL_SHADOW_INFERENCE_ENABLED ?? 'true').toLowerCase() !== 'true') return [];
  const [dataset, clustersPayload, eventsPayload, latest] = await Promise.all([
    getApi<Dataset>('/research/datasets/technical-inference?limit=1000', true),
    getApi<{ clusters?: NewsCluster[] }>('/reports/news-clusters?limit=30').catch(() => ({ clusters: [] })),
    getApi<{ events?: EconomicEvent[] }>('/reports/economic-events?limit=30').catch(() => ({ events: [] })),
    modelVersionOverride ? Promise.resolve(null) : latestPeriodicModelVersion()
  ]);
  const modelVersion = modelVersionOverride ?? latest?.modelVersion;
  if (!modelVersion) return [{ symbol: 'ALL', status: 'skipped', detail: 'NO_SHADOW_MODEL_AVAILABLE' }];
  const executionModelStatus = !modelVersionOverride && (latest?.status === 'approved' || latest?.status === 'deployed')
    ? latest.status
    : null;
  const expectedFeatures = latest?.featureSet;
  if (expectedFeatures?.length && expectedFeatures.join('\u001f') !== dataset.featureNames.join('\u001f')) {
    return [{ symbol: 'ALL', status: 'failed', detail: 'MODEL_FEATURE_SET_MISMATCH', modelVersion }];
  }
  const bySymbol = new Map<string, InferenceRow>();
  for (const row of dataset.rows) {
    if (row && typeof row.symbol === 'string' && Array.isArray(row.features) && row.features.length === dataset.featureNames.length) bySymbol.set(row.symbol, row);
  }
  const results: InferenceCycleResult[] = [];
  for (const [symbol, row] of bySymbol) {
    try {
      // The unified coordinator owns the paper ledger during the redesign.
      // Do not let the older M15 loop mark or open its positions with a
      // different timeframe/label contract.
      if (!legacyExecutionLocked() && row.candle && Number.isFinite(row.spreadPoints)) {
        await postApi('/paper/mark', {
          symbol,
          timestamp: row.timestamp,
          open: row.candle.open,
          high: row.candle.high,
          low: row.candle.low,
          close: row.candle.close,
          spreadPoints: row.spreadPoints
        }).catch(() => null);
      }
      const response = await fetch(`${inferenceBase()}/predict/technical`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          model_version: modelVersion,
          model_type: 'technical_direction_model',
          features: row.features,
          feature_names: dataset.featureNames,
          timestamp: row.timestamp,
          symbol,
          timeframe: 'M15'
        }),
        signal: AbortSignal.timeout(30_000)
      });
      const prediction = await response.json().catch(() => null) as Prediction | { detail?: string } | null;
      if (!response.ok || !prediction || !('probabilities' in prediction)) throw new Error(`INFERENCE_HTTP_${response.status}:${String((prediction as { detail?: string } | null)?.detail ?? 'UNKNOWN')}`);
      const probabilityUp = finite(prediction.probabilities['1']);
      const probabilityDown = finite(prediction.probabilities['-1']);
      const probabilityNoTrade = finite(prediction.probabilities['0']);
      const executionEligible = executionModelStatus !== null;
      const recorded = await postApi<{ created?: boolean }>('/models/predictions', {
        modelVersion,
        modelType: 'technical_direction_model',
        symbol,
        timeframe: 'M15',
        timestamp: row.timestamp,
        horizon: '1h',
        prediction: prediction.prediction,
        probabilityUp,
        probabilityDown,
        probabilityNoTrade,
        confidence: prediction.confidence,
        featuresUsed: prediction.features_used,
        metadata: {
          source: 'supervised_technical',
          researchOnly: !executionEligible,
          shadowOnly: !executionEligible,
          executionEligible,
          modelStatus: latest?.status ?? 'training_override',
          timestampSemantics: 'completed_candle_close',
          entryPrice: row.price,
          atr: row.atr,
          spreadPoints: row.spreadPoints,
          estimatedTotalCostReturn: finite(row.estimatedTotalCostReturn),
          edgeReturn: finite(row.estimatedTotalCostReturn),
          decisionThreshold: finite(prediction.decision_threshold),
          abstained: prediction.abstained === true
        }
      });
      if (recorded.created === false) {
        results.push({ symbol, status: 'skipped', detail: 'PREDICTION_ALREADY_RECORDED', prediction: prediction.prediction, confidence: prediction.confidence, modelVersion });
        continue;
      }
      // Keep the legacy M15 classifier available as an auditable challenger,
      // but do not let it create Signal records while the shared-state
      // coordinator owns the paper ledger. This prevents dashboards and
      // feedback jobs from mixing two incompatible decision contracts.
      if (legacyExecutionLocked()) {
        results.push({ symbol, status: 'predicted', detail: 'LEGACY_STANDARD_SHADOW_ONLY_UNIFIED_COORDINATOR_ONLY', prediction: prediction.prediction, confidence: prediction.confidence, modelVersion });
        continue;
      }
      const modelScore = clamp(probabilityUp - probabilityDown);
      const technical = technicalScore(row.features);
      const news = newsContext(symbol, clustersPayload.clusters ?? []);
      const blackout = hasNewsBlackout(symbol, eventsPayload.events ?? []);
      const aiTradePermission = blackout || news.conflicting
        ? 'wait_for_confirmation'
        : news.count > 0 && news.confidence < .6
          ? 'alert_only'
          : 'eligible_after_risk_check';
      const consensus = 1 - Math.min(1, Math.abs(modelScore - technical) / 2);
      const confidence = Math.max(0, Math.min(1, prediction.confidence * (.75 + (.25 * consensus))));
      const reasons = [
        `MODEL_CLASS_${prediction.prediction}`,
        `MODEL_PROBABILITIES_UP_${probabilityUp.toFixed(4)}_FLAT_${probabilityNoTrade.toFixed(4)}_DOWN_${probabilityDown.toFixed(4)}`,
        news.count ? `NEWS_CLUSTERS_${news.count}` : 'NO_RECENT_RELEVANT_NEWS_CLUSTER',
        blackout ? 'HIGH_IMPACT_NEWS_BLACKOUT' : 'NO_ACTIVE_NEWS_BLACKOUT',
        executionEligible ? `MODEL_${executionModelStatus.toUpperCase()}_FOR_GATED_EXECUTION` : 'SHADOW_MODEL_NOT_APPROVED_FOR_EXECUTION'
      ];
      const signal = await postApi<GeneratedSignal>('/signals/generate', {
        symbol,
        timeframe: 'M15',
        technicalScore: technical,
        newsScore: news.score,
        macroScore: 0,
        regimeScore: regimeScore(row.features, modelScore),
        riskScore: blackout ? -1 : 0,
        modelPredictionScore: modelScore,
        confidence,
        aiTradePermission,
        reasons,
        sourceModelVersions: { technicalDirection: modelVersion }
      });
      if (!legacyExecutionLocked() && (process.env.PAPER_TRADING_ENABLED ?? 'true').toLowerCase() === 'true' && (signal.direction === 'buy' || signal.direction === 'sell')) {
        await postApi('/paper/open', {
          decisionKey: `legacy:${modelVersion}:${symbol}:${row.timestamp}`,
          signalId: signal.signal_id,
          symbol,
          direction: signal.direction,
          timestamp: row.timestamp,
          price: row.price,
          atr: row.atr,
          spreadPoints: row.spreadPoints,
          confidence: signal.confidence,
          modelVersions: { technicalDirection: modelVersion }
        });
      }
      let executionDetail = executionEligible ? 'NO_DIRECTIONAL_SIGNAL' : 'SHADOW_ONLY';
      if (executionEligible && (signal.direction === 'buy' || signal.direction === 'sell')) {
        const newestNewsTimestamp = (clustersPayload.clusters ?? [])
          .filter((cluster) => (cluster.affectedSymbols ?? []).includes(symbol))
          .map((cluster) => cluster.lastSeenAt)
          .filter((timestamp): timestamp is string => typeof timestamp === 'string')
          .sort()
          .at(-1);
        const execution = await executeTradingSignal({
          signalId: signal.signal_id,
          symbol,
          direction: signal.direction,
          confidence: signal.confidence,
          prediction: prediction.prediction,
          atr: row.atr,
          signalTimestamp: row.timestamp,
          modelVersion,
          modelStatus: executionModelStatus,
          isNewsBlackout: blackout,
          newsDataAgeSeconds: ageSeconds(newestNewsTimestamp)
        });
        executionDetail = `EXECUTION_${execution.status.toUpperCase()}${execution.reasons.length ? `:${execution.reasons.join(',')}` : ''}`;
      }
      results.push({ symbol, status: 'predicted', detail: executionDetail, prediction: prediction.prediction, confidence, modelVersion });
    } catch (error) {
      results.push({ symbol, status: 'failed', detail: error instanceof Error ? error.message : 'INFERENCE_ERROR', modelVersion });
    }
  }
  return results;
}

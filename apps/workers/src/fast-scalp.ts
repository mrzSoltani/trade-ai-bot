import { executeTradingSignal } from './trading-execution';
import { buildFastScalpFeature, FAST_SCALP_FEATURE_NAMES, type FastScalpSample } from './fast-scalp-features';
import { recordDemoExperience } from './demo-experience';

type ApiEnvelope<T> = { success?: boolean; data?: T; error?: string | null };
type ModelVersion = { modelVersion: string; modelType: string; featureSet?: string[]; status: string; explorationOnly?: boolean; qualifiedForLive?: boolean };
type Prediction = { prediction: -1 | 0 | 1; confidence: number; probabilities: Record<string, number>; features_used?: number; decision_threshold?: number; abstained?: boolean };
type NewsCluster = { affectedSymbols?: string[]; expectedBias?: Record<string, string>; confidence?: number; impactLevel?: string; conflicting?: boolean; lastSeenAt?: string | null };
type EconomicEvent = { currency?: string; impactLevel?: string; scheduledAt?: string | null };
type GeneratedSignal = { signal_id: string; direction: 'buy' | 'sell' | 'wait' | 'no_trade'; confidence: number };
type FastCycleResult = { symbol: string; status: 'predicted' | 'skipped' | 'failed'; detail: string; prediction?: number; confidence?: number; modelVersion?: string };

const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const tradingBase = (): string => (process.env.TRADING_ENGINE_URL ?? 'http://localhost:5002').replace(/\/$/, '');
const inferenceBase = (): string => (process.env.MODEL_INFERENCE_URL ?? 'http://localhost:5003').replace(/\/$/, '');
const secret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const symbols = (): string[] => (process.env.TRADE_SYMBOLS ?? 'EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD').split(',').map((value) => value.trim().toUpperCase()).filter(Boolean);
const openingSeconds = (): number => Math.max(1, Math.min(20, Number.parseInt(process.env.FAST_SCALP_OPENING_SECONDS ?? '5', 10) || 5));
const demoExplorationConfigured = (): boolean =>
  (process.env.FAST_SCALP_DEMO_EXPLORATION_ENABLED ?? 'false').toLowerCase() === 'true'
  && (process.env.TRADING_MODE ?? 'demo').toLowerCase() === 'demo'
  && (process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() !== 'true';
const configuredDemo = (): boolean =>
  (process.env.TRADING_MODE ?? 'demo').toLowerCase() === 'demo'
  && (process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() !== 'true';
const demoUnrestrictedConfigured = (): boolean => configuredDemo()
  && (process.env.DEMO_UNRESTRICTED_EXECUTION_ENABLED ?? 'false').toLowerCase() === 'true';
const legacyExecutionLocked = (): boolean => (process.env.LEGACY_EXECUTION_LOCK ?? 'true').toLowerCase() === 'true';
const demoExplorationRate = (): number => Math.max(0, Math.min(1, Number.parseFloat(process.env.FAST_SCALP_DEMO_EXPLORATION_RATE ?? '.25') || 0));
const demoMinimumDirectionalConfidence = (): number => {
  const parsed = Number.parseFloat(process.env.FAST_SCALP_DEMO_MIN_DIRECTIONAL_CONFIDENCE ?? '.45');
  return Math.max(0, Math.min(1, Number.isFinite(parsed) ? parsed : .45));
};
const finite = (value: unknown, fallback = 0): number => typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const clamp = (value: number): number => Math.max(-1, Math.min(1, value));
const impactWeight = (value: unknown): number => value === 'high' ? 1 : value === 'medium' ? .6 : .3;
const biasValue = (value: unknown): number => value === 'bullish' ? 1 : value === 'bearish' ? -1 : 0;
const symbolCurrencies: Record<string, string[]> = { EURUSD: ['EUR', 'USD'], GBPUSD: ['GBP', 'USD'], USDJPY: ['USD', 'JPY'], XAUUSD: ['XAU', 'USD'], DJIUSD: ['USD'] };
const lastProcessedMinute = new Map<string, number>();
let running = false;
let noModelNoticeAt = 0;
let modelLookupErrorNoticeAt = 0;
let modelCache: ModelVersion | null = null;
let modelCacheExpiresAt = 0;
let modelCacheInitialized = false;

export type FastScalpDemoTransientReset = {
  applied: boolean;
  processedMinuteMarkersCleared: number;
  modelCacheCleared: boolean;
  notificationThrottlesCleared: number;
  activeCyclePreserved: boolean;
};

/**
 * Clear only retry/deduplication state held in this worker process.
 *
 * Broker orders, API Signal/Execution records and the durable MT5 execution
 * ledger are intentionally outside this hook.  Refuse to mutate the maps
 * while a cycle is in flight so a reset cannot create a second random-id
 * legacy Fast signal for the same candle.
 */
export function resetFastScalpDemoTransientState(): FastScalpDemoTransientReset {
  if (running) {
    return {
      applied: false,
      processedMinuteMarkersCleared: 0,
      modelCacheCleared: false,
      notificationThrottlesCleared: 0,
      activeCyclePreserved: true
    };
  }
  const processedMinuteMarkersCleared = lastProcessedMinute.size;
  const notificationThrottlesCleared = Number(noModelNoticeAt > 0)
    + Number(modelLookupErrorNoticeAt > 0);
  const modelCacheCleared = modelCacheInitialized
    || modelCache !== null
    || modelCacheExpiresAt > 0;
  lastProcessedMinute.clear();
  noModelNoticeAt = 0;
  modelLookupErrorNoticeAt = 0;
  modelCache = null;
  modelCacheExpiresAt = 0;
  modelCacheInitialized = false;
  return {
    applied: true,
    processedMinuteMarkersCleared,
    modelCacheCleared,
    notificationThrottlesCleared,
    activeCyclePreserved: false
  };
}

async function readJson<T>(response: Response): Promise<T> {
  const payload = await response.json().catch(() => null) as T | { detail?: unknown; error?: unknown } | null;
  if (!response.ok || payload === null) {
    const value = payload && typeof payload === 'object' ? payload as Record<string, unknown> : {};
    throw new Error(String(value.detail ?? value.error ?? `HTTP_${response.status}`));
  }
  return payload as T;
}
async function getApi<T>(path: string, internal = false): Promise<T> {
  const response = await fetch(`${apiBase()}/v1${path}`, { headers: internal ? { 'x-internal-secret': secret() } : undefined, signal: AbortSignal.timeout(30_000) });
  const envelope = await readJson<ApiEnvelope<T>>(response);
  if (!envelope.success || envelope.data === undefined) throw new Error(envelope.error ?? 'API_RESPONSE_INVALID');
  return envelope.data;
}
async function postApi<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(`${apiBase()}/v1${path}`, { method: 'POST', headers: { 'content-type': 'application/json', 'x-internal-secret': secret() }, body: JSON.stringify(body), signal: AbortSignal.timeout(30_000) });
  const envelope = await readJson<ApiEnvelope<T>>(response);
  if (!envelope.success || envelope.data === undefined) throw new Error(envelope.error ?? 'API_RESPONSE_INVALID');
  return envelope.data;
}
async function fastData(symbol: string): Promise<FastScalpSample[]> {
  const query = new URLSearchParams({ symbol, limit: '100', opening_seconds: String(openingSeconds()), include_current: 'true', include_history_opening: 'false' });
  const response = await fetch(`${tradingBase()}/fast-scalp/data?${query.toString()}`, { signal: AbortSignal.timeout(30_000) });
  return readJson<FastScalpSample[]>(response);
}
async function latestModel(): Promise<ModelVersion | null> {
  const allowRejected = demoExplorationConfigured() ? '&allowRejectedExploration=true' : '';
  return getApi<ModelVersion | null>(`/models/latest?modelType=entry_decision_model&allowTrained=true${allowRejected}`, true);
}
async function latestModelCached(): Promise<ModelVersion | null> {
  const now = Date.now();
  if (modelCacheInitialized && now < modelCacheExpiresAt) return modelCache;
  try {
    const model = await latestModel();
    modelCache = model;
    modelCacheInitialized = true;
    // A missing model is cached briefly to avoid hammering MongoDB every
    // two-second cycle, while a deployed model is refreshed quickly enough
    // for an approval/deployment change to take effect in the same minute.
    modelCacheExpiresAt = now + (model ? 10_000 : 30_000);
    return model;
  } catch (error) {
    modelCache = null;
    modelCacheInitialized = true;
    modelCacheExpiresAt = now + 5_000;
    throw error;
  }
}
function newsContext(symbol: string, clusters: NewsCluster[]): { score: number; confidence: number; conflicting: boolean } {
  const cutoff = Date.now() - (Math.max(1, Number.parseInt(process.env.NEWS_CONTEXT_LOOKBACK_HOURS ?? '24', 10) || 24) * 3_600_000);
  const relevant = clusters.filter((cluster) => (cluster.affectedSymbols ?? []).includes(symbol) && (!cluster.lastSeenAt || new Date(cluster.lastSeenAt).getTime() >= cutoff));
  let weighted = 0; let total = 0; let confidence = 0;
  for (const cluster of relevant) {
    const weight = impactWeight(cluster.impactLevel) * finite(cluster.confidence);
    weighted += biasValue(cluster.expectedBias?.[symbol]) * weight;
    total += weight;
    confidence = Math.max(confidence, finite(cluster.confidence));
  }
  return { score: total > 0 ? clamp(weighted / total) : 0, confidence, conflicting: relevant.some((cluster) => cluster.conflicting === true) };
}
function blackout(symbol: string, events: EconomicEvent[]): boolean {
  const currencies = symbolCurrencies[symbol] ?? [];
  const before = Math.max(0, Number.parseInt(process.env.NEWS_BLACKOUT_BEFORE_MINUTES ?? '15', 10) || 15) * 60_000;
  const after = Math.max(0, Number.parseInt(process.env.NEWS_BLACKOUT_AFTER_MINUTES ?? '15', 10) || 15) * 60_000;
  const now = Date.now();
  return events.some((event) => {
    if (event.impactLevel !== 'high' || !currencies.includes(String(event.currency ?? '').toUpperCase()) || !event.scheduledAt) return false;
    const at = new Date(event.scheduledAt).getTime();
    return Number.isFinite(at) && at >= now - after && at <= now + before;
  });
}
function technicalScore(features: number[]): number {
  return clamp((.25 * finite(features[0])) + (.35 * Math.tanh(finite(features[4]))) + (.25 * Math.tanh(finite(features[24]))) + (.15 * Math.tanh(finite(features[10]) * 4)));
}
function regimeScore(features: number[], direction: number): number {
  const reliability = finite(features[35]) + (.35 * finite(features[36])) + (.55 * finite(features[37]));
  return clamp(Math.sign(direction) * Math.min(1, reliability));
}

/** A restart-stable exploration sample derived from model, symbol and minute. */
export function shouldSampleFastScalpDemoExploration(key: string, rate: number): boolean {
  const boundedRate = Math.max(0, Math.min(1, Number.isFinite(rate) ? rate : 0));
  if (boundedRate <= 0) return false;
  if (boundedRate >= 1) return true;
  let hash = 2166136261;
  for (let index = 0; index < key.length; index += 1) {
    hash ^= key.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0) / 4_294_967_296 < boundedRate;
}

export function selectFastScalpDemoExplorationAction(
  prediction: -1 | 0 | 1,
  probabilityUp: number,
  probabilityDown: number,
  minimumDirectionalConfidence: number
): -1 | 0 | 1 {
  if (prediction === 1 || prediction === -1) return prediction;
  const up = Math.max(0, Math.min(1, finite(probabilityUp)));
  const down = Math.max(0, Math.min(1, finite(probabilityDown)));
  const minimum = Math.max(0, Math.min(1, finite(minimumDirectionalConfidence)));
  if (Math.max(up, down) < minimum) return 0;
  return up >= down ? 1 : -1;
}

export async function runFastScalpInference(): Promise<FastCycleResult[]> {
  if ((process.env.FAST_SCALP_ENABLED ?? 'true').toLowerCase() !== 'true') return [{ symbol: 'ALL', status: 'skipped', detail: 'FAST_SCALP_DISABLED' }];
  if (running) return [{ symbol: 'ALL', status: 'skipped', detail: 'FAST_SCALP_CYCLE_ALREADY_RUNNING' }];
  running = true;
  try {
    let model: ModelVersion | null;
    try {
      model = await latestModelCached();
    } catch {
      if (Date.now() < modelLookupErrorNoticeAt) return [];
      modelLookupErrorNoticeAt = Date.now() + 30_000;
      return [{ symbol: 'ALL', status: 'failed', detail: 'FAST_SCALP_MODEL_LOOKUP_FAILED' }];
    }
    if (!model) {
      if (Date.now() < noModelNoticeAt) return [];
      noModelNoticeAt = Date.now() + 30_000;
      return [{ symbol: 'ALL', status: 'skipped', detail: 'NO_FAST_SCALP_MODEL_AVAILABLE' }];
    }
    noModelNoticeAt = 0;
    modelLookupErrorNoticeAt = 0;
    const [clustersPayload, eventsPayload] = await Promise.all([
      getApi<{ clusters?: NewsCluster[] }>('/reports/news-clusters?limit=30').catch(() => ({ clusters: [] })),
      getApi<{ events?: EconomicEvent[] }>('/reports/economic-events?limit=30').catch(() => ({ events: [] }))
    ]);
    const featureSet = model.featureSet ?? [];
    if (featureSet.length && featureSet.join('\u001f') !== FAST_SCALP_FEATURE_NAMES.join('\u001f')) return [{ symbol: 'ALL', status: 'failed', detail: 'FAST_SCALP_FEATURE_SET_MISMATCH', modelVersion: model.modelVersion }];
    const executionEligible = model.status === 'approved' || model.status === 'deployed';
    const demoExplorationEligible = !executionEligible
      && demoExplorationConfigured()
      && ['trained', 'validated', 'backtested', 'shadow_testing', 'rejected'].includes(model.status);
    const results: FastCycleResult[] = [];
    for (const symbol of symbols()) {
      try {
        const samples = await fastData(symbol);
        if (samples.length < 61) { results.push({ symbol, status: 'skipped', detail: 'FAST_SCALP_HISTORY_WARMUP', modelVersion: model.modelVersion }); continue; }
        const target = samples[samples.length - 1];
        const minute = Number(target.timestamp) > 2_000_000_000_000 ? Number(target.timestamp) / 1000 : Number(target.timestamp);
        if (!Number.isFinite(minute) || lastProcessedMinute.get(symbol) === minute) { results.push({ symbol, status: 'skipped', detail: 'M1_CANDLE_ALREADY_PROCESSED', modelVersion: model.modelVersion }); continue; }
        const row = buildFastScalpFeature(samples, samples.length - 1, symbol, openingSeconds());
        if (!row) { results.push({ symbol, status: 'skipped', detail: 'OPENING_OBSERVATION_NOT_READY', modelVersion: model.modelVersion }); continue; }
        const response = await fetch(`${inferenceBase()}/predict/entry`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ model_version: model.modelVersion, model_type: 'entry_decision_model', features: row.features, feature_names: [...FAST_SCALP_FEATURE_NAMES], timestamp: row.decisionTimestamp, symbol, timeframe: 'M1' }), signal: AbortSignal.timeout(30_000) });
        const prediction = await readJson<Prediction>(response);
        // Mark the minute only after the inference service has accepted the
        // vector.  A transient inference failure can therefore retry during
        // the same opening window instead of losing that candle forever.
        lastProcessedMinute.set(symbol, minute);
        const probabilityUp = finite(prediction.probabilities?.['1']);
        const probabilityDown = finite(prediction.probabilities?.['-1']);
        const probabilityNoTrade = finite(prediction.probabilities?.['0']);
        const directionalConfidence = Math.max(probabilityUp, probabilityDown);
        const explorationSelected = demoExplorationEligible && shouldSampleFastScalpDemoExploration(`${model.modelVersion}:${symbol}:${minute}`, demoExplorationRate());
        const explorationAction = explorationSelected
          ? selectFastScalpDemoExplorationAction(prediction.prediction, probabilityUp, probabilityDown, demoMinimumDirectionalConfidence())
          : 0;
        const explorationOverride = explorationSelected && prediction.prediction === 0 && explorationAction !== 0;
        await postApi('/models/predictions', {
          modelVersion: model.modelVersion,
          modelType: 'entry_decision_model',
          symbol,
          timeframe: 'M1',
          timestamp: row.timestamp,
          horizon: '1m',
          prediction: prediction.prediction,
          probabilityUp,
          probabilityDown,
          probabilityNoTrade,
          confidence: Math.max(probabilityUp, probabilityDown, probabilityNoTrade),
          featuresUsed: prediction.features_used ?? row.features.length,
          metadata: { source: 'fast_scalp_m1_opening_ticks', strategy: 'fast_scalp', decisionTimestamp: row.decisionTimestamp, entryPrice: row.price, atr: row.atr, spreadPoints: row.spreadPoints, estimatedTotalCostReturn: row.estimatedTotalCostReturn, edgeReturn: row.estimatedTotalCostReturn, openingObservationSeconds: openingSeconds(), executionEligible, demoExplorationEligible, explorationSelected, explorationAction, explorationOverride, modelStatus: model.status, explorationOnly: model.explorationOnly === true, timestampSemantics: 'target_candle_open_plus_opening_observation' }
        }).catch(() => null);
        // Preserve the policy action separately from the raw classifier output.
        // This is essential when demo exploration turns a no-trade prediction
        // into a bounded buy/sell experiment: feedback must label the action
        // that was actually evaluated, without overwriting the raw prediction.
        if (explorationSelected && explorationAction !== 0) {
          await postApi('/models/predictions', {
            modelVersion: `${model.modelVersion}:demo-policy`,
            modelType: 'fast_scalp_demo_policy',
            symbol,
            timeframe: 'M1',
            timestamp: row.timestamp,
            horizon: '1m',
            prediction: explorationAction,
            probabilityUp,
            probabilityDown,
            probabilityNoTrade,
            confidence: directionalConfidence,
            featuresUsed: prediction.features_used ?? row.features.length,
            metadata: {
              source: 'fast_scalp_demo_policy',
              strategy: 'fast_scalp',
              parentModelVersion: model.modelVersion,
              rawPrediction: prediction.prediction,
              decisionTimestamp: row.decisionTimestamp,
              entryPrice: row.price,
              atr: row.atr,
              spreadPoints: row.spreadPoints,
              estimatedTotalCostReturn: row.estimatedTotalCostReturn,
              edgeReturn: row.estimatedTotalCostReturn,
              explorationAction,
              explorationOverride,
              shadowFeedback: true
            }
          }).catch(() => null);
        }
        // During the redesign Fast Scalp remains a useful M1 challenger and
        // feedback source, but it must not create a signal or an experience
        // record that looks executable.  The unified coordinator is the sole
        // decision authority; this hard branch also prevents a runtime/UI
        // setting from reviving the old one-minute order loop.
        if (legacyExecutionLocked()) {
          results.push({ symbol, status: 'predicted', detail: 'FAST_SCALP_SHADOW_BENCHMARK_UNIFIED_COORDINATOR_ONLY', prediction: prediction.prediction, confidence: directionalConfidence, modelVersion: model.modelVersion });
          continue;
        }
        const rawModelScore = clamp(probabilityUp - probabilityDown);
        const effectivePrediction = executionEligible ? prediction.prediction : explorationSelected ? explorationAction : prediction.prediction;
        const modelScore = explorationSelected
          ? effectivePrediction === 0 ? 0 : effectivePrediction * directionalConfidence
          : rawModelScore;
        const news = newsContext(symbol, clustersPayload.clusters ?? []);
        const isBlackout = blackout(symbol, eventsPayload.events ?? []);
        const confidence = directionalConfidence;
        const signal = await postApi<GeneratedSignal>('/signals/generate', {
          symbol,
          timeframe: 'M1',
          strategy: 'fast_scalp',
          technicalScore: technicalScore(row.features),
          newsScore: news.score,
          macroScore: 0,
          regimeScore: regimeScore(row.features, modelScore),
          riskScore: isBlackout ? -1 : 0,
          modelPredictionScore: modelScore,
          confidence,
          demoExploration: explorationSelected,
          aiTradePermission: demoUnrestrictedConfigured() ? 'eligible_after_risk_check' : isBlackout || news.conflicting ? 'wait_for_confirmation' : 'eligible_after_risk_check',
          reasons: [`FAST_SCALP_M1_OPENING_${openingSeconds()}S`, `MODEL_CLASS_${prediction.prediction}`, `MODEL_PROBABILITIES_UP_${probabilityUp.toFixed(4)}_FLAT_${probabilityNoTrade.toFixed(4)}_DOWN_${probabilityDown.toFixed(4)}`, ...(explorationOverride ? [`DEMO_UNCERTAINTY_ACTION_${explorationAction === 1 ? 'BUY' : 'SELL'}`] : []), executionEligible ? `MODEL_${model.status.toUpperCase()}_FOR_GATED_EXECUTION` : demoExplorationEligible ? 'DEMO_ONLY_CANDIDATE_EXPLORATION' : 'SHADOW_MODEL_NOT_APPROVED_FOR_EXECUTION'],
          sourceModelVersions: { fastScalp: model.modelVersion }
        });
        const canAttemptExecution = executionEligible || explorationSelected;
        let detail = executionEligible ? 'NO_DIRECTIONAL_SIGNAL' : demoExplorationEligible ? (explorationSelected ? 'DEMO_EXPLORATION_NO_DIRECTIONAL_SIGNAL' : 'DEMO_EXPLORATION_SAMPLE_SKIPPED') : 'SHADOW_ONLY_MODEL_NOT_APPROVED';
        let executionResult: { status: 'skipped' | 'blocked' | 'rejected' | 'filled'; reasons: string[] } = {
          status: 'skipped',
          reasons: ['NO_DIRECTIONAL_SIGNAL']
        };
        if (canAttemptExecution && effectivePrediction !== 0 && (signal.direction === 'buy' || signal.direction === 'sell')) {
          executionResult = await executeTradingSignal({ signalId: signal.signal_id, symbol, direction: signal.direction, confidence: signal.confidence, prediction: effectivePrediction, atr: row.atr, signalTimestamp: row.decisionTimestamp, modelVersion: model.modelVersion, modelStatus: executionEligible ? model.status as 'approved' | 'deployed' : 'rejected_exploration', isNewsBlackout: isBlackout, strategy: 'fast_scalp' });
          detail = `EXECUTION_${executionResult.status.toUpperCase()}${executionResult.reasons.length ? `:${executionResult.reasons.join(',')}` : ''}`;
        }
        if (configuredDemo() && canAttemptExecution && effectivePrediction !== 0) {
          await recordDemoExperience({
            signalId: signal.signal_id,
            strategy: 'fast_scalp',
            modelVersion: model.modelVersion,
            symbol,
            timeframe: 'M1',
            timestamp: row.timestamp,
            decisionTimestamp: row.decisionTimestamp,
            featureNames: FAST_SCALP_FEATURE_NAMES,
            features: row.features,
            rawPrediction: prediction.prediction,
            executedAction: effectivePrediction,
            probabilities: prediction.probabilities,
            confidence,
            entryPrice: row.price,
            spreadPoints: row.spreadPoints,
            estimatedCostReturn: row.estimatedTotalCostReturn ?? 0,
            executionStatus: executionResult.status,
            blockReasons: executionResult.reasons,
            source: 'demo'
          });
        }
        results.push({ symbol, status: 'predicted', detail, prediction: prediction.prediction, confidence, modelVersion: model.modelVersion });
      } catch (error) {
        results.push({ symbol, status: 'failed', detail: error instanceof Error ? error.message : 'FAST_SCALP_INFERENCE_ERROR', modelVersion: model.modelVersion });
      }
    }
    return results;
  } finally {
    running = false;
  }
}

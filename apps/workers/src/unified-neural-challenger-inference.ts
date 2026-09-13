import { isForexWeekendSessionClosed } from './forex-market-session';
import {
  UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
  UNIFIED_STATE_VERSION
} from './unified-market-training';

type NeuralModel = {
  modelVersion?: string;
  modelType?: string;
  trainingSymbol?: string;
  algorithm?: string;
  architecture?: string;
  bundleId?: string | null;
  featureSet?: string[];
  featureSetVersion?: string | null;
  stateVersion?: string | null;
  datasetVersion?: string | null;
  datasetManifestId?: string | null;
  labelContract?: Record<string, unknown>;
  status?: string;
  researchOnly?: boolean;
  executionEligible?: boolean;
};

type NeuralBundle = {
  bundleId?: string;
  trainingSymbol?: string;
  heads?: NeuralModel[];
  candidateShadow?: boolean;
  executionEligible?: boolean;
  requestedAlgorithm?: string | null;
};

type DatasetRow = {
  timestamp?: unknown;
  symbol?: unknown;
  stateVersion?: unknown;
  features?: unknown;
  price?: unknown;
  riskDistance?: unknown;
  targetDistance?: unknown;
  spreadPoints?: unknown;
  transactionCost?: unknown;
};

type Dataset = {
  featureNames?: unknown;
  rows?: unknown;
};

type Prediction = {
  prediction?: -1 | 0 | 1;
  confidence?: number;
  probabilities?: Record<string, number>;
  abstained?: boolean;
};

type ApiEnvelope<T> = {
  success?: boolean;
  data?: T;
  error?: string | null;
};

export type PreparedNeuralState = {
  symbol: string;
  timestamp: string;
  features: number[];
  featureNames: string[];
  decisionPrice: number;
  riskDistance: number;
  targetDistance: number;
  spreadPoints: number;
  transactionCost: number;
};

export type UnifiedNeuralInferenceResult = {
  symbol: string;
  timestamp?: string;
  bundleId?: string;
  stage: 'research_shadow';
  researchOnly: true;
  executionAllowed: false;
  status: 'predicted' | 'waiting' | 'failed';
  detail: string;
  heads: Array<{
    horizonMinutes: number;
    modelVersion: string | null;
    status: 'predicted' | 'waiting' | 'failed';
    prediction: -1 | 0 | 1 | null;
    confidence: number;
    probabilities: Record<string, number>;
    detail: string;
  }>;
};

export function tabmStateAvailabilityStatus(
  error: unknown
): 'waiting' | 'failed' {
  const detail = error instanceof Error ? error.message : String(error);
  return [
    'MARKET_SESSION_CLOSED',
    'TABM_POINT_IN_TIME_STATE_UNAVAILABLE',
    'TABM_STATE_STALE'
  ].includes(detail)
    ? 'waiting'
    : 'failed';
}

const horizons = [5, 15, 30] as const;
const apiBase = (): string =>
  (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const inferenceBase = (): string =>
  (process.env.MODEL_INFERENCE_URL ?? 'http://localhost:5003').replace(/\/$/, '');
const secret = (): string =>
  process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const symbols = (): string[] =>
  (process.env.TRADE_SYMBOLS ?? 'EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD')
    .split(',')
    .map((value) => value.trim().toUpperCase())
    .filter(Boolean);
const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const lastRecordedTimestamp = new Map<string, string>();
const maximumDedupeEntries = 2_048;
const unifiedCostModelVersion = 'spread_plus_max_25pct_spread_3pct_risk_v1';

const rememberRecordedTimestamp = (key: string, timestamp: string): void => {
  lastRecordedTimestamp.delete(key);
  lastRecordedTimestamp.set(key, timestamp);
  while (lastRecordedTimestamp.size > maximumDedupeEntries) {
    const oldest = lastRecordedTimestamp.keys().next().value as
      string | undefined;
    if (oldest === undefined) break;
    lastRecordedTimestamp.delete(oldest);
  }
};

async function json<T>(response: Response): Promise<T> {
  const payload = await response.json().catch(() => null) as
    T | { detail?: unknown; error?: unknown } | null;
  if (!response.ok || payload === null) {
    const record = payload && typeof payload === 'object'
      ? payload as Record<string, unknown>
      : {};
    throw new Error(String(
      record.detail ?? record.error ?? `HTTP_${response.status}`
    ));
  }
  return payload as T;
}

async function getApi<T>(path: string): Promise<T> {
  const response = await fetch(`${apiBase()}/v1${path}`, {
    headers: { 'x-internal-secret': secret() },
    signal: AbortSignal.timeout(120_000)
  });
  const payload = await json<ApiEnvelope<T>>(response);
  if (payload.success !== true || payload.data === undefined) {
    throw new Error(payload.error ?? 'API_RESPONSE_INVALID');
  }
  return payload.data;
}

async function postApi<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(`${apiBase()}/v1${path}`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      'x-internal-secret': secret()
    },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(30_000)
  });
  const payload = await json<ApiEnvelope<T>>(response);
  if (payload.success !== true || payload.data === undefined) {
    throw new Error(payload.error ?? 'API_RESPONSE_INVALID');
  }
  return payload.data;
}

export function neuralBundleReady(bundle: NeuralBundle | null, expectedSymbol?: string): boolean {
  const trainingSymbol = String(bundle?.trainingSymbol ?? '').trim().toUpperCase();
  const normalizedExpected = expectedSymbol?.trim().toUpperCase();
  if (
    bundle?.candidateShadow !== true
    || bundle.executionEligible !== false
    || bundle.requestedAlgorithm !== 'tabm'
    || !bundle.bundleId
    || !Array.isArray(bundle.heads)
    || bundle.heads.length !== horizons.length
    || !trainingSymbol
    || (normalizedExpected && trainingSymbol !== normalizedExpected)
  ) return false;
  const expected = new Set(
    horizons.map((horizon) => `unified_market_${horizon}m`)
  );
  return bundle.heads.every((head) => {
    const horizonMinutes = Number.parseInt(
      String(head.modelType ?? '').match(/_(\d+)m$/)?.[1] ?? '',
      10
    );
    const contract = head.labelContract ?? {};
    return head.algorithm === 'tabm'
      && head.architecture === 'neural_tabm_v1'
      && head.bundleId === bundle.bundleId
      && String(head.trainingSymbol ?? '').trim().toUpperCase() === trainingSymbol
      && expected.has(String(head.modelType))
      && ['trained', 'rejected'].includes(String(head.status))
      && head.researchOnly === true
      && head.executionEligible === false
      && head.stateVersion === UNIFIED_STATE_VERSION
      && head.featureSetVersion === UNIFIED_STATE_VERSION
      && contract.version === UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION
      && contract.fillPolicy === 'next_m1_open_after_decision_v1'
      && contract.costModel === unifiedCostModelVersion
      && contract.horizonMinutes === horizonMinutes
      && finite(contract.minimumRiskReward) >= 2;
  }) && new Set(bundle.heads.map((head) => head.modelType)).size === horizons.length;
}

export function prepareLatestNeuralState(
  rawRows: readonly unknown[],
  featureNames: readonly string[],
  expectedSymbol: string
): PreparedNeuralState | null {
  const symbol = expectedSymbol.trim().toUpperCase();
  if (!featureNames.length) return null;
  const rows = rawRows.flatMap((value): PreparedNeuralState[] => {
    if (!value || typeof value !== 'object' || Array.isArray(value)) return [];
    const row = value as DatasetRow;
    const rowSymbol = typeof row.symbol === 'string'
      ? row.symbol.trim().toUpperCase()
      : '';
    const timestamp = typeof row.timestamp === 'string' ? row.timestamp : '';
    const timestampMs = new Date(timestamp).getTime();
    const features = Array.isArray(row.features)
      ? row.features.map((item) => finite(item, Number.NaN))
      : [];
    if (
      rowSymbol !== symbol
      || !Number.isFinite(timestampMs)
      || row.stateVersion !== UNIFIED_STATE_VERSION
      || features.length !== featureNames.length
      || features.some((item) => !Number.isFinite(item))
    ) return [];
    return [{
      symbol,
      timestamp,
      features,
      featureNames: [...featureNames],
      decisionPrice: finite(row.price),
      riskDistance: finite(row.riskDistance),
      targetDistance: finite(row.targetDistance),
      spreadPoints: Math.max(0, finite(row.spreadPoints)),
      transactionCost: Math.max(0, finite(row.transactionCost))
    }];
  }).sort((left, right) =>
    new Date(left.timestamp).getTime() - new Date(right.timestamp).getTime()
  );
  return rows.at(-1) ?? null;
}

function modelContractReady(
  model: NeuralModel,
  featureNames: readonly string[]
): boolean {
  return Array.isArray(model.featureSet)
    && model.featureSet.length === featureNames.length
    && model.featureSet.every(
      (feature, index) => feature === featureNames[index]
    )
    && model.stateVersion === UNIFIED_STATE_VERSION
    && typeof model.featureSetVersion === 'string'
    && model.featureSetVersion.length > 0;
}

async function predict(
  model: NeuralModel,
  state: PreparedNeuralState
): Promise<Prediction> {
  if (!modelContractReady(model, state.featureNames)) {
    throw new Error('TABM_MODEL_FEATURE_CONTRACT_MISMATCH');
  }
  const response = await fetch(`${inferenceBase()}/predict/technical`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      model_version: model.modelVersion,
      model_type: model.modelType,
      features: state.features,
      feature_names: state.featureNames,
      state_version: model.stateVersion,
      feature_set_version: model.featureSetVersion,
      timestamp: state.timestamp,
      symbol: state.symbol,
      timeframe: 'M1'
    }),
    signal: AbortSignal.timeout(60_000)
  });
  return json<Prediction>(response);
}

/**
 * Produce auditable TabM opinions and exact first-passage feedback only.
 * No signal, paper trade, Risk Guard, broker or order endpoint is reachable
 * from this module.
 */
export async function runUnifiedNeuralChallengerInference():
Promise<UnifiedNeuralInferenceResult[]> {
  if (
    (process.env.UNIFIED_NEURAL_CHALLENGER_INFERENCE_ENABLED ?? 'false')
      .toLowerCase() !== 'true'
  ) return [];
  const results: UnifiedNeuralInferenceResult[] = [];
  for (const symbol of symbols()) {
    let bundle: NeuralBundle | null = null;
    try {
      const bundleQuery = new URLSearchParams({ algorithm: 'tabm', symbol });
      bundle = await getApi<NeuralBundle | null>(
        `/models/unified-market/latest-candidate-shadow-bundle?${bundleQuery.toString()}`
      );
      if (!neuralBundleReady(bundle, symbol) || bundle === null) {
        results.push({
          symbol,
          stage: 'research_shadow',
          researchOnly: true,
          executionAllowed: false,
          status: 'waiting',
          detail: 'TABM_SYMBOL_LOCAL_CANDIDATE_BUNDLE_NOT_READY',
          heads: []
        });
        continue;
      }
      const query = new URLSearchParams({
        symbol,
        horizonMinutes: '5',
        includeUnlabeled: 'true',
        limit: '100'
      });
      const dataset = await getApi<Dataset>(
        `/research/datasets/unified-market?${query.toString()}`
      );
      const featureNames = Array.isArray(dataset.featureNames)
        ? dataset.featureNames.filter(
          (value): value is string => typeof value === 'string'
        )
        : [];
      const state = prepareLatestNeuralState(
        Array.isArray(dataset.rows) ? dataset.rows : [],
        featureNames,
        symbol
      );
      if (!state) throw new Error('TABM_POINT_IN_TIME_STATE_UNAVAILABLE');
      const stateMs = new Date(state.timestamp).getTime();
      const maxAgeSeconds = Math.max(
        60,
        Number.parseInt(
          process.env.UNIFIED_NEURAL_MAX_STATE_AGE_SECONDS ?? '180',
          10
        ) || 180
      );
      if (isForexWeekendSessionClosed(Date.now())) {
        throw new Error('MARKET_SESSION_CLOSED');
      }
      if (stateMs > Date.now() + 5_000) throw new Error('TABM_STATE_FROM_FUTURE');
      if (Date.now() - stateMs > maxAgeSeconds * 1_000) {
        throw new Error('TABM_STATE_STALE');
      }
      if (!(state.decisionPrice > 0) || !(state.riskDistance > 0)) {
        throw new Error('TABM_FIRST_PASSAGE_FEEDBACK_CONTRACT_UNAVAILABLE');
      }

      const heads: UnifiedNeuralInferenceResult['heads'] = [];
      for (const horizonMinutes of horizons) {
          const model = bundle.heads?.find(
          (head) => head.modelType === `unified_market_${horizonMinutes}m`
        );
        if (!model?.modelVersion) {
          heads.push({
            horizonMinutes,
            modelVersion: null,
            status: 'waiting',
            prediction: null,
            confidence: 0,
            probabilities: {},
            detail: 'TABM_HEAD_NOT_READY'
          });
          continue;
        }
        if (String(model.trainingSymbol ?? '').trim().toUpperCase() !== symbol) {
          heads.push({ horizonMinutes, modelVersion: model.modelVersion, status: 'failed', prediction: null, confidence: 0, probabilities: {}, detail: 'TABM_TRAINING_SYMBOL_MISMATCH' });
          continue;
        }
        try {
          const opinion = await predict(model, state);
          const probabilities = opinion.probabilities ?? {};
          const labelContract = model.labelContract ?? {};
          const head = {
            horizonMinutes,
            modelVersion: model.modelVersion,
            status: 'predicted' as const,
            prediction: opinion.prediction ?? 0,
            confidence: finite(opinion.confidence),
            probabilities,
            detail: opinion.abstained
              ? 'TABM_MODEL_ABSTAINED'
              : 'TABM_RESEARCH_PREDICTION'
          };
          heads.push(head);
          const recordKey = `${model.modelVersion}:${symbol}`;
          if (lastRecordedTimestamp.get(recordKey) !== state.timestamp) {
            await postApi('/models/predictions', {
              modelVersion: model.modelVersion,
              modelType: model.modelType,
              symbol,
              timeframe: 'M1',
              timestamp: state.timestamp,
              horizon: `${horizonMinutes}m`,
              prediction: head.prediction,
              probabilityUp: finite(probabilities['1']),
              probabilityDown: finite(probabilities['-1']),
              probabilityNoTrade: finite(probabilities['0'], 1),
              confidence: head.confidence,
              featuresUsed: state.features.length,
              metadata: {
                source: 'unified_tabm_candidate_shadow',
                algorithm: 'tabm',
                architecture: 'neural_tabm_v1',
                bundleId: bundle.bundleId,
                stateVersion: UNIFIED_STATE_VERSION,
                featureSetVersion: model.featureSetVersion,
                datasetVersion: model.datasetVersion,
                datasetManifestId: model.datasetManifestId,
                labelContractVersion: String(labelContract.version),
                fillPolicy: String(labelContract.fillPolicy),
                costModelVersion: String(labelContract.costModel),
                decisionPrice: state.decisionPrice,
                riskDistance: state.riskDistance,
                targetDistance: state.targetDistance,
                spreadPoints: state.spreadPoints,
                transactionCost: state.transactionCost,
                minimumRiskReward: finite(labelContract.minimumRiskReward, 2),
                candidateShadow: true,
                researchOnly: true,
                feedbackEligible: true,
                executionEligible: false,
                effectiveDecisionWeight: 0,
                allowedUse: 'research_inference_feedback_only'
              }
            });
            rememberRecordedTimestamp(recordKey, state.timestamp);
          }
        } catch (error) {
          heads.push({
            horizonMinutes,
            modelVersion: model.modelVersion,
            status: 'failed',
            prediction: null,
            confidence: 0,
            probabilities: {},
            detail: error instanceof Error
              ? error.message
              : 'TABM_HEAD_INFERENCE_FAILED'
          });
        }
      }
      const failed = heads.some((head) => head.status === 'failed');
      const ready = heads.length === horizons.length
        && heads.every((head) => head.status === 'predicted');
      results.push({
        symbol,
        timestamp: state.timestamp,
        bundleId: bundle?.bundleId,
        stage: 'research_shadow',
        researchOnly: true,
        executionAllowed: false,
        status: failed ? 'failed' : ready ? 'predicted' : 'waiting',
        detail: failed
          ? 'TABM_RESEARCH_INFERENCE_FAILED'
          : ready
            ? 'TABM_RESEARCH_PREDICTIONS_RECORDED_NO_EXECUTION'
            : 'TABM_HEADS_WAITING',
        heads
      });
    } catch (error) {
      results.push({
        symbol,
        bundleId: bundle?.bundleId,
        stage: 'research_shadow',
        researchOnly: true,
        executionAllowed: false,
        status: tabmStateAvailabilityStatus(error),
        detail: error instanceof Error
          ? error.message
          : 'TABM_RESEARCH_INFERENCE_FAILED',
        heads: []
      });
    }
  }
  return results;
}

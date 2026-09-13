import { isForexWeekendSessionClosed } from './forex-market-session';
import {
  UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
  UNIFIED_STATE_VERSION
} from './unified-market-training';

type SequenceModel = {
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
  inputContract?: Record<string, unknown>;
  researchOnly?: boolean;
  executionEligible?: boolean;
};

type SequenceBundle = {
  bundleId?: string;
  trainingSymbol?: string;
  heads?: SequenceModel[];
  candidateShadow?: boolean;
  executionEligible?: boolean;
  requestedAlgorithm?: string | null;
};

type SequenceDatasetRow = {
  timestamp?: unknown;
  availableTime?: unknown;
  symbol?: unknown;
  sequenceWindowId?: unknown;
  features?: unknown;
  price?: unknown;
  riskDistance?: unknown;
  targetDistance?: unknown;
  spreadPoints?: unknown;
  transactionCost?: unknown;
};

type SequenceDataset = {
  featureNames?: unknown;
  rows?: unknown;
  sequenceContract?: Record<string, unknown>;
};

type Prediction = {
  prediction?: -1 | 0 | 1;
  confidence?: number;
  probabilities?: Record<string, number>;
  abstained?: boolean;
  auxiliary?: Record<string, unknown> | null;
};

export type FastProfitShadowPrediction = {
  contractVersion: 'fast-profit-multitask-sequence-v1';
  cdfHierarchyContractVersion: 'fast-profit-nested-cdf-hierarchy-v1';
  cdfHierarchyProjectionApplied: boolean;
  targetCdf1R: number[];
  targetCdf1p5R: number[] | null;
  targetCdf2R: number[] | null;
  firstArrivalProbabilities1R: number[];
  firstArrivalProbabilities1p5R: number[] | null;
  firstArrivalProbabilities2R: number[] | null;
  eventProbabilities: {
    timeoutOrStopNo1R: number;
    shortTarget1R: number;
    longTarget1R: number;
    targetBeforeStop: number;
  };
  expectedBarsTo1R: number | null;
  predictedBarsTo1R: number | null;
  predictedFastDirection: -1 | 0 | 1;
  fastDirectionProbabilities: Record<'-1' | '0' | '1', number>;
  tradeabilityProbability: number;
  mfeR: number | null;
  maeR: number | null;
};

type ApiEnvelope<T> = {
  success?: boolean;
  data?: T;
  error?: string | null;
};

export type SequenceInferenceAlgorithm =
  | 'temporal_cnn'
  | 'patchtst'
  | 'causal_ssm';

type SequenceInferenceConfig = {
  algorithm: SequenceInferenceAlgorithm;
  architecture: 'causal_tcn_v1' | 'patchtst_lite_v1' | 'causal_ssm_v1';
  envPrefix: 'UNIFIED_TCN' | 'UNIFIED_PATCHTST' | 'UNIFIED_CAUSAL_SSM';
  label: 'TCN' | 'PATCHTST' | 'CAUSAL_SSM';
  predictionSource: string;
};

const sequenceInferenceConfigs: Record<
  SequenceInferenceAlgorithm,
  SequenceInferenceConfig
> = {
  temporal_cnn: {
    algorithm: 'temporal_cnn',
    architecture: 'causal_tcn_v1',
    envPrefix: 'UNIFIED_TCN',
    label: 'TCN',
    predictionSource: 'unified_tcn_candidate_shadow'
  },
  patchtst: {
    algorithm: 'patchtst',
    architecture: 'patchtst_lite_v1',
    envPrefix: 'UNIFIED_PATCHTST',
    label: 'PATCHTST',
    predictionSource: 'unified_patchtst_candidate_shadow'
  },
  causal_ssm: {
    algorithm: 'causal_ssm',
    architecture: 'causal_ssm_v1',
    envPrefix: 'UNIFIED_CAUSAL_SSM',
    label: 'CAUSAL_SSM',
    predictionSource: 'unified_causal_ssm_candidate_shadow'
  }
};

export type PreparedInferenceSequence = {
  symbol: string;
  timestamp: string;
  windowId: string;
  features: number[][];
  timestamps: string[];
  availableTimes: string[];
  windowIds: string[];
  decisionPrice: number;
  riskDistance: number;
  targetDistance: number;
  spreadPoints: number;
  transactionCost: number;
};

export type UnifiedSequenceInferenceResult = {
  symbol: string;
  timestamp?: string;
  bundleId?: string;
  stage: 'candidate_shadow';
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
    fastProfitPrediction?: FastProfitShadowPrediction | null;
    detail: string;
  }>;
};

const sequenceLength = 64;
const cadenceMs = 60_000;
const horizons = [5, 15, 30] as const;
const apiBase = (): string =>
  (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const inferenceBase = (): string =>
  (process.env.MODEL_INFERENCE_URL ?? 'http://localhost:5003').replace(/\/$/, '');
const secret = (): string =>
  process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const enabled = (config: SequenceInferenceConfig): boolean =>
  (
    process.env[`${config.envPrefix}_CHALLENGER_INFERENCE_ENABLED`]
      ?? 'false'
  ).toLowerCase() === 'true';
const symbols = (): string[] =>
  (process.env.TRADE_SYMBOLS ?? 'EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD')
    .split(',')
    .map((value) => value.trim().toUpperCase())
    .filter(Boolean);
const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const lastRecordedTimestamp: Record<
  SequenceInferenceAlgorithm,
  Map<string, string>
> = {
  temporal_cnn: new Map<string, string>(),
  patchtst: new Map<string, string>(),
  causal_ssm: new Map<string, string>()
};
const maxDedupeEntries = 2_048;
const unifiedCostModelVersion = 'spread_plus_max_25pct_spread_3pct_risk_v1';
const fastProfitMultitaskContractVersion =
  'fast-profit-multitask-sequence-v1' as const;
const fastProfitCdfHierarchyContractVersion =
  'fast-profit-nested-cdf-hierarchy-v1' as const;
const probabilityHierarchyTolerance = 1e-8;

const probabilityVector = (
  value: unknown,
  length: number,
  cumulative = false
): number[] | null => {
  if (!Array.isArray(value) || value.length !== length) return null;
  const output = value.map((item) =>
    typeof item === 'number' && Number.isFinite(item) ? item : Number.NaN
  );
  if (output.some((item) => item < 0 || item > 1 || !Number.isFinite(item))) {
    return null;
  }
  if (cumulative && output.some((item, index) =>
    index > 0 && item + 1e-8 < output[index - 1]!)) return null;
  return output;
};

/** Validate and normalize research-only time-to-profit neural output. */
export function normalizeFastProfitShadowPrediction(
  value: unknown
): FastProfitShadowPrediction | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const raw = value as Record<string, unknown>;
  if (
    raw.contract_version !== fastProfitMultitaskContractVersion
    || raw.cdf_hierarchy_contract_version
      !== fastProfitCdfHierarchyContractVersion
    || typeof raw.cdf_hierarchy_projection_applied !== 'boolean'
    || raw.research_only !== true
    || raw.execution_allowed !== false
  ) return null;
  const targetCdf1R = probabilityVector(raw.target_cdf_1r, 5, true);
  const targetCdf1p5R = raw.target_cdf_1p5r === undefined
    ? null
    : probabilityVector(raw.target_cdf_1p5r, 5, true);
  const targetCdf2R = raw.target_cdf_2r === undefined
    ? null
    : probabilityVector(raw.target_cdf_2r, 5, true);
  const firstArrival = probabilityVector(
    raw.first_arrival_probabilities_1r,
    6
  );
  const firstArrival1p5R = raw.first_arrival_probabilities_1p5r === undefined
    ? null
    : probabilityVector(raw.first_arrival_probabilities_1p5r, 6);
  const firstArrival2R = raw.first_arrival_probabilities_2r === undefined
    ? null
    : probabilityVector(raw.first_arrival_probabilities_2r, 6);
  const events = probabilityVector(raw.event_probabilities, 3);
  const directions = probabilityVector(raw.fast_direction_probabilities, 3);
  const predictedBars = finite(raw.predicted_bars_to_1r, Number.NaN);
  const predictedDirection = finite(
    raw.predicted_fast_direction,
    Number.NaN
  );
  const expectedBars = finite(raw.expected_bars_to_1r, Number.NaN);
  const tradeability = finite(raw.tradeability_probability, Number.NaN);
  const targetHierarchyValid = targetCdf1R !== null
    && targetCdf1R.every((target1R, index) => {
      const target1p5R = targetCdf1p5R?.[index];
      const target2R = targetCdf2R?.[index];
      return (
        (target1p5R === undefined
          || target1p5R <= target1R + probabilityHierarchyTolerance)
        && (target2R === undefined
          || target2R <= target1R + probabilityHierarchyTolerance)
        && (target1p5R === undefined
          || target2R === undefined
          || target2R <= target1p5R + probabilityHierarchyTolerance)
      );
    });
  const coherentArrival = (
    cdf: number[] | null,
    arrival: number[] | null
  ): boolean => {
    if (cdf === null || arrival === null) return cdf === arrival;
    if (Math.abs(arrival.reduce((sum, item) => sum + item, 0) - 1) > 1e-6) {
      return false;
    }
    let running = 0;
    return cdf.every((value, index) => {
      running += arrival[index + 1]!;
      return Math.abs(value - running) <= 1e-6;
    });
  };
  const firstArrivalCoherent = coherentArrival(targetCdf1R, firstArrival)
    && coherentArrival(targetCdf1p5R, firstArrival1p5R)
    && coherentArrival(targetCdf2R, firstArrival2R);
  const argmax = (items: number[]): number => items.reduce(
    (best, item, index) => item > items[best]! ? index : best,
    0
  );
  const expectedFromArrival = firstArrival
    ? firstArrival.reduce((sum, item, index) => (
        sum + item * (index === 0 ? 6 : index)
      ), 0)
    : Number.NaN;
  const sideMass = directions ? directions[0]! + directions[2]! : 0;
  const targetMass = firstArrival ? 1 - firstArrival[0]! : Number.NaN;
  const derivedShort = directions && sideMass > 0
    ? targetMass * directions[0]! / sideMass
    : Number.NaN;
  const derivedLong = directions && sideMass > 0
    ? targetMass * directions[2]! / sideMass
    : Number.NaN;
  const eventContractCoherent = firstArrival !== null
    && events !== null
    && directions !== null
    && Math.abs(events[0]! - firstArrival[0]!) <= 1e-6
    && Math.abs(events[1]! - derivedShort) <= 1e-6
    && Math.abs(events[2]! - derivedLong) <= 1e-6;
  if (
    !targetCdf1R
    || (raw.target_cdf_1p5r !== undefined && !targetCdf1p5R)
    || (raw.target_cdf_2r !== undefined && !targetCdf2R)
    || !targetHierarchyValid
    || !firstArrivalCoherent
    || !firstArrival
    || !events
    || !directions
    || Math.abs(firstArrival.reduce((sum, item) => sum + item, 0) - 1) > 1e-4
    || Math.abs(events.reduce((sum, item) => sum + item, 0) - 1) > 1e-4
    || Math.abs(directions.reduce((sum, item) => sum + item, 0) - 1) > 1e-4
    || !eventContractCoherent
    || !Number.isInteger(predictedBars)
    || predictedBars < 0
    || predictedBars > 5
    || ![-1, 0, 1].includes(predictedDirection)
    || !Number.isFinite(expectedBars)
    || expectedBars < 1
    || expectedBars > 6
    || Math.abs(expectedBars - expectedFromArrival) > 1e-5
    || predictedBars !== argmax(firstArrival)
    || predictedDirection !== argmax(directions) - 1
    || !Number.isFinite(tradeability)
    || tradeability < 0
    || tradeability > 1
  ) return null;
  const optionalExcursion = (key: 'mfe_r' | 'mae_r'): number | null => {
    if (raw[key] === undefined || raw[key] === null) return null;
    const parsed = finite(raw[key], Number.NaN);
    return Number.isFinite(parsed) && parsed >= 0 ? parsed : null;
  };
  return {
    contractVersion: fastProfitMultitaskContractVersion,
    cdfHierarchyContractVersion: fastProfitCdfHierarchyContractVersion,
    cdfHierarchyProjectionApplied: raw.cdf_hierarchy_projection_applied,
    targetCdf1R,
    targetCdf1p5R,
    targetCdf2R,
    firstArrivalProbabilities1R: firstArrival,
    firstArrivalProbabilities1p5R: firstArrival1p5R,
    firstArrivalProbabilities2R: firstArrival2R,
    eventProbabilities: {
      timeoutOrStopNo1R: events[0]!,
      shortTarget1R: events[1]!,
      longTarget1R: events[2]!,
      targetBeforeStop: events[1]! + events[2]!
    },
    expectedBarsTo1R: expectedBars,
    predictedBarsTo1R: predictedBars === 0 ? null : predictedBars,
    predictedFastDirection: predictedDirection as -1 | 0 | 1,
    fastDirectionProbabilities: {
      '-1': directions[0]!,
      '0': directions[1]!,
      '1': directions[2]!
    },
    tradeabilityProbability: tradeability,
    mfeR: optionalExcursion('mfe_r'),
    maeR: optionalExcursion('mae_r')
  };
}

export const recordSequenceInferenceDedupe = (
  cache: Map<string, string>,
  key: string,
  timestamp: string,
  maximumEntries = maxDedupeEntries
): void => {
  // Reinsert updates at the end so eviction is deterministic LRU-like.
  cache.delete(key);
  cache.set(key, timestamp);
  while (cache.size > Math.max(1, maximumEntries)) {
    const oldest = cache.keys().next().value as string | undefined;
    if (oldest === undefined) break;
    cache.delete(oldest);
  }
};

async function json<T>(response: Response): Promise<T> {
  const payload = await response.json().catch(() => null) as
    T | { detail?: unknown; error?: unknown } | null;
  if (!response.ok || payload === null) {
    const record = payload && typeof payload === 'object'
      ? payload as Record<string, unknown>
      : {};
    throw new Error(String(record.detail ?? record.error ?? `HTTP_${response.status}`));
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

const asTimestamp = (value: unknown): number =>
  typeof value === 'string' ? new Date(value).getTime() : Number.NaN;
export const sequenceMarketSessionClosed =
  isForexWeekendSessionClosed;

export function prepareLatestInferenceSequence(
  rawRows: readonly unknown[],
  expectedFeatureCount: number,
  expectedSymbol: string
): PreparedInferenceSequence | null {
  if (!Number.isInteger(expectedFeatureCount) || expectedFeatureCount < 1) {
    return null;
  }
  const symbol = expectedSymbol.trim().toUpperCase();
  const rows = rawRows.flatMap((value): Array<{
    symbol: string;
    timestamp: string;
    timestampMs: number;
    availableTime: string;
    availableMs: number;
    windowId: string;
    features: number[];
    decisionPrice: number;
    riskDistance: number;
    targetDistance: number;
    spreadPoints: number;
    transactionCost: number;
  }> => {
    if (!value || typeof value !== 'object') return [];
    const row = value as SequenceDatasetRow;
    const rowSymbol =
      typeof row.symbol === 'string' ? row.symbol.trim().toUpperCase() : '';
    const timestamp = typeof row.timestamp === 'string' ? row.timestamp : '';
    const availableTime =
      typeof row.availableTime === 'string' ? row.availableTime : '';
    const timestampMs = asTimestamp(timestamp);
    const availableMs = asTimestamp(availableTime);
    const windowId =
      typeof row.sequenceWindowId === 'string' ? row.sequenceWindowId : '';
    const features = Array.isArray(row.features)
      ? row.features.map((item) =>
        typeof item === 'number' ? item : Number.NaN)
      : [];
    if (
      rowSymbol !== symbol
      || !Number.isFinite(timestampMs)
      || !Number.isFinite(availableMs)
      || availableMs > timestampMs
      || !windowId
      || features.length !== expectedFeatureCount
      || features.some((item) => !Number.isFinite(item))
    ) return [];
    return [{
      symbol: rowSymbol,
      timestamp,
      timestampMs,
      availableTime,
      availableMs,
      windowId,
      features,
      decisionPrice: finite(row.price),
      riskDistance: finite(row.riskDistance),
      targetDistance: finite(row.targetDistance),
      spreadPoints: Math.max(0, finite(row.spreadPoints)),
      transactionCost: Math.max(0, finite(row.transactionCost))
    }];
  }).sort((left, right) => left.timestampMs - right.timestampMs);
  const terminal = rows.at(-1);
  if (!terminal) return null;
  const sameWindow = rows.filter((row) => row.windowId === terminal.windowId);
  const selected = sameWindow.slice(-sequenceLength);
  if (
    selected.length !== sequenceLength
    || selected.at(-1)?.timestampMs !== terminal.timestampMs
  ) return null;
  for (let index = 1; index < selected.length; index += 1) {
    if (selected[index].timestampMs - selected[index - 1].timestampMs !== cadenceMs) {
      return null;
    }
  }
  return {
    symbol,
    timestamp: terminal.timestamp,
    windowId: terminal.windowId,
    features: selected.map((row) => row.features),
    timestamps: selected.map((row) => row.timestamp),
    availableTimes: selected.map((row) => row.availableTime),
    windowIds: selected.map((row) => row.windowId),
    decisionPrice: terminal.decisionPrice,
    riskDistance: terminal.riskDistance,
    targetDistance: terminal.targetDistance,
    spreadPoints: terminal.spreadPoints,
    transactionCost: terminal.transactionCost
  };
}

export function sequenceBundleReady(
  bundle: SequenceBundle | null,
  algorithm: SequenceInferenceAlgorithm = 'temporal_cnn',
  expectedSymbol?: string
): boolean {
  const config = sequenceInferenceConfigs[algorithm];
  const trainingSymbol = String(bundle?.trainingSymbol ?? '').trim().toUpperCase();
  const normalizedExpected = expectedSymbol?.trim().toUpperCase();
  if (
    bundle?.candidateShadow !== true
    || bundle.executionEligible !== false
    || bundle.requestedAlgorithm !== config.algorithm
    || !bundle.bundleId
    || !Array.isArray(bundle.heads)
    || bundle.heads.length !== horizons.length
    || !trainingSymbol
    || (normalizedExpected && trainingSymbol !== normalizedExpected)
  ) return false;
  const expectedTypes = new Set(
    horizons.map((horizon) => `unified_market_${horizon}m`)
  );
  return bundle.heads.every((head) => {
    const horizonMinutes = Number.parseInt(
      String(head.modelType ?? '').match(/_(\d+)m$/)?.[1] ?? '',
      10
    );
    const contract = head.labelContract ?? {};
    return head.algorithm === config.algorithm
      && head.architecture === config.architecture
      && head.bundleId === bundle.bundleId
      && String(head.trainingSymbol ?? '').trim().toUpperCase() === trainingSymbol
      && expectedTypes.has(String(head.modelType))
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

export const sequenceCandidateBundlePath = (
  algorithm: SequenceInferenceAlgorithm,
  symbol?: string
): string =>
  '/models/unified-market/latest-candidate-shadow-bundle'
  + `?algorithm=${encodeURIComponent(algorithm)}`
  + (symbol ? `&symbol=${encodeURIComponent(symbol.trim().toUpperCase())}` : '');

async function predict(
  model: SequenceModel,
  sequence: PreparedInferenceSequence,
  featureNames: string[]
): Promise<Prediction> {
  if (!sequenceModelFeatureContractReady(model, featureNames)) {
    throw new Error('SEQUENCE_MODEL_FEATURE_CONTRACT_MISMATCH');
  }
  const response = await fetch(`${inferenceBase()}/predict/technical`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      model_version: model.modelVersion,
      model_type: model.modelType,
      sequence_features: sequence.features,
      sequence_timestamps: sequence.timestamps,
      sequence_available_times: sequence.availableTimes,
      sequence_window_ids: sequence.windowIds,
      feature_names: featureNames,
      state_version: model.stateVersion,
      feature_set_version: model.featureSetVersion,
      timestamp: sequence.timestamp,
      symbol: sequence.symbol,
      timeframe: 'M1'
    }),
    signal: AbortSignal.timeout(60_000)
  });
  return json<Prediction>(response);
}

export function sequenceModelFeatureContractReady(
  model: Pick<
    SequenceModel,
    'featureSet' | 'featureSetVersion' | 'stateVersion'
  >,
  featureNames: readonly string[]
): boolean {
  return Array.isArray(model.featureSet)
    && model.featureSet.length === featureNames.length
    && model.featureSet.every(
      (feature, index) => feature === featureNames[index]
    )
    && typeof model.stateVersion === 'string'
    && model.stateVersion.length > 0
    && typeof model.featureSetVersion === 'string'
    && model.featureSetVersion.length > 0;
}

export async function runUnifiedSequenceAlgorithmInference(
  algorithm: SequenceInferenceAlgorithm
):
Promise<UnifiedSequenceInferenceResult[]> {
  const config = sequenceInferenceConfigs[algorithm];
  if (!enabled(config)) return [];
  const results: UnifiedSequenceInferenceResult[] = [];
  for (const symbol of symbols()) {
    let bundle: SequenceBundle | null = null;
    try {
      bundle = await getApi<SequenceBundle | null>(
        sequenceCandidateBundlePath(config.algorithm, symbol)
      );
      if (!sequenceBundleReady(bundle, algorithm, symbol) || bundle === null) {
        results.push({ symbol, stage: 'candidate_shadow', researchOnly: true, executionAllowed: false, status: 'waiting', detail: `${config.label}_SYMBOL_LOCAL_CANDIDATE_BUNDLE_NOT_READY`, heads: [] });
        continue;
      }
      const query = new URLSearchParams({
        symbol,
        horizonMinutes: '5',
        includeUnlabeled: 'true',
        limit: '256'
      });
      const dataset = await getApi<SequenceDataset>(
        `/research/datasets/unified-sequence?${query.toString()}`
      );
      const contract = dataset.sequenceContract ?? {};
      const featureNames = Array.isArray(dataset.featureNames)
        ? dataset.featureNames.filter(
          (value): value is string => typeof value === 'string'
        )
        : [];
      if (
        contract.version !== 'causal-sequence-v1'
        || contract.sequenceLength !== sequenceLength
        || contract.cadenceSeconds !== cadenceMs / 1_000
        || contract.padding !== 'none'
        || !featureNames.length
      ) {
        throw new Error(
          `${config.label}_INFERENCE_SEQUENCE_CONTRACT_MISMATCH`
        );
      }
      const sequence = prepareLatestInferenceSequence(
        Array.isArray(dataset.rows) ? dataset.rows : [],
        featureNames.length,
        symbol
      );
      if (!sequence) {
        results.push({
          symbol,
          bundleId: bundle.bundleId,
          stage: 'candidate_shadow',
          researchOnly: true,
          executionAllowed: false,
          status: 'waiting',
          detail: `${config.label}_COMPLETE_SEQUENCE_UNAVAILABLE`,
          heads: []
        });
        continue;
      }
      if (!(sequence.decisionPrice > 0) || !(sequence.riskDistance > 0)) {
        results.push({
          symbol,
          timestamp: sequence.timestamp,
          bundleId: bundle.bundleId,
          stage: 'candidate_shadow',
          researchOnly: true,
          executionAllowed: false,
          status: 'waiting',
          detail: `${config.label}_FIRST_PASSAGE_FEEDBACK_CONTRACT_UNAVAILABLE`,
          heads: []
        });
        continue;
      }
      const maxAgeSeconds = Math.max(
        60,
        Number.parseInt(
          process.env[`${config.envPrefix}_MAX_STATE_AGE_SECONDS`] ?? '180',
          10
        ) || 180
      );
      if (sequenceMarketSessionClosed(Date.now())) {
        results.push({
          symbol,
          timestamp: sequence.timestamp,
          bundleId: bundle.bundleId,
          stage: 'candidate_shadow',
          researchOnly: true,
          executionAllowed: false,
          status: 'waiting',
          detail: 'MARKET_SESSION_CLOSED',
          heads: []
        });
        continue;
      }
      const ageMs = Date.now() - new Date(sequence.timestamp).getTime();
      if (ageMs < -5_000 || ageMs > maxAgeSeconds * 1_000) {
        results.push({
          symbol,
          timestamp: sequence.timestamp,
          bundleId: bundle.bundleId,
          stage: 'candidate_shadow',
          researchOnly: true,
          executionAllowed: false,
          status: 'waiting',
          detail: ageMs < -5_000
            ? `${config.label}_SEQUENCE_FROM_FUTURE`
            : `${config.label}_SEQUENCE_STALE`,
          heads: []
        });
        continue;
      }

      const heads: UnifiedSequenceInferenceResult['heads'] = [];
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
            detail: `${config.label}_HEAD_NOT_READY`
          });
          continue;
        }
        if (String(model.trainingSymbol ?? '').trim().toUpperCase() !== symbol) {
          heads.push({ horizonMinutes, modelVersion: model.modelVersion, status: 'failed', prediction: null, confidence: 0, probabilities: {}, detail: `${config.label}_TRAINING_SYMBOL_MISMATCH` });
          continue;
        }
        try {
          const prediction = await predict(model, sequence, featureNames);
          const probabilities = prediction.probabilities ?? {};
          const labelContract = model.labelContract ?? {};
          const fastProfitPrediction =
            normalizeFastProfitShadowPrediction(prediction.auxiliary);
          if (
            horizonMinutes === 5
            && labelContract.fastProfitAuxiliaryEnabled === true
            && fastProfitPrediction === null
          ) {
            throw new Error(
              `${config.label}_FAST_PROFIT_AUXILIARY_CONTRACT_MISMATCH`
            );
          }
          const head = {
            horizonMinutes,
            modelVersion: model.modelVersion,
            status: 'predicted' as const,
            prediction: prediction.prediction ?? 0,
            confidence: finite(prediction.confidence),
            probabilities,
            fastProfitPrediction,
            detail: prediction.abstained
              ? `${config.label}_MODEL_ABSTAINED`
              : `${config.label}_RESEARCH_PREDICTION`
          };
          heads.push(head);
          const recordKey = `${model.modelVersion}:${symbol}`;
          if (
            lastRecordedTimestamp[algorithm].get(recordKey)
              !== sequence.timestamp
          ) {
            await postApi('/models/predictions', {
              modelVersion: model.modelVersion,
              modelType: model.modelType,
              symbol,
              timeframe: 'M1',
              timestamp: sequence.timestamp,
              horizon: `${horizonMinutes}m`,
              prediction: head.prediction,
              probabilityUp: finite(probabilities['1']),
              probabilityDown: finite(probabilities['-1']),
              probabilityNoTrade: finite(probabilities['0'], 1),
              confidence: head.confidence,
              featuresUsed: sequenceLength * featureNames.length,
              metadata: {
                source: config.predictionSource,
                algorithm: config.algorithm,
                architecture: config.architecture,
                inputContractVersion: 'causal-sequence-v1',
                sequenceLength,
                cadenceSeconds: cadenceMs / 1_000,
                sequenceWindowId: sequence.windowId,
                bundleId: bundle.bundleId,
                stateVersion: model.stateVersion,
                featureSetVersion: model.featureSetVersion,
                datasetVersion: model.datasetVersion,
                datasetManifestId: model.datasetManifestId,
                labelContractVersion: String(labelContract.version),
                fillPolicy: String(labelContract.fillPolicy),
                costModelVersion: String(labelContract.costModel),
                decisionPrice: sequence.decisionPrice,
                riskDistance: sequence.riskDistance,
                targetDistance: sequence.targetDistance,
                spreadPoints: sequence.spreadPoints,
                transactionCost: sequence.transactionCost,
                minimumRiskReward: finite(
                  labelContract.minimumRiskReward,
                  2
                ),
                ...(fastProfitPrediction
                  ? { fastProfitPrediction }
                  : {}),
                candidateShadow: true,
                researchOnly: true,
                feedbackEligible: true,
                executionEligible: false,
                allowedUse: 'research_inference_feedback_only'
              }
            });
            recordSequenceInferenceDedupe(
              lastRecordedTimestamp[algorithm],
              recordKey,
              sequence.timestamp
            );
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
              : `${config.label}_HEAD_INFERENCE_FAILED`
          });
        }
      }
      const failed = heads.some((head) => head.status === 'failed');
      const ready = heads.length === horizons.length
        && heads.every((head) => head.status === 'predicted');
      results.push({
        symbol,
        timestamp: sequence.timestamp,
        bundleId: bundle?.bundleId,
        stage: 'candidate_shadow',
        researchOnly: true,
        executionAllowed: false,
        status: failed ? 'failed' : ready ? 'predicted' : 'waiting',
        detail: failed
          ? `${config.label}_RESEARCH_INFERENCE_FAILED`
          : ready
            ? `${config.label}_RESEARCH_PREDICTIONS_RECORDED_NO_EXECUTION`
            : `${config.label}_HEADS_WAITING`,
        heads
      });
    } catch (error) {
      results.push({
        symbol,
        bundleId: bundle?.bundleId,
        stage: 'candidate_shadow',
        researchOnly: true,
        executionAllowed: false,
        status: 'failed',
        detail: error instanceof Error
          ? error.message
          : `${config.label}_SEQUENCE_INFERENCE_FAILED`,
        heads: []
      });
    }
  }
  return results;
}

export function runUnifiedSequenceChallengerInference():
Promise<UnifiedSequenceInferenceResult[]> {
  return runUnifiedSequenceAlgorithmInference('temporal_cnn');
}

export function runUnifiedPatchTstChallengerInference():
Promise<UnifiedSequenceInferenceResult[]> {
  return runUnifiedSequenceAlgorithmInference('patchtst');
}

export function runUnifiedCausalSsmChallengerInference():
Promise<UnifiedSequenceInferenceResult[]> {
  return runUnifiedSequenceAlgorithmInference('causal_ssm');
}

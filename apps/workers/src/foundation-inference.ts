import { existsSync } from 'node:fs';
import path from 'node:path';
import { runJsonChildProcess } from './json-child-process';

type Candle = {
  timestamp?: unknown;
  open?: unknown;
  high?: unknown;
  low?: unknown;
  close?: unknown;
  tickVolume?: unknown;
  realVolume?: unknown;
  spread?: unknown;
};
type CandleResponse = { available?: boolean; brokerSymbol?: string; candles?: Candle[] };
export type FoundationForecast = {
  symbol: string;
  timeframe: string;
  timestamp?: string;
  prediction: -1 | 0 | 1;
  confidence: number;
  probabilities: Record<'-1' | '0' | '1', number>;
  probabilityMethod?: string;
  expectedReturn: number;
  medianReturn: number;
  lowerReturn: number;
  upperReturn: number;
  edgeReturn: number;
  predictionLength: number;
  contextLength: number;
  ohlcvUsed?: boolean;
  volumeSemantics?: string;
  pathDistribution?: Record<string, unknown>;
  fastProfitAudit?: Record<string, unknown>;
};
export type FoundationResponse = {
  modelVersion: string;
  modelType: string;
  modelFamily?: string;
  pipelineClass?: string;
  researchOnly: true;
  executionAllowed: false;
  shadowOnly: true;
  license: string;
  covariatesUsed?: boolean;
  checkpointEvidencePolicy?: string;
  results: FoundationForecast[];
};
export type FoundationInferenceResult = {
  symbol: string;
  status: 'predicted' | 'skipped' | 'failed';
  detail: string;
  prediction?: number;
  confidence?: number;
  modelVersion?: string;
};

export type FoundationProviderJob = {
  key: string;
  provider: 'auto' | 'chronos' | 'timesfm' | 'kronos';
  modelId: string;
  optional: boolean;
  intervalSeconds?: number;
  revision?: string;
};

export type FoundationProviderCadenceState = {
  lastStartedAtMs: Map<string, number>;
};

export const FOUNDATION_OHLCV_CONTRACT_VERSION = 'kronos-closed-candle-ohlcv-v1';
export const FOUNDATION_COORDINATOR_COMPATIBILITY = {
  eligible: false,
  executionAuthority: false,
  reasons: [
    'FOUNDATION_TIMEFRAME_NOT_EXACT_M1',
    'FOUNDATION_HORIZON_NOT_EXACT_COORDINATOR_HORIZON',
    'FOUNDATION_FIRST_PASSAGE_LABEL_FILL_COST_CONTRACT_UNAVAILABLE'
  ]
} as const;
const M15_MS = 15 * 60 * 1_000;

export type FoundationCandleSeries = {
  timestamp: string;
  timestamps: string[];
  futureTimestamps: string[];
  opens: number[];
  highs: number[];
  lows: number[];
  closes: number[];
  volumes: number[];
  volumeSemantics: 'broker_tick_volume';
  transactionCostReturn: number;
  fastProfitRiskReturn: number;
  marketDataContract: {
    version: typeof FOUNDATION_OHLCV_CONTRACT_VERSION;
    pointInTimeSafe: true;
    closedCandlesOnly: true;
    timestampsAreBarOpen: true;
    noFutureTargetLeakage: true;
  };
};

const truthy = (name: string, fallback = false): boolean => (process.env[name] ?? String(fallback)).toLowerCase() === 'true';
const root = (): string => path.resolve(__dirname, '..', '..', '..');
const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const tradingBase = (): string => (process.env.TRADING_ENGINE_URL ?? 'http://localhost:5002').replace(/\/$/, '');
const internalSecret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const symbols = (): string[] => (process.env.FOUNDATION_MODEL_SYMBOLS ?? 'EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD').split(',').map((value) => value.trim().toUpperCase()).filter(Boolean);

export function foundationCliTimeoutMs(
  environment: NodeJS.ProcessEnv = process.env
): number {
  const parsed = Number.parseInt(
    environment.FOUNDATION_MODEL_CLI_TIMEOUT_SECONDS ?? '900',
    10
  );
  return Math.max(
    240,
    Math.min(3_600, Number.isFinite(parsed) ? parsed : 900)
  ) * 1_000;
}

export function isFoundationInferenceTimeout(error: unknown): boolean {
  if (!(error instanceof Error)) return false;
  const details: string[] = [];
  const visited = new Set<unknown>();
  let current: unknown = error;
  while (current && typeof current === 'object' && !visited.has(current)) {
    visited.add(current);
    const candidate = current as {
      name?: unknown;
      message?: unknown;
      code?: unknown;
      cause?: unknown;
    };
    details.push(
      [candidate.name, candidate.code, candidate.message]
        .filter((value): value is string => typeof value === 'string')
        .join(':')
    );
    current = candidate.cause;
  }
  return /FOUNDATION_MODEL_CLI_TIMEOUT|TimeoutError|aborted due to timeout|ETIMEDOUT/i
    .test(details.join(':'));
}

const normalizeProvider = (value: unknown): FoundationProviderJob['provider'] | null => {
  if (typeof value !== 'string') return null;
  const normalized = value.trim().toLowerCase().replaceAll('-', '_');
  if (normalized === 'amazon_chronos') return 'chronos';
  if (normalized === 'google_timesfm') return 'timesfm';
  if (normalized === 'neoquasar_kronos') return 'kronos';
  return ['auto', 'chronos', 'timesfm', 'kronos'].includes(normalized)
    ? normalized as FoundationProviderJob['provider']
    : null;
};

export function foundationProviderJobs(environment: NodeJS.ProcessEnv = process.env): FoundationProviderJob[] {
  const configured = environment.FOUNDATION_MODEL_JOBS?.trim();
  if (configured) {
    let parsed: unknown;
    try { parsed = JSON.parse(configured); }
    catch { throw new Error('FOUNDATION_MODEL_JOBS_INVALID_JSON'); }
    if (!Array.isArray(parsed) || parsed.length < 1 || parsed.length > 4) {
      throw new Error('FOUNDATION_MODEL_JOBS_MUST_CONTAIN_BETWEEN_1_AND_4_ITEMS');
    }
    const jobs = parsed.map((raw, index): FoundationProviderJob => {
      if (!raw || typeof raw !== 'object') throw new Error('FOUNDATION_MODEL_JOB_MUST_BE_AN_OBJECT');
      const value = raw as Record<string, unknown>;
      const provider = normalizeProvider(value.provider);
      const modelId = typeof value.modelId === 'string' ? value.modelId.trim() : '';
      const key = typeof value.key === 'string' && value.key.trim() ? value.key.trim() : `foundation_${index + 1}`;
      const intervalSeconds = value.intervalSeconds;
      const revision = typeof value.revision === 'string'
        ? value.revision.trim().toLowerCase()
        : value.revision;
      if (!provider || !modelId || modelId.length > 200 || key.length > 80) {
        throw new Error('FOUNDATION_MODEL_JOB_PROVIDER_MODEL_OR_KEY_INVALID');
      }
      if (
        intervalSeconds !== undefined
        && (
          typeof intervalSeconds !== 'number'
          || !Number.isInteger(intervalSeconds)
          || intervalSeconds < 900
          || intervalSeconds > 604_800
        )
      ) {
        throw new Error('FOUNDATION_MODEL_JOB_INTERVAL_SECONDS_INVALID');
      }
      if (
        revision !== undefined
        && (typeof revision !== 'string' || !/^[0-9a-f]{40}$/.test(revision))
      ) {
        throw new Error('FOUNDATION_MODEL_JOB_REVISION_INVALID');
      }
      return {
        key,
        provider,
        modelId,
        optional: value.optional === true,
        ...(intervalSeconds === undefined ? {} : { intervalSeconds }),
        ...(revision === undefined ? {} : { revision })
      };
    });
    if (new Set(jobs.map((job) => job.key)).size !== jobs.length) {
      throw new Error('FOUNDATION_MODEL_JOB_KEYS_MUST_BE_UNIQUE');
    }
    return jobs;
  }

  const primaryProvider = normalizeProvider(environment.FOUNDATION_MODEL_PROVIDER ?? 'auto') ?? 'auto';
  const primaryModelId = environment.FOUNDATION_MODEL_ID?.trim() || 'amazon/chronos-bolt-tiny';
  const jobs: FoundationProviderJob[] = [{
    key: 'foundation_primary',
    provider: primaryProvider,
    modelId: primaryModelId,
    optional: false
  }];
  const includeKronos = (environment.FOUNDATION_MODEL_INCLUDE_KRONOS_SHADOW ?? 'true').toLowerCase() === 'true';
  const primaryIsKronos = primaryProvider === 'kronos' || primaryModelId.toLowerCase().startsWith('neoquasar/kronos-');
  if (includeKronos && !primaryIsKronos) {
    jobs.push({
      key: 'kronos_optional_shadow',
      provider: 'kronos',
      modelId: environment.FOUNDATION_KRONOS_MODEL_ID?.trim() || 'NeoQuasar/Kronos-mini',
      optional: true
    });
  }
  return jobs;
}

export function foundationProviderEnvironment(
  job: FoundationProviderJob
): Record<string, string> {
  return {
    FOUNDATION_MODEL_PROVIDER: job.provider,
    FOUNDATION_MODEL_ID: job.modelId,
    ...(job.revision ? { FOUNDATION_MODEL_REVISION: job.revision } : {})
  };
}

const finite = (value: unknown): number | null => {
  if (value === null || value === undefined || typeof value === 'boolean' || value === '') return null;
  const numeric = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(numeric) ? numeric : null;
};

const timestampMs = (value: unknown): number | null => {
  if (typeof value === 'number' && Number.isFinite(value)) {
    const milliseconds = Math.abs(value) < 100_000_000_000 ? value * 1_000 : value;
    return Number.isFinite(milliseconds) ? milliseconds : null;
  }
  if (typeof value !== 'string' || !value.trim()) return null;
  const milliseconds = Date.parse(value);
  return Number.isFinite(milliseconds) ? milliseconds : null;
};

const pointSize = (symbol: string): number => {
  if (symbol.includes('JPY')) return 0.001;
  if (['XAUUSD', 'DJIUSD'].includes(symbol)) return 0.01;
  return 0.00001;
};

export function prepareFoundationCandleSeries(
  candles: Candle[],
  symbol: string,
  contextLength: number,
  predictionLength: number,
  nowMs = Date.now()
): FoundationCandleSeries | null {
  if (!Number.isInteger(contextLength) || contextLength < 64 || contextLength > 512) return null;
  if (!Number.isInteger(predictionLength) || predictionLength < 1 || predictionLength > 16) return null;
  if (!Array.isArray(candles) || candles.length < contextLength) return null;

  const parsed = candles.map((candle) => {
    const timestamp = timestampMs(candle.timestamp);
    const open = finite(candle.open);
    const high = finite(candle.high);
    const low = finite(candle.low);
    const close = finite(candle.close);
    const tickVolume = finite(candle.tickVolume);
    const realVolume = finite(candle.realVolume);
    const spread = finite(candle.spread) ?? 0;
    if (
      timestamp === null || open === null || high === null || low === null || close === null
      || open <= 0 || high <= 0 || low <= 0 || close <= 0
      || high < Math.max(open, close) || low > Math.min(open, close) || high < low
      || spread < 0
    ) return null;
    return { timestamp, open, high, low, close, tickVolume, realVolume, spread };
  });
  if (parsed.some((candle) => candle === null)) return null;
  const valid = parsed as Array<NonNullable<(typeof parsed)[number]>>;
  for (let index = 1; index < valid.length; index += 1) {
    if (valid[index]!.timestamp <= valid[index - 1]!.timestamp) return null;
  }

  const selected = valid.slice(-contextLength);
  const latest = selected.at(-1)!;
  const decisionTimestamp = latest.timestamp + M15_MS;
  // Do not synthesize weekend/market-gap bars.  A forecast is prepared only
  // from a recently completed bar; stale history waits for fresh MT5 data.
  if (decisionTimestamp > nowMs || nowMs - decisionTimestamp > M15_MS * 2) return null;

  // Forex has no centralized traded-volume tape.  Keep the broker's tick
  // count as an explicitly labelled activity proxy and never relabel it as
  // exchange/centralized volume, even when MT5 exposes a realVolume field.
  if (selected.some((candle) => candle.tickVolume === null || candle.tickVolume < 0)) return null;
  const volumes = selected.map((candle) => candle.tickVolume!);

  const transactionCostReturn = Math.max(0, latest.spread * pointSize(symbol) / latest.close) * 1.15;
  const trueRanges = selected.map((candle, index) => {
    const previousClose = index > 0 ? selected[index - 1]!.close : candle.close;
    return Math.max(
      candle.high - candle.low,
      Math.abs(candle.high - previousClose),
      Math.abs(candle.low - previousClose)
    );
  });
  const atrWindow = trueRanges.slice(-Math.min(14, trueRanges.length));
  const atrReturn = atrWindow.reduce((sum, value) => sum + value, 0) / atrWindow.length / latest.close;
  const fastProfitRiskReturn = Math.max(atrReturn, transactionCostReturn * 2, 1e-8);

  return {
    timestamp: new Date(decisionTimestamp).toISOString(),
    timestamps: selected.map((candle) => new Date(candle.timestamp).toISOString()),
    futureTimestamps: Array.from(
      { length: predictionLength },
      (_, index) => new Date(decisionTimestamp + index * M15_MS).toISOString()
    ),
    opens: selected.map((candle) => candle.open),
    highs: selected.map((candle) => candle.high),
    lows: selected.map((candle) => candle.low),
    closes: selected.map((candle) => candle.close),
    volumes,
    volumeSemantics: 'broker_tick_volume',
    transactionCostReturn,
    fastProfitRiskReturn,
    marketDataContract: {
      version: FOUNDATION_OHLCV_CONTRACT_VERSION,
      pointInTimeSafe: true,
      closedCandlesOnly: true,
      timestampsAreBarOpen: true,
      noFutureTargetLeakage: true
    }
  };
}

async function candleSeries(symbol: string, limit: number, predictionLength: number): Promise<FoundationCandleSeries | null> {
  const response = await fetch(`${tradingBase()}/candles?symbol=${encodeURIComponent(symbol)}&timeframe=M15&limit=${limit}&include_current=false`, { signal: AbortSignal.timeout(45_000) });
  if (!response.ok) return null;
  const payload = await response.json().catch(() => null) as CandleResponse | Candle[] | null;
  const candles = Array.isArray(payload) ? payload : Array.isArray(payload?.candles) ? payload.candles : [];
  return prepareFoundationCandleSeries(candles, symbol, limit, predictionLength);
}

export async function runFoundationCli(
  payload: Record<string, unknown>,
  environmentOverrides: Record<string, string> = {}
): Promise<FoundationResponse> {
  const projectRoot = root();
  const python = process.env.PYTHON_EXECUTABLE ?? path.join(projectRoot, '.venv312', 'Scripts', 'python.exe');
  const workingDirectory = path.join(projectRoot, 'services', 'foundation-model');
  if (!existsSync(python)) return Promise.reject(new Error('FOUNDATION_MODEL_PYTHON_NOT_FOUND'));
  const result = await runJsonChildProcess({
    command: python,
    args: ['-m', 'app.cli'],
    cwd: workingDirectory,
    env: { ...process.env, ...environmentOverrides, PYTHONUNBUFFERED: '1' },
    payload,
    timeoutMs: foundationCliTimeoutMs()
  });
  if (result.timedOut) throw new Error('FOUNDATION_MODEL_CLI_TIMEOUT');
  if (result.code !== 0) {
    throw new Error(`FOUNDATION_MODEL_CLI_${result.code}:${result.stderr.slice(-500)}`);
  }
  try { return JSON.parse(result.stdout) as FoundationResponse; }
  catch { throw new Error('FOUNDATION_MODEL_INVALID_JSON'); }
}

async function recordForecast(response: FoundationResponse, forecast: FoundationForecast): Promise<boolean> {
  const recorded = await fetch(`${apiBase()}/v1/models/predictions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'x-internal-secret': internalSecret() },
    body: JSON.stringify({
      modelVersion: response.modelVersion,
      modelType: response.modelType,
      symbol: forecast.symbol,
      timeframe: forecast.timeframe,
      timestamp: forecast.timestamp,
      horizon: `${forecast.predictionLength * 15}m`,
      prediction: forecast.prediction,
      probabilityUp: forecast.probabilities['1'],
      probabilityDown: forecast.probabilities['-1'],
      probabilityNoTrade: forecast.probabilities['0'],
      confidence: forecast.confidence,
      featuresUsed: forecast.contextLength,
      metadata: {
        source: response.modelFamily ?? 'amazon_chronos_foundation',
        pipelineClass: response.pipelineClass ?? null,
        researchOnly: response.researchOnly,
        executionAllowed: response.executionAllowed,
        executionEligible: false,
        shadowOnly: response.shadowOnly,
        // Foundation forecasts are M15 path forecasts (normally 60m), while
        // the execution coordinator consumes exact M1 5m/15m/30m
        // first-passage opinions. Keep them observable and explicitly outside
        // shared Router feedback until a producer emits that exact contract;
        // never relabel or down-map a foundation horizon.
        feedbackEligible: false,
        coordinatorCompatibility: FOUNDATION_COORDINATOR_COMPATIBILITY,
        covariatesUsed: response.covariatesUsed === true,
        checkpointEvidencePolicy: response.checkpointEvidencePolicy ?? 'unknown',
        timestampSemantics: 'next_bar_open_after_completed_candle',
        license: response.license,
        expectedReturn: forecast.expectedReturn,
        medianReturn: forecast.medianReturn,
        lowerReturn: forecast.lowerReturn,
        upperReturn: forecast.upperReturn,
        edgeReturn: forecast.edgeReturn,
        probabilityMethod: forecast.probabilityMethod ?? 'quantile_cdf_approximation',
        probabilitiesAreQuantileApproximation: !forecast.probabilityMethod?.startsWith('empirical_'),
        ohlcvUsed: forecast.ohlcvUsed === true,
        volumeSemantics: forecast.volumeSemantics ?? null,
        pathDistribution: forecast.pathDistribution ?? null,
        fastProfitAudit: forecast.fastProfitAudit ?? null
      }
    }),
    signal: AbortSignal.timeout(15_000)
  });
  return recorded.ok;
}

const KRONOS_CAPABILITY_BLOCK_CODES = [
  'KRONOS_OFFICIAL_DEPENDENCY_MISSING',
  'KRONOS_OFFICIAL_DEPENDENCY_INVALID',
  'KRONOS_REPOSITORY_PATH_NOT_FOUND',
  'KRONOS_REPOSITORY_PATH_INVALID',
  'KRONOS_REPOSITORY_PATH_REQUIRED_FOR_OFFICIAL_SOURCE_VERIFICATION',
  'KRONOS_OFFICIAL_MODULE_SOURCE_UNVERIFIABLE',
  'KRONOS_OFFICIAL_MODULE_SOURCE_MISMATCH',
  'KRONOS_CHECKPOINT_UNAVAILABLE',
  'KRONOS_REQUIRES_LOCAL_FILES_ONLY_TRUE',
  'KRONOS_CPU_CHECKPOINT_UNSUPPORTED',
  'KRONOS_TOKENIZER_MISMATCH',
  'KRONOS_REQUIRES_PANDAS'
] as const;

export const kronosCapabilityBlock = (error: unknown): string | null => {
  const message = error instanceof Error ? error.message : String(error);
  return KRONOS_CAPABILITY_BLOCK_CODES.find((code) => message.includes(code)) ?? null;
};

type FoundationJobRuntime = {
  infer: (payload: Record<string, unknown>, environmentOverrides: Record<string, string>) => Promise<FoundationResponse>;
  record: (response: FoundationResponse, forecast: FoundationForecast) => Promise<boolean>;
  nowMs?: () => number;
  cadenceState?: FoundationProviderCadenceState;
};

const liveFoundationProviderCadenceState: FoundationProviderCadenceState = {
  lastStartedAtMs: new Map<string, number>()
};

export async function executeFoundationProviderJobs(
  jobs: FoundationProviderJob[],
  payload: Record<string, unknown>,
  available: Array<{ symbol: string; series: FoundationCandleSeries }>,
  runtime: FoundationJobRuntime = {
    infer: runFoundationCli,
    record: recordForecast
  }
): Promise<FoundationInferenceResult[]> {
  const results: FoundationInferenceResult[] = [];
  const cadenceState = runtime.cadenceState ?? liveFoundationProviderCadenceState;
  // Keep this loop serial: each child process may load a CPU foundation model,
  // so the next provider cannot start until the current provider has exited.
  for (const job of jobs) {
    if (job.intervalSeconds !== undefined) {
      const nowMs = runtime.nowMs?.() ?? Date.now();
      const lastStartedAtMs = cadenceState.lastStartedAtMs.get(job.key);
      if (
        lastStartedAtMs !== undefined
        && Math.max(0, nowMs - lastStartedAtMs) < job.intervalSeconds * 1_000
      ) {
        results.push(...available.map(({ symbol }) => ({
          symbol,
          status: 'skipped' as const,
          detail: `FOUNDATION_PROVIDER_CADENCE_WAITING:${job.key}`
        })));
        continue;
      }
      // Record the start, not only a successful result. A missing optional
      // dependency, timeout or invalid checkpoint must not be retried on each
      // outer scheduler tick before this provider's declared cadence.
      cadenceState.lastStartedAtMs.set(job.key, nowMs);
    }
    let response: FoundationResponse;
    try {
      response = await runtime.infer(
        payload,
        foundationProviderEnvironment(job)
      );
    } catch (error) {
      if (isFoundationInferenceTimeout(error)) {
        results.push(...available.map(({ symbol }) => ({
          symbol,
          status: 'skipped' as const,
          detail: `FOUNDATION_INFERENCE_DEFERRED_TIMEOUT:${job.key}`
        })));
        // Capacity pressure is shared by every local provider. Do not start a
        // second model after the first timed out; the serial research lane can
        // retry on its next cadence without reporting a Worker crash.
        break;
      }
      const blocked = kronosCapabilityBlock(error);
      if (blocked) {
        results.push(...available.map(({ symbol }) => ({
          symbol,
          status: 'skipped' as const,
          detail: `FOUNDATION_CAPABILITY_BLOCKED:${job.key}:${blocked}`
        })));
        continue;
      }
      if (job.optional) {
        const detail = error instanceof Error ? error.message.slice(-240) : String(error).slice(-240);
        results.push(...available.map(({ symbol }) => ({
          symbol,
          status: 'failed' as const,
          detail: `OPTIONAL_FOUNDATION_JOB_FAILED:${job.key}:${detail}`
        })));
        continue;
      }
      throw error;
    }
    if (response.executionAllowed !== false || response.researchOnly !== true || response.shadowOnly !== true) {
      throw new Error('FOUNDATION_EXECUTION_SCOPE_VIOLATION');
    }
    for (const forecast of response.results) {
      const recorded = await runtime.record(response, forecast);
      results.push({
        symbol: forecast.symbol,
        status: recorded ? 'predicted' : 'failed',
        detail: recorded ? `FOUNDATION_SHADOW_PREDICTION_RECORDED:${job.key}` : `FOUNDATION_PREDICTION_RECORD_FAILED:${job.key}`,
        prediction: forecast.prediction,
        confidence: forecast.confidence,
        modelVersion: response.modelVersion
      });
    }
  }
  return results;
}

export async function runFoundationInference(): Promise<FoundationInferenceResult[]> {
  if (!truthy('FOUNDATION_MODEL_ENABLED', true) || !truthy('FOUNDATION_MODEL_AUTO_RUN', false)) return [];
  const contextLength = Math.max(64, Math.min(512, Number.parseInt(process.env.FOUNDATION_MODEL_CONTEXT_LENGTH ?? '256', 10) || 256));
  const predictionLength = Math.max(1, Math.min(16, Number.parseInt(process.env.FOUNDATION_MODEL_PREDICTION_LENGTH ?? '4', 10) || 4));
  const prepared = await Promise.all(symbols().map(async (symbol) => ({ symbol, series: await candleSeries(symbol, contextLength, predictionLength) })));
  const available = prepared.filter((item): item is { symbol: string; series: FoundationCandleSeries } => item.series !== null);
  const results: FoundationInferenceResult[] = prepared.filter((item) => item.series === null).map((item) => ({ symbol: item.symbol, status: 'skipped', detail: 'INSUFFICIENT_INVALID_OR_UNAVAILABLE_CLOSED_CANDLES' }));
  if (!available.length) return results;
  const payload = {
    predictionLength,
    series: available.map(({ symbol, series }) => ({ symbol, timeframe: 'M15', ...series }))
  };
  results.push(...await executeFoundationProviderJobs(
    foundationProviderJobs(),
    payload,
    available
  ));
  return results;
}

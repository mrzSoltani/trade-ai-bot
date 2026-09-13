import { createHash } from 'node:crypto';
import { mkdir, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import path from 'node:path';
import {
  FOUNDATION_OHLCV_CONTRACT_VERSION,
  foundationProviderEnvironment,
  foundationProviderJobs,
  kronosCapabilityBlock,
  runFoundationCli,
  type FoundationCandleSeries,
  type FoundationForecast,
  type FoundationProviderJob,
  type FoundationResponse
} from './foundation-inference';

type RawCandle = {
  timestamp?: unknown;
  open?: unknown;
  high?: unknown;
  low?: unknown;
  close?: unknown;
  tickVolume?: unknown;
  spread?: unknown;
};

type ParsedCandle = {
  timestamp: number;
  open: number;
  high: number;
  low: number;
  close: number;
  tickVolume: number;
  spread: number;
};

export type FoundationHistoricalCase = {
  caseKey: string;
  symbol: string;
  originAt: string;
  outcomeAt: string;
  series: FoundationCandleSeries;
  actualReturn: number;
};

export type FoundationHistoricalPoint = {
  key: string;
  providerKey: string;
  provider: FoundationProviderJob['provider'];
  modelId: string;
  modelVersion: string;
  modelFamily: string;
  caseKey: string;
  symbol: string;
  originAt: string;
  outcomeAt: string;
  prediction: -1 | 0 | 1;
  actual: -1 | 0 | 1;
  probabilityDown: number;
  probabilityNoTrade: number;
  probabilityUp: number;
  confidence: number;
  actualReturn: number;
  expectedReturn: number;
  medianReturn: number;
  lowerReturn: number;
  upperReturn: number;
  edgeReturn: number;
  transactionCostReturn: number;
  directionalReturnAfterCost: number;
  activeDirectionHit: boolean | null;
  brierScore: number;
  absoluteError: number;
  zeroReturnBaselineAbsoluteError: number;
  intervalCovered: boolean;
};

type ProviderSummary = {
  providerKey: string;
  provider: FoundationProviderJob['provider'];
  modelId: string;
  modelVersion: string | null;
  modelFamily: string | null;
  status: 'evaluated' | 'blocked' | 'failed' | 'skipped';
  detail: string;
  metrics: ReturnType<typeof summarizePoints> | null;
};

export type FoundationHistoricalSnapshot = {
  schemaVersion: 'foundation-rolling-origin-evaluation-v1';
  generatedAt: string;
  updatedAt: string;
  status: 'completed' | 'partial' | 'blocked' | 'skipped';
  researchOnly: true;
  shadowOnly: true;
  executionAllowed: false;
  promotionEvidence: false;
  evidenceUse: 'historical_diagnostic_only_router_requires_live_prequential_feedback';
  config: {
    contextLength: number;
    predictionLength: number;
    historyBars: number;
    originStrideBars: number;
    originsPerSymbol: number;
    symbols: string[];
    maximumStoredPoints: number;
  };
  coverage: {
    casesSubmitted: number;
    symbolsSubmitted: number;
    periodStart: string | null;
    periodEnd: string | null;
    accumulatedPoints: number;
  };
  providers: ProviderSummary[];
  points: FoundationHistoricalPoint[];
};

type HistoricalRuntime = {
  infer: (
    payload: Record<string, unknown>,
    environmentOverrides: Record<string, string>
  ) => Promise<FoundationResponse>;
  fetchCandles: (symbol: string, limit: number) => Promise<RawCandle[]>;
  now: () => Date;
};

const M15_MS = 15 * 60 * 1_000;
const SNAPSHOT_SCHEMA = 'foundation-rolling-origin-evaluation-v1' as const;

const root = (): string => path.resolve(__dirname, '..', '..', '..');
const tradingBase = (): string =>
  (process.env.TRADING_ENGINE_URL ?? 'http://localhost:5002').replace(/\/$/, '');

const finite = (value: unknown): number | null => {
  if (value === null || value === undefined || value === '' || typeof value === 'boolean') return null;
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

const boundedInteger = (
  value: unknown,
  fallback: number,
  minimum: number,
  maximum: number
): number => {
  const parsed = Number.parseInt(String(value ?? ''), 10);
  return Math.max(minimum, Math.min(maximum, Number.isFinite(parsed) ? parsed : fallback));
};

const pointSize = (symbol: string): number => {
  if (symbol.includes('JPY')) return .001;
  if (symbol === 'XAUUSD' || symbol === 'DJIUSD') return .01;
  return .00001;
};

const configuredSymbols = (): string[] => [
  ...new Set(
    (process.env.FOUNDATION_MODEL_SYMBOLS ?? 'EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD')
      .split(',')
      .map((value) => value.trim().toUpperCase())
      .filter(Boolean)
  )
].slice(0, 10);

const snapshotPath = (): string => {
  const configured = process.env.FOUNDATION_HISTORICAL_EVAL_SNAPSHOT_PATH?.trim();
  return configured
    ? path.resolve(root(), configured)
    : path.join(root(), 'storage', 'runtime', 'foundation-historical-evaluation.json');
};

const parseCandles = (candles: RawCandle[]): ParsedCandle[] => {
  const parsed = candles.flatMap((candle): ParsedCandle[] => {
    const timestamp = timestampMs(candle.timestamp);
    const open = finite(candle.open);
    const high = finite(candle.high);
    const low = finite(candle.low);
    const close = finite(candle.close);
    const tickVolume = finite(candle.tickVolume);
    const spread = finite(candle.spread) ?? 0;
    if (
      timestamp === null || open === null || high === null || low === null || close === null
      || tickVolume === null || tickVolume < 0 || spread < 0
      || open <= 0 || high <= 0 || low <= 0 || close <= 0
      || high < Math.max(open, close) || low > Math.min(open, close) || high < low
    ) return [];
    return [{ timestamp, open, high, low, close, tickVolume, spread }];
  }).sort((left, right) => left.timestamp - right.timestamp);
  const unique = new Map<number, ParsedCandle>();
  for (const candle of parsed) unique.set(candle.timestamp, candle);
  return [...unique.values()].sort((left, right) => left.timestamp - right.timestamp);
};

const sha256 = (value: string): string =>
  createHash('sha256').update(value).digest('hex');

const transactionCostReturn = (symbol: string, candle: ParsedCandle): number =>
  Math.max(0, candle.spread * pointSize(symbol) / candle.close) * 1.15;

const fastProfitRiskReturn = (
  selected: ParsedCandle[],
  costReturn: number
): number => {
  const ranges = selected.map((candle, index) => {
    const previousClose = index > 0 ? selected[index - 1]!.close : candle.close;
    return Math.max(
      candle.high - candle.low,
      Math.abs(candle.high - previousClose),
      Math.abs(candle.low - previousClose)
    );
  });
  const atrWindow = ranges.slice(-Math.min(14, ranges.length));
  const atr = atrWindow.reduce((sum, value) => sum + value, 0) / atrWindow.length;
  return Math.max(atr / selected.at(-1)!.close, costReturn * 2, 1e-8);
};

const futureIsContiguous = (
  candles: ParsedCandle[],
  originIndex: number,
  predictionLength: number
): boolean => {
  for (let step = 1; step <= predictionLength; step += 1) {
    if (
      candles[originIndex + step]!.timestamp
      - candles[originIndex + step - 1]!.timestamp !== M15_MS
    ) return false;
  }
  return true;
};

export function buildFoundationHistoricalCase(
  candles: RawCandle[],
  symbol: string,
  originIndex: number,
  contextLength: number,
  predictionLength: number
): FoundationHistoricalCase | null {
  const parsed = parseCandles(candles);
  if (
    originIndex < contextLength - 1
    || originIndex + predictionLength >= parsed.length
    || !futureIsContiguous(parsed, originIndex, predictionLength)
  ) return null;
  const selected = parsed.slice(originIndex - contextLength + 1, originIndex + 1);
  if (selected.length !== contextLength) return null;
  const latest = selected.at(-1)!;
  const decisionTimestamp = latest.timestamp + M15_MS;
  const futureTimestamps = Array.from(
    { length: predictionLength },
    (_, index) => new Date(decisionTimestamp + index * M15_MS).toISOString()
  );
  const actualFuture = parsed.slice(originIndex + 1, originIndex + predictionLength + 1);
  if (
    actualFuture.length !== predictionLength
    || actualFuture.some(
      (candle, index) => candle.timestamp !== decisionTimestamp + index * M15_MS
    )
  ) return null;
  const costReturn = transactionCostReturn(symbol, latest);
  const series: FoundationCandleSeries = {
    timestamp: new Date(decisionTimestamp).toISOString(),
    timestamps: selected.map((candle) => new Date(candle.timestamp).toISOString()),
    futureTimestamps,
    opens: selected.map((candle) => candle.open),
    highs: selected.map((candle) => candle.high),
    lows: selected.map((candle) => candle.low),
    closes: selected.map((candle) => candle.close),
    volumes: selected.map((candle) => candle.tickVolume),
    volumeSemantics: 'broker_tick_volume',
    transactionCostReturn: costReturn,
    fastProfitRiskReturn: fastProfitRiskReturn(selected, costReturn),
    marketDataContract: {
      version: FOUNDATION_OHLCV_CONTRACT_VERSION,
      pointInTimeSafe: true,
      closedCandlesOnly: true,
      timestampsAreBarOpen: true,
      noFutureTargetLeakage: true
    }
  };
  const actualFinal = actualFuture.at(-1)!;
  const actualReturn = actualFinal.close / latest.close - 1;
  const caseKey = sha256([
    symbol,
    series.timestamp,
    contextLength,
    predictionLength,
    FOUNDATION_OHLCV_CONTRACT_VERSION
  ].join('|')).slice(0, 24);
  return {
    caseKey,
    symbol,
    originAt: series.timestamp,
    outcomeAt: new Date(actualFinal.timestamp + M15_MS).toISOString(),
    series,
    actualReturn
  };
}

const evenlySpaced = <T>(values: T[], limit: number): T[] => {
  if (values.length <= limit) return values;
  const selected: T[] = [];
  const used = new Set<number>();
  for (let index = 0; index < limit; index += 1) {
    const position = Math.min(
      values.length - 1,
      Math.floor(((index + .5) / limit) * values.length)
    );
    if (!used.has(position)) {
      selected.push(values[position]!);
      used.add(position);
    }
  }
  if (selected.length && !used.has(values.length - 1)) {
    selected[selected.length - 1] = values.at(-1)!;
  }
  return selected;
};

export function selectFoundationHistoricalCases(
  candlesBySymbol: Record<string, RawCandle[]>,
  options: {
    contextLength: number;
    predictionLength: number;
    originStrideBars: number;
    originsPerSymbol: number;
    excludedCaseKeys?: Set<string>;
  }
): FoundationHistoricalCase[] {
  const output: FoundationHistoricalCase[] = [];
  for (const symbol of Object.keys(candlesBySymbol).sort()) {
    const raw = candlesBySymbol[symbol] ?? [];
    const parsed = parseCandles(raw);
    const candidates: FoundationHistoricalCase[] = [];
    for (
      let index = options.contextLength - 1;
      index + options.predictionLength < parsed.length;
      index += options.originStrideBars
    ) {
      const built = buildFoundationHistoricalCase(
        parsed,
        symbol,
        index,
        options.contextLength,
        options.predictionLength
      );
      if (built && !options.excludedCaseKeys?.has(built.caseKey)) candidates.push(built);
    }
    // Always consider the newest fully matured, contiguous origin so every
    // cycle contains recent-regime evidence alongside the historical grid.
    for (
      let index = parsed.length - options.predictionLength - 1;
      index >= options.contextLength - 1;
      index -= 1
    ) {
      const latest = buildFoundationHistoricalCase(
        parsed,
        symbol,
        index,
        options.contextLength,
        options.predictionLength
      );
      if (latest && !options.excludedCaseKeys?.has(latest.caseKey)) {
        if (!candidates.some((item) => item.caseKey === latest.caseKey)) candidates.push(latest);
        break;
      }
    }
    output.push(...evenlySpaced(
      candidates.sort((left, right) => left.originAt.localeCompare(right.originAt)),
      options.originsPerSymbol
    ));
  }
  return output.sort((left, right) =>
    left.originAt.localeCompare(right.originAt) || left.symbol.localeCompare(right.symbol)
  ).slice(0, 20);
}

const boundedProbability = (value: unknown): number => {
  const parsed = finite(value);
  return parsed !== null ? Math.max(0, Math.min(1, parsed)) : 0;
};

const actualDirection = (actualReturn: number, edgeReturn: number): -1 | 0 | 1 =>
  actualReturn > edgeReturn ? 1 : actualReturn < -edgeReturn ? -1 : 0;

export function evaluateFoundationForecast(
  job: FoundationProviderJob,
  response: FoundationResponse,
  forecast: FoundationForecast,
  evaluationCase: FoundationHistoricalCase
): FoundationHistoricalPoint {
  const probabilityDown = boundedProbability(forecast.probabilities['-1']);
  const probabilityNoTrade = boundedProbability(forecast.probabilities['0']);
  const probabilityUp = boundedProbability(forecast.probabilities['1']);
  const probabilityTotal = probabilityDown + probabilityNoTrade + probabilityUp;
  if (!(probabilityTotal > 0) || Math.abs(probabilityTotal - 1) > .08) {
    throw new Error('FOUNDATION_HISTORICAL_PROBABILITY_CONTRACT_INVALID');
  }
  const normalized = {
    '-1': probabilityDown / probabilityTotal,
    '0': probabilityNoTrade / probabilityTotal,
    '1': probabilityUp / probabilityTotal
  };
  const actual = actualDirection(evaluationCase.actualReturn, forecast.edgeReturn);
  const labels: Array<-1 | 0 | 1> = [-1, 0, 1];
  const brierScore = labels.reduce<number>((sum, label) => sum + (
    normalized[String(label) as '-1' | '0' | '1'] - (actual === label ? 1 : 0)
  ) ** 2, 0) / labels.length;
  const active = forecast.prediction !== 0;
  const directionalReturnAfterCost = active
    ? forecast.prediction * evaluationCase.actualReturn
      - evaluationCase.series.transactionCostReturn
    : 0;
  const key = [job.key, response.modelVersion, evaluationCase.caseKey].join(':');
  return {
    key,
    providerKey: job.key,
    provider: job.provider,
    modelId: job.modelId,
    modelVersion: response.modelVersion,
    modelFamily: response.modelFamily ?? 'unknown_foundation_family',
    caseKey: evaluationCase.caseKey,
    symbol: evaluationCase.symbol,
    originAt: evaluationCase.originAt,
    outcomeAt: evaluationCase.outcomeAt,
    prediction: forecast.prediction,
    actual,
    probabilityDown: normalized['-1'],
    probabilityNoTrade: normalized['0'],
    probabilityUp: normalized['1'],
    confidence: forecast.confidence,
    actualReturn: evaluationCase.actualReturn,
    expectedReturn: forecast.expectedReturn,
    medianReturn: forecast.medianReturn,
    lowerReturn: forecast.lowerReturn,
    upperReturn: forecast.upperReturn,
    edgeReturn: forecast.edgeReturn,
    transactionCostReturn: evaluationCase.series.transactionCostReturn,
    directionalReturnAfterCost,
    activeDirectionHit: active ? forecast.prediction === actual : null,
    brierScore,
    absoluteError: Math.abs(forecast.medianReturn - evaluationCase.actualReturn),
    zeroReturnBaselineAbsoluteError: Math.abs(evaluationCase.actualReturn),
    intervalCovered:
      evaluationCase.actualReturn >= forecast.lowerReturn
      && evaluationCase.actualReturn <= forecast.upperReturn
  };
}

const mean = (values: number[]): number | null => values.length
  ? values.reduce((sum, value) => sum + value, 0) / values.length
  : null;

const summarizePoints = (points: FoundationHistoricalPoint[]) => {
  const active = points.filter((point) => point.prediction !== 0);
  const mae = mean(points.map((point) => point.absoluteError));
  const baselineMae = mean(points.map((point) => point.zeroReturnBaselineAbsoluteError));
  const bySymbol = Object.fromEntries(
    [...new Set(points.map((point) => point.symbol))].sort().map((symbol) => {
      const rows = points.filter((point) => point.symbol === symbol);
      const activeRows = rows.filter((point) => point.prediction !== 0);
      return [symbol, {
        samples: rows.length,
        activePredictions: activeRows.length,
        activeHitRate: activeRows.length
          ? activeRows.filter((point) => point.activeDirectionHit).length / activeRows.length
          : null,
        netDirectionalReturnAfterCost: activeRows.reduce(
          (sum, point) => sum + point.directionalReturnAfterCost,
          0
        )
      }];
    })
  );
  return {
    samples: points.length,
    activePredictions: active.length,
    independentDays: new Set(points.map((point) => point.originAt.slice(0, 10))).size,
    periodStart: points.length ? points[0]!.originAt : null,
    periodEnd: points.length ? points.at(-1)!.outcomeAt : null,
    activeHitRate: active.length
      ? active.filter((point) => point.activeDirectionHit).length / active.length
      : null,
    netDirectionalReturnAfterCost: active.reduce(
      (sum, point) => sum + point.directionalReturnAfterCost,
      0
    ),
    averageDirectionalReturnAfterCost: active.length
      ? active.reduce((sum, point) => sum + point.directionalReturnAfterCost, 0) / active.length
      : null,
    brierScore: mean(points.map((point) => point.brierScore)),
    medianForecastMae: mae,
    zeroReturnBaselineMae: baselineMae,
    maeImprovementVsZeroReturn: mae !== null && baselineMae !== null
      ? baselineMae - mae
      : null,
    intervalCoverage: points.length
      ? points.filter((point) => point.intervalCovered).length / points.length
      : null,
    bySymbol
  };
};

export const fetchFoundationHistoricalCandles = async (
  symbol: string,
  limit: number,
  fetchImpl: typeof fetch = fetch
): Promise<RawCandle[]> => {
  const output: RawCandle[] = [];
  const pageLimit = 5_000;
  let startPosition = 0;
  while (output.length < limit) {
    const requested = Math.min(pageLimit, limit - output.length);
    const response = await fetchImpl(
      `${tradingBase()}/candles?symbol=${encodeURIComponent(symbol)}&timeframe=M15&limit=${requested}&include_current=false&start_pos=${startPosition}`,
      { signal: AbortSignal.timeout(120_000) }
    );
    if (!response.ok) {
      throw new Error(`FOUNDATION_HISTORICAL_CANDLES_HTTP_${response.status}:${symbol}`);
    }
    const payload = await response.json().catch(() => null) as unknown;
    if (!Array.isArray(payload)) {
      throw new Error(`FOUNDATION_HISTORICAL_CANDLES_INVALID:${symbol}`);
    }
    const page = payload as RawCandle[];
    output.push(...page);
    if (page.length < requested) break;
    startPosition += page.length;
  }
  return output.slice(0, limit);
};

const readSnapshot = async (target: string): Promise<FoundationHistoricalSnapshot | null> => {
  try {
    const raw = await readFile(target, 'utf8');
    if (raw.length > 8 * 1024 * 1024) return null;
    const parsed = JSON.parse(raw) as FoundationHistoricalSnapshot;
    return parsed?.schemaVersion === SNAPSHOT_SCHEMA
      && parsed.executionAllowed === false
      && Array.isArray(parsed.points)
      && parsed.points.length <= 5_000
      ? parsed
      : null;
  } catch {
    return null;
  }
};

const writeSnapshot = async (
  target: string,
  snapshot: FoundationHistoricalSnapshot
): Promise<void> => {
  await mkdir(path.dirname(target), { recursive: true });
  const temporary = `${target}.${process.pid}.${Date.now()}.tmp`;
  await writeFile(temporary, `${JSON.stringify(snapshot, null, 2)}\n`, 'utf8');
  try {
    await replaceFoundationHistoricalSnapshotFile(temporary, target);
  } finally {
    await unlink(temporary).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== 'ENOENT') throw error;
    });
  }
};

const RETRYABLE_WINDOWS_RENAME_ERRORS = new Set(['EPERM', 'EACCES', 'EBUSY']);

/** Keep the previous complete snapshot visible while a Windows reader lock clears. */
export async function replaceFoundationHistoricalSnapshotFile(
  source: string,
  destination: string,
  renameFile: (from: string, to: string) => Promise<void> = rename,
  wait: (milliseconds: number) => Promise<void> = (milliseconds) =>
    new Promise((resolveWait) => setTimeout(resolveWait, milliseconds))
): Promise<void> {
  const maximumAttempts = 9;
  for (let attempt = 0; attempt < maximumAttempts; attempt += 1) {
    try {
      await renameFile(source, destination);
      return;
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code ?? '';
      if (!RETRYABLE_WINDOWS_RENAME_ERRORS.has(code) || attempt === maximumAttempts - 1) {
        throw error;
      }
      await wait(Math.min(1_000, 25 * (2 ** attempt)));
    }
  }
}

const validateResponseScope = (response: FoundationResponse): void => {
  if (
    response.researchOnly !== true
    || response.shadowOnly !== true
    || response.executionAllowed !== false
  ) throw new Error('FOUNDATION_HISTORICAL_EXECUTION_SCOPE_VIOLATION');
};

const forecastMap = (response: FoundationResponse): Map<string, FoundationForecast> => {
  const output = new Map<string, FoundationForecast>();
  for (const forecast of response.results) {
    const key = `${forecast.symbol.toUpperCase()}|${forecast.timestamp ?? ''}`;
    if (output.has(key)) throw new Error('FOUNDATION_HISTORICAL_DUPLICATE_FORECAST');
    output.set(key, forecast);
  }
  return output;
};

export async function runFoundationHistoricalEvaluation(
  runtime: HistoricalRuntime = {
    infer: runFoundationCli,
    fetchCandles: fetchFoundationHistoricalCandles,
    now: () => new Date()
  }
): Promise<FoundationHistoricalSnapshot> {
  const contextLength = boundedInteger(
    process.env.FOUNDATION_HISTORICAL_EVAL_CONTEXT_LENGTH
      ?? process.env.FOUNDATION_MODEL_CONTEXT_LENGTH,
    256,
    64,
    512
  );
  const predictionLength = boundedInteger(
    process.env.FOUNDATION_HISTORICAL_EVAL_PREDICTION_LENGTH
      ?? process.env.FOUNDATION_MODEL_PREDICTION_LENGTH,
    4,
    1,
    16
  );
  const historyBars = boundedInteger(
    process.env.FOUNDATION_HISTORICAL_EVAL_HISTORY_BARS,
    40_000,
    contextLength + predictionLength + 64,
    100_000
  );
  const originStrideBars = boundedInteger(
    process.env.FOUNDATION_HISTORICAL_EVAL_ORIGIN_STRIDE_BARS,
    16,
    1,
    96
  );
  const symbols = configuredSymbols();
  const maximumPerSymbol = Math.max(1, Math.floor(20 / Math.max(1, symbols.length)));
  const originsPerSymbol = boundedInteger(
    process.env.FOUNDATION_HISTORICAL_EVAL_ORIGINS_PER_SYMBOL,
    Math.min(4, maximumPerSymbol),
    1,
    maximumPerSymbol
  );
  const maximumStoredPoints = boundedInteger(
    process.env.FOUNDATION_HISTORICAL_EVAL_MAX_STORED_POINTS,
    2_000,
    100,
    5_000
  );
  const target = snapshotPath();
  const previous = await readSnapshot(target);
  const jobs = foundationProviderJobs();
  const primary = jobs[0]!;
  const excluded = new Set(
    (previous?.points ?? [])
      .filter((point) => point.providerKey === primary.key && point.modelId === primary.modelId)
      .map((point) => point.caseKey)
  );
  const candlesBySymbol = Object.fromEntries(await Promise.all(
    symbols.map(async (symbol) => [symbol, await runtime.fetchCandles(symbol, historyBars)] as const)
  ));
  const cases = selectFoundationHistoricalCases(candlesBySymbol, {
    contextLength,
    predictionLength,
    originStrideBars,
    originsPerSymbol,
    excludedCaseKeys: excluded
  });
  const now = runtime.now().toISOString();
  const newPoints: FoundationHistoricalPoint[] = [];
  const providerResults: Array<Omit<ProviderSummary, 'metrics'>> = [];
  if (cases.length) {
    const payload = {
      predictionLength,
      series: cases.map((item) => ({
        symbol: item.symbol,
        timeframe: 'M15',
        ...item.series
      }))
    };
    for (const job of jobs) {
      try {
        const response = await runtime.infer(
          payload,
          foundationProviderEnvironment(job)
        );
        validateResponseScope(response);
        const forecasts = forecastMap(response);
        for (const evaluationCase of cases) {
          const forecast = forecasts.get(`${evaluationCase.symbol}|${evaluationCase.originAt}`);
          if (!forecast) throw new Error('FOUNDATION_HISTORICAL_FORECAST_CASE_MISMATCH');
          newPoints.push(evaluateFoundationForecast(job, response, forecast, evaluationCase));
        }
        providerResults.push({
          providerKey: job.key,
          provider: job.provider,
          modelId: job.modelId,
          modelVersion: response.modelVersion,
          modelFamily: response.modelFamily ?? null,
          status: 'evaluated',
          detail: 'ROLLING_ORIGIN_EVALUATION_COMPLETED'
        });
      } catch (error) {
        const blocked = kronosCapabilityBlock(error);
        providerResults.push({
          providerKey: job.key,
          provider: job.provider,
          modelId: job.modelId,
          modelVersion: null,
          modelFamily: null,
          status: blocked ? 'blocked' : 'failed',
          detail: blocked
            ? `FOUNDATION_CAPABILITY_BLOCKED:${blocked}`
            : (error instanceof Error ? error.message.slice(-300) : 'FOUNDATION_HISTORICAL_EVALUATION_FAILED')
        });
      }
    }
  }
  const pointMap = new Map<string, FoundationHistoricalPoint>();
  for (const point of [...(previous?.points ?? []), ...newPoints]) pointMap.set(point.key, point);
  const points = [...pointMap.values()]
    .sort((left, right) => left.originAt.localeCompare(right.originAt) || left.key.localeCompare(right.key))
    .slice(-maximumStoredPoints);
  const providers: ProviderSummary[] = providerResults.length
    ? providerResults.map((provider) => {
        const providerPoints = points.filter((point) =>
          point.providerKey === provider.providerKey
          && (
            provider.modelVersion === null
            || point.modelVersion === provider.modelVersion
          )
        );
        return {
          ...provider,
          metrics: providerPoints.length ? summarizePoints(providerPoints) : null
        };
      })
    : (previous?.providers ?? []).map((provider) => ({
        ...provider,
        status: 'skipped',
        detail: 'NO_NEW_UNEVALUATED_ROLLING_ORIGINS'
      }));
  const evaluatedProviders = providers.filter((provider) => provider.status === 'evaluated').length;
  const status: FoundationHistoricalSnapshot['status'] = cases.length === 0
    ? 'skipped'
    : evaluatedProviders === providers.length
      ? 'completed'
      : evaluatedProviders > 0
        ? 'partial'
        : 'blocked';
  const snapshot: FoundationHistoricalSnapshot = {
    schemaVersion: SNAPSHOT_SCHEMA,
    generatedAt: previous?.generatedAt ?? now,
    updatedAt: now,
    status,
    researchOnly: true,
    shadowOnly: true,
    executionAllowed: false,
    promotionEvidence: false,
    evidenceUse: 'historical_diagnostic_only_router_requires_live_prequential_feedback',
    config: {
      contextLength,
      predictionLength,
      historyBars,
      originStrideBars,
      originsPerSymbol,
      symbols,
      maximumStoredPoints
    },
    coverage: {
      casesSubmitted: cases.length,
      symbolsSubmitted: new Set(cases.map((item) => item.symbol)).size,
      periodStart: cases.length ? cases[0]!.originAt : null,
      periodEnd: cases.length ? cases.at(-1)!.outcomeAt : null,
      accumulatedPoints: points.length
    },
    providers,
    points
  };
  await writeSnapshot(target, snapshot);
  return snapshot;
}

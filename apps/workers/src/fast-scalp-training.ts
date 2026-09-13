import { buildFastScalpTrainingRows, FAST_SCALP_FEATURE_NAMES, type FastScalpSample } from './fast-scalp-features';
import { fetchMatureDemoExperiences, type MatureDemoExperience } from './demo-experience';

type ApiEnvelope<T> = { success?: boolean; data?: T; error?: string | null };
type TrainingResponse = { run_id?: string; model_version?: string; status?: 'trained' | 'rejected'; metrics?: Record<string, number>; artifact_path?: string | null };
type FastDataResponse = FastScalpSample[];

export type FastScalpTrainingResult = {
  component: 'fast_scalp_model';
  status: 'trained' | 'rejected' | 'skipped' | 'failed';
  detail: string;
  samples?: number;
  version?: string;
  metrics?: Record<string, number>;
};

const truthy = (name: string, fallback = false): boolean =>
  (process.env[name] ?? String(fallback)).toLowerCase() === 'true';
const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const tradingBase = (): string => (process.env.TRADING_ENGINE_URL ?? 'http://localhost:5002').replace(/\/$/, '');
const modelTrainingBase = (): string => (process.env.MODEL_TRAINING_URL ?? 'http://localhost:5006').replace(/\/$/, '');
const symbols = (): string[] => (process.env.TRADE_SYMBOLS ?? 'EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD').split(',').map((value) => value.trim().toUpperCase()).filter(Boolean);
const openingSeconds = (): number => Math.max(1, Math.min(20, Number.parseInt(process.env.FAST_SCALP_OPENING_SECONDS ?? '5', 10) || 5));
const historyBars = (): number => Math.max(1000, Math.min(20000, Number.parseInt(process.env.FAST_SCALP_HISTORY_BARS ?? '10000', 10) || 10000));
const maxRowsPerSymbol = (): number => Math.max(500, Math.min(10_000, Number.parseInt(process.env.FAST_SCALP_MAX_ROWS_PER_SYMBOL ?? '3000', 10) || 3000));
const demoReplayLimit = (): number => Math.max(0, Math.min(5_000, Number.parseInt(process.env.FAST_SCALP_DEMO_REPLAY_LIMIT ?? '1000', 10) || 1000));

const replayKey = (symbol: string, timestamp: string): string => {
  const parsed = new Date(timestamp).getTime();
  return `${symbol.toUpperCase()}:${Number.isFinite(parsed) ? parsed : timestamp}`;
};

/**
 * Replace matching historical labels with realized demo outcomes. We do not
 * duplicate samples: replay changes the ground truth/cost for an observed bar
 * while preserving chronological splits and preventing a small burst of demo
 * trades from dominating the training set.
 */
export function mergeFastScalpDemoReplay(
  rows: ReturnType<typeof buildFastScalpTrainingRows>,
  experiences: MatureDemoExperience[]
): number {
  const byBar = new Map(rows.map((row) => [replayKey(row.symbol, row.timestamp), row]));
  let merged = 0;
  for (const experience of experiences) {
    if (
      experience.strategy !== 'fast_scalp'
      || experience.featureNames.join('\u001f') !== FAST_SCALP_FEATURE_NAMES.join('\u001f')
      || experience.features.length !== FAST_SCALP_FEATURE_NAMES.length
      || experience.features.some((value) => !Number.isFinite(value))
    ) continue;
    const target = byBar.get(replayKey(experience.symbol, experience.timestamp));
    if (!target) continue;
    const marketReturn = experience.marketReturn ?? experience.grossReturn;
    if (!Number.isFinite(marketReturn)) continue;
    target.features = [...experience.features];
    target.labelDirection = experience.labelDirection;
    target.rawReturn = marketReturn;
    target.estimatedTotalCostReturn = Math.max(0, experience.actualCostReturn ?? experience.estimatedCostReturn ?? target.estimatedTotalCostReturn ?? 0);
    merged += 1;
  }
  return merged;
}

async function readJson<T>(response: Response): Promise<T> {
  const payload = await response.json().catch(() => null) as T | { detail?: unknown; error?: unknown } | null;
  if (!response.ok || payload === null) {
    const value = payload && typeof payload === 'object' ? payload as Record<string, unknown> : {};
    throw new Error(String(value.detail ?? value.error ?? `HTTP_${response.status}`));
  }
  return payload as T;
}

async function fastData(symbol: string): Promise<FastDataResponse> {
  const query = new URLSearchParams({
    symbol,
    limit: String(historyBars()),
    opening_seconds: String(openingSeconds()),
    include_current: 'false',
    include_history_opening: 'true'
  });
  let lastError: unknown;
  for (let attempt = 1; attempt <= 3; attempt += 1) {
    try {
      const response = await fetch(`${tradingBase()}/fast-scalp/data?${query.toString()}`, { signal: AbortSignal.timeout(300_000) });
      return await readJson<FastDataResponse>(response);
    } catch (error) {
      lastError = error;
      if (attempt < 3) await new Promise((resolve) => setTimeout(resolve, attempt * 750));
    }
  }
  throw new Error(`FAST_SCALP_DATA_FETCH_FAILED:${symbol}:${lastError instanceof Error ? lastError.message : 'UNKNOWN_ERROR'}`);
}

export async function runFastScalpTraining(): Promise<FastScalpTrainingResult> {
  if (!truthy('FAST_SCALP_TRAINING_ENABLED', true)) return { component: 'fast_scalp_model', status: 'skipped', detail: 'FAST_SCALP_TRAINING_DISABLED' };
  const rows = [] as ReturnType<typeof buildFastScalpTrainingRows>;
  const perSymbol: Record<string, number> = {};
  let demoReplaySamples = 0;
  try {
    // Keep the bootstrap strictly sequential: MT5 tick history and the model
    // request are the two largest memory consumers on the small server.
    for (const symbol of symbols()) {
      const data = await fastData(symbol);
      const allSymbolRows = buildFastScalpTrainingRows(data, symbol, openingSeconds());
      // Keep the most recent, contiguous window per instrument.  This bounds
      // the JSON request and heap while retaining enough history for a
      // purged temporal split; the raw bootstrap can still be widened later.
      const symbolRows = allSymbolRows.slice(-maxRowsPerSymbol());
      perSymbol[symbol] = symbolRows.length;
      rows.push(...symbolRows);
      console.info(JSON.stringify({ service: 'workers', event: 'fast_scalp_symbol_dataset', symbol, samples: symbolRows.length, availableSamples: allSymbolRows.length, bars: data.length }));
    }
    rows.sort((left, right) => new Date(left.timestamp).getTime() - new Date(right.timestamp).getTime() || left.symbol.localeCompare(right.symbol));
    if (demoReplayLimit() > 0) {
      try {
        const experiences = await fetchMatureDemoExperiences('fast_scalp', demoReplayLimit());
        demoReplaySamples = mergeFastScalpDemoReplay(rows, experiences);
      } catch (error) {
        // Historical training remains available if the optional demo journal
        // is temporarily unavailable. The failure is visible in worker logs.
        console.warn(JSON.stringify({ service: 'workers', event: 'fast_scalp_demo_replay_unavailable', detail: error instanceof Error ? error.message : 'UNKNOWN_ERROR' }));
      }
    }
    const minimum = Math.max(500, Number.parseInt(process.env.FAST_SCALP_MIN_TRAINING_SAMPLES ?? '1000', 10) || 1000);
    if (rows.length < minimum) return { component: 'fast_scalp_model', status: 'skipped', detail: 'INSUFFICIENT_FAST_SCALP_SAMPLES', samples: rows.length };
    const runId = `fast-scalp-m1-${new Date().toISOString().replace(/[-:.TZ]/g, '')}`;
    const response = await fetch(`${modelTrainingBase()}/train`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        run_id: runId,
        model_type: 'entry_decision_model',
        algorithm: process.env.FAST_SCALP_TRAINING_ALGORITHM ?? 'logistic_regression',
        features: rows.map((row) => row.features),
        labels: rows.map((row) => row.labelDirection ?? 0),
        timestamps: rows.map((row) => row.timestamp),
        symbols: rows.map((row) => row.symbol),
        returns: rows.map((row) => row.rawReturn ?? 0),
        transaction_costs: rows.map((row) => row.estimatedTotalCostReturn ?? 0),
        feature_names: [...FAST_SCALP_FEATURE_NAMES],
        purge_bars: 1,
        purge_gap_samples: Math.max(1, symbols().length),
        transaction_cost_bps: 0
      }),
      signal: AbortSignal.timeout(600_000)
    });
    const training = await readJson<TrainingResponse>(response);
    const detail = training.status === 'trained'
      ? 'M1_OPENING_AWARE_COST_AWARE_TRAINING_COMPLETED'
      : `MODEL_${training.status?.toUpperCase() ?? 'INVALID_RESPONSE'}`;
    const metrics = { ...(training.metrics ?? {}), demo_replay_samples: demoReplaySamples };
    console.info(JSON.stringify({ service: 'workers', event: 'fast_scalp_training_result', detail, samples: rows.length, demoReplaySamples, perSymbol, metrics }));
    return {
      component: 'fast_scalp_model',
      status: training.status === 'trained' ? 'trained' : 'rejected',
      detail,
      samples: rows.length,
      version: training.model_version,
      metrics
    };
  } catch (error) {
    return { component: 'fast_scalp_model', status: 'failed', detail: error instanceof Error ? error.message : 'FAST_SCALP_TRAINING_ERROR', samples: rows.length };
  }
}

export type DatasetRow = {
  timestamp: string;
  symbol: string;
  price: number;
  features: number[];
  labelDirection: -1 | 0 | 1;
  return1h: number;
  transactionCost: number;
  atr?: number;
  isNewsBlackout?: boolean;
};
export type TechnicalDataset = { featureNames: string[]; rows: DatasetRow[] };
type ModelTrainingResponse = { run_id?: string; model_version?: string; status?: 'trained' | 'rejected'; metrics?: Record<string, number>; artifact_path?: string | null };
type RlTrainingResponse = { run_id?: string; policy_version?: string; status?: 'evaluated' | 'rejected'; metrics?: Record<string, number>; artifact_path?: string | null };
export type ResearchTrainingResult = {
  component: 'technical_model' | 'rl_policy';
  status: 'trained' | 'evaluated' | 'skipped' | 'failed';
  detail: string;
  samples?: number;
  version?: string;
  metrics?: Record<string, number>;
};

const truthy = (name: string, fallback = false): boolean => (process.env[name] ?? String(fallback)).toLowerCase() === 'true';
const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const internalSecret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const modelTrainingBase = (): string => (process.env.MODEL_TRAINING_URL ?? 'http://localhost:5006').replace(/\/$/, '');
const rlBase = (): string => (process.env.RL_LAB_URL ?? 'http://localhost:5005').replace(/\/$/, '');
const numeric = (value: unknown): number => typeof value === 'number' && Number.isFinite(value) ? value : Number.NaN;

export async function technicalDataset(limit: number, symbol?: string): Promise<TechnicalDataset> {
  const query = new URLSearchParams({ limit: String(limit) });
  if (symbol) query.set('symbol', symbol);
  const response = await fetch(`${apiBase()}/v1/research/datasets/technical-direction?${query.toString()}`, { headers: { 'x-internal-secret': internalSecret() }, signal: AbortSignal.timeout(90_000) });
  const payload = await response.json().catch(() => null) as { success?: boolean; data?: { featureNames?: unknown; rows?: unknown[] }; error?: string } | null;
  if (!response.ok || !payload?.success || !payload.data) throw new Error(payload?.error ?? `TECHNICAL_DATASET_HTTP_${response.status}`);
  const rows = (payload.data.rows ?? []).flatMap((value): DatasetRow[] => {
    if (!value || typeof value !== 'object') return [];
    const item = value as Record<string, unknown>;
    const features = Array.isArray(item.features) ? item.features.map(numeric) : [];
    const price = numeric(item.price);
    const rawLabel = numeric(item.labelDirection ?? item.label ?? item.labelUp1h);
    const labelDirection = rawLabel > 0 ? 1 : rawLabel < 0 ? -1 : 0;
    const return1h = numeric(item.return1h);
    const transactionCost = numeric(item.transactionCost ?? item.estimatedTotalCostReturn ?? item.costThreshold);
    const timestamp = String(item.timestamp ?? '');
    return typeof item.symbol !== 'string' || !timestamp || !features.length || features.some((feature) => !Number.isFinite(feature)) || !Number.isFinite(price) || !Number.isFinite(rawLabel)
      ? []
      : [{ timestamp, symbol: item.symbol, price, features, labelDirection, return1h: Number.isFinite(return1h) ? return1h : 0, transactionCost: Number.isFinite(transactionCost) ? transactionCost : 0, atr: Number.isFinite(numeric(item.atr)) ? numeric(item.atr) : undefined, isNewsBlackout: item.isNewsBlackout === true }];
  });
  const featureNames = Array.isArray(payload.data.featureNames) ? payload.data.featureNames.filter((value): value is string => typeof value === 'string') : [];
  return { featureNames, rows };
}

export async function runResearchTraining(force = false): Promise<ResearchTrainingResult[]> {
  const results: ResearchTrainingResult[] = [];
  if (!truthy('MODEL_TRAINING_ENABLED', true)) {
    results.push({ component: 'technical_model', status: 'skipped', detail: 'MODEL_TRAINING_DISABLED' });
    return results;
  }
  if (!force && !truthy('MODEL_TRAINING_AUTO_RUN', true)) {
    results.push({ component: 'technical_model', status: 'skipped', detail: 'MODEL_TRAINING_AUTO_RUN_DISABLED' });
    return results;
  }
  let dataset: TechnicalDataset;
  try { dataset = await technicalDataset(Math.max(1000, Math.min(50_000, Number.parseInt(process.env.MODEL_TRAINING_DATASET_LIMIT ?? '20000', 10) || 20000))); }
  catch (error) { return [{ component: 'technical_model', status: 'failed', detail: error instanceof Error ? error.message : 'DATASET_ERROR' }]; }
  const { rows, featureNames } = dataset;
  const minimum = Math.max(100, Number.parseInt(process.env.MODEL_MIN_TRAINING_SAMPLES ?? '1000', 10) || 1000);
  if (rows.length < minimum) {
    results.push({ component: 'technical_model', status: 'skipped', detail: 'INSUFFICIENT_TECHNICAL_SAMPLES', samples: rows.length });
    return results;
  }
  try {
    const runId = `technical-direction-${new Date().toISOString().replace(/[-:.TZ]/g, '')}`;
    const response = await fetch(`${modelTrainingBase()}/train`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        run_id: runId,
        model_type: 'technical_direction_model',
        algorithm: process.env.MODEL_TRAINING_ALGORITHM ?? 'ensemble',
        features: rows.map((row) => row.features),
        labels: rows.map((row) => row.labelDirection),
        timestamps: rows.map((row) => row.timestamp),
        symbols: rows.map((row) => row.symbol),
        returns: rows.map((row) => row.return1h),
        transaction_costs: rows.map((row) => row.transactionCost),
        feature_names: featureNames,
        purge_bars: 4,
        purge_gap_samples: 16,
        transaction_cost_bps: 0
      }),
      signal: AbortSignal.timeout(300_000)
    });
    const training = await response.json().catch(() => null) as ModelTrainingResponse | null;
    if (!response.ok) throw new Error(`MODEL_TRAINING_HTTP_${response.status}`);
    if (!training || training.status !== 'trained' || !training.model_version) {
      results.push({ component: 'technical_model', status: 'skipped', detail: `MODEL_${training?.status?.toUpperCase() ?? 'INVALID_RESPONSE'}`, samples: rows.length, metrics: training?.metrics });
    } else {
      results.push({ component: 'technical_model', status: 'trained', detail: 'PURGED_TEMPORAL_TRAINING_COMPLETED', samples: rows.length, version: training.model_version, metrics: training.metrics });
    }
  } catch (error) {
    results.push({ component: 'technical_model', status: 'failed', detail: error instanceof Error ? error.message : 'MODEL_TRAINING_ERROR', samples: rows.length });
  }
  if (!truthy('RL_TRAIN_WITH_STANDARD', false)) return results;
  if (!truthy('RL_ENABLED', true) || !truthy('RL_TRAINING_ENABLED', true)) {
    results.push({ component: 'rl_policy', status: 'skipped', detail: 'RL_TRAINING_DISABLED' });
    return results;
  }
  const rlSymbol = (process.env.RL_TRAINING_SYMBOL ?? 'EURUSD').toUpperCase();
  const rlRows = rows.filter((row) => row.symbol === rlSymbol).slice(-(Math.max(500, Math.min(20_000, Number.parseInt(process.env.RL_TRAINING_DATASET_LIMIT ?? '5000', 10) || 5000))));
  if (rlRows.length < 500) {
    results.push({ component: 'rl_policy', status: 'skipped', detail: 'INSUFFICIENT_RL_SAMPLES', samples: rlRows.length });
    return results;
  }
  try {
    const runId = `rl-${rlSymbol}-${new Date().toISOString().replace(/[-:.TZ]/g, '')}`;
    const response = await fetch(`${rlBase()}/train`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        run_id: runId,
        symbol: rlSymbol,
        timeframe: 'M15',
        features: rlRows.map((row) => row.features),
        prices: rlRows.map((row) => row.price),
        transaction_costs: rlRows.map((row) => row.transactionCost),
        timestamps: rlRows.map((row) => row.timestamp),
        algorithm: process.env.RL_TRAINING_ALGORITHM ?? 'ppo',
        train_steps: Math.max(1000, Math.min(100_000, Number.parseInt(process.env.RL_TRAINING_STEPS ?? '10000', 10) || 10000))
      }),
      signal: AbortSignal.timeout(600_000)
    });
    const training = await response.json().catch(() => null) as RlTrainingResponse | null;
    if (!response.ok) throw new Error(`RL_TRAINING_HTTP_${response.status}`);
    if (!training || training.status !== 'evaluated' || !training.policy_version) {
      results.push({ component: 'rl_policy', status: 'skipped', detail: `RL_${training?.status?.toUpperCase() ?? 'INVALID_RESPONSE'}`, samples: rlRows.length, metrics: training?.metrics });
    } else {
      results.push({ component: 'rl_policy', status: 'evaluated', detail: 'RL_RESEARCH_EVALUATION_COMPLETED', samples: rlRows.length, version: training.policy_version, metrics: training.metrics });
    }
  } catch (error) {
    results.push({ component: 'rl_policy', status: 'failed', detail: error instanceof Error ? error.message : 'RL_TRAINING_ERROR', samples: rlRows.length });
  }
  return results;
}

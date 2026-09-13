import { loadProjectEnvironment } from '@forex-ai/utils';

loadProjectEnvironment();

type Row = {
  timestamp: string;
  symbol: string;
  features: number[];
  labelDirection: -1 | 0 | 1;
  return1h: number;
  estimatedTotalCostReturn?: number;
};
type Dataset = { featureNames: string[]; rows: Row[] };
type TrainingResult = {
  model_version?: string;
  status?: 'trained' | 'rejected';
  algorithm?: string;
  metrics?: Record<string, number>;
  metadata?: { quality_gate?: { reasons?: string[] } };
};

const api = (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const training = (process.env.MODEL_TRAINING_URL ?? 'http://localhost:5006').replace(/\/$/, '');
const secret = process.env.API_INTERNAL_SECRET ?? '';
const algorithms = (process.env.MODEL_SWEEP_ALGORITHMS ?? 'logistic_regression,random_forest,lightgbm,xgboost')
  .split(',')
  .map((value) => value.trim())
  .filter(Boolean);

async function loadDataset(): Promise<Dataset> {
  const response = await fetch(`${api}/v1/research/datasets/technical-direction?limit=30000`, {
    headers: { 'x-internal-secret': secret },
    signal: AbortSignal.timeout(120_000)
  });
  const payload = await response.json() as { success?: boolean; data?: Dataset; error?: string };
  if (!response.ok || !payload.success || !payload.data) throw new Error(payload.error ?? `DATASET_HTTP_${response.status}`);
  return payload.data;
}

async function trainAlgorithm(dataset: Dataset, algorithm: string): Promise<TrainingResult> {
  const rows = dataset.rows.filter((row) =>
    row.timestamp
    && row.symbol
    && Array.isArray(row.features)
    && row.features.every(Number.isFinite)
    && [-1, 0, 1].includes(row.labelDirection)
    && Number.isFinite(row.return1h)
  );
  const response = await fetch(`${training}/train`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      run_id: `sweep-${algorithm}-${new Date().toISOString().replace(/[-:.TZ]/g, '')}`,
      model_type: 'technical_direction_model',
      algorithm,
      features: rows.map((row) => row.features),
      labels: rows.map((row) => row.labelDirection),
      timestamps: rows.map((row) => row.timestamp),
      symbols: rows.map((row) => row.symbol),
      returns: rows.map((row) => row.return1h),
      transaction_costs: rows.map((row) => Number(row.estimatedTotalCostReturn ?? 0)),
      feature_names: dataset.featureNames,
      purge_bars: 4,
      transaction_cost_bps: 0
    }),
    signal: AbortSignal.timeout(600_000)
  });
  const payload = await response.json().catch(() => null) as TrainingResult | null;
  if (!response.ok || !payload) throw new Error(`TRAIN_${algorithm}_HTTP_${response.status}`);
  return payload;
}

async function main(): Promise<void> {
  const dataset = await loadDataset();
  console.info(JSON.stringify({ event: 'model_sweep_started', samples: dataset.rows.length, algorithms }));
  for (const algorithm of algorithms) {
    const result = await trainAlgorithm(dataset, algorithm);
    console.info(JSON.stringify({
      event: 'model_sweep_result',
      algorithm,
      status: result.status,
      modelVersion: result.model_version,
      decisionThreshold: result.metrics?.decision_threshold,
      validationNetReturn: result.metrics?.validation_net_return_proxy,
      testNetReturn: result.metrics?.test_net_return_proxy,
      testSharpe: result.metrics?.test_sharpe_proxy,
      testDrawdown: result.metrics?.test_max_drawdown_proxy,
      balancedAccuracy: result.metrics?.test_balanced_accuracy,
      activeTrades: result.metrics?.test_active_trade_count,
      rejectionReasons: result.metadata?.quality_gate?.reasons ?? []
    }));
  }
  console.info(JSON.stringify({ event: 'model_sweep_completed' }));
}

void main().catch((error: unknown) => {
  console.error(JSON.stringify({ event: 'model_sweep_failed', error: error instanceof Error ? error.message : 'UNKNOWN_ERROR' }));
  process.exit(1);
});

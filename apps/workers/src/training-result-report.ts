export type TrainingHeadResultInput = {
  horizonMinutes: number;
  status: string;
  samples?: unknown;
  version?: string;
  metrics?: Record<string, number>;
  detail?: string;
  qualityGateReasons?: string[];
  classDistribution?: {
    sell?: unknown;
    flat?: unknown;
    buy?: unknown;
  };
};

export type TrainingBudgetInput = {
  algorithm?: unknown;
  epochs?: unknown;
  datasetLimit?: unknown;
  walkForwardFolds?: unknown;
  walkForwardSeeds?: unknown;
  sequenceLength?: unknown;
};

export type TrainingHeadResultReport = {
  horizonMinutes: number;
  status: string;
  samples: number | null;
  version?: string;
  detail?: string;
  qualityGateReasons?: string[];
  classDistribution: {
    sell: number | null;
    flat: number | null;
    buy: number | null;
    directionalRate: number | null;
  };
  validation: {
    netReturn: number | null;
    sharpe: number | null;
    hitRate: number | null;
    activeTrades: number | null;
    balancedAccuracy: number | null;
  };
  holdout: {
    netReturn: number | null;
    sharpe: number | null;
    hitRate: number | null;
    activeTrades: number | null;
    maxDrawdown: number | null;
    balancedAccuracy: number | null;
  };
  stress: {
    netReturn: number | null;
    sharpe: number | null;
    hitRate: number | null;
    activeTrades: number | null;
    maxDrawdown: number | null;
    costMultiplier: number | null;
  };
  evaluation: {
    folds: number | null;
    seeds: number | null;
    evaluations: number | null;
    trainSamples: number | null;
    validationSamples: number | null;
    holdoutSamples: number | null;
  };
  error?: string;
};

type TrainingNotificationReportOptions = {
  resultStatus: string;
  bundleId?: string;
  detail: string;
  horizons: TrainingHeadResultInput[];
  durationSeconds?: unknown;
  trainingBudget?: TrainingBudgetInput;
  context?: Record<string, unknown>;
};

const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

const finiteMetric = (
  metrics: Record<string, number> | undefined,
  ...names: string[]
): number | null => {
  for (const name of names) {
    const value = finite(metrics?.[name]);
    if (value !== null) return value;
  }
  return null;
};

const boundedText = (value: unknown, maximum = 500): string | undefined => {
  if (typeof value !== 'string') return undefined;
  const normalized = value.trim();
  return normalized ? normalized.slice(0, maximum) : undefined;
};

const normalizeReasons = (value: unknown): string[] => {
  if (!Array.isArray(value)) return [];
  return [...new Set(
    value
      .flatMap((reason) => {
        const normalized = boundedText(reason, 200);
        return normalized ? [normalized] : [];
      })
      .slice(0, 20)
  )];
};

/**
 * Extract only the bounded, human-readable quality-gate reasons returned by
 * the Python trainer. The rest of metadata can contain large split/fold
 * diagnostics and must not be copied into an operational notification.
 */
export function qualityGateReasonsFromMetadata(metadata: unknown): string[] {
  if (!metadata || typeof metadata !== 'object' || Array.isArray(metadata)) {
    return [];
  }
  const qualityGate = (metadata as Record<string, unknown>).quality_gate;
  if (!qualityGate || typeof qualityGate !== 'object' || Array.isArray(qualityGate)) {
    return [];
  }
  return normalizeReasons((qualityGate as Record<string, unknown>).reasons);
}

export function aggregateTrainingHeadStatus(
  heads: Array<{ status: string }>,
  expectedHeads: number
): 'trained' | 'rejected' | 'skipped' | 'failed' {
  if (heads.some((head) => head.status === 'failed')) return 'failed';
  if (
    heads.length !== expectedHeads
    || heads.some((head) =>
      head.status !== 'trained'
      && head.status !== 'rejected'
      && head.status !== 'skipped')
  ) {
    return 'failed';
  }
  if (heads.every((head) => head.status === 'trained')) return 'trained';
  if (heads.every((head) => head.status === 'skipped')) return 'skipped';
  // A rejected head or a mixture of trained/skipped heads is an evaluated but
  // incomplete bundle. It must not be mislabeled as an execution failure.
  return 'rejected';
}

export function trainingHeadResultReport(
  head: TrainingHeadResultInput
): TrainingHeadResultReport {
  const metrics = head.metrics;
  const reasons = normalizeReasons(head.qualityGateReasons);
  const detail = boundedText(head.detail);
  const sell = finite(head.classDistribution?.sell);
  const flat = finite(head.classDistribution?.flat);
  const buy = finite(head.classDistribution?.buy);
  const distributionTotal = (sell ?? 0) + (flat ?? 0) + (buy ?? 0);
  const result: TrainingHeadResultReport = {
    horizonMinutes: head.horizonMinutes,
    status: head.status,
    samples: finite(head.samples) ?? finiteMetric(metrics, 'samples'),
    ...(boundedText(head.version, 200) ? { version: boundedText(head.version, 200) } : {}),
    ...(detail ? { detail } : {}),
    ...(reasons.length > 0 ? { qualityGateReasons: reasons } : {}),
    classDistribution: {
      sell,
      flat,
      buy,
      directionalRate: distributionTotal > 0
        ? ((sell ?? 0) + (buy ?? 0)) / distributionTotal
        : null
    },
    validation: {
      netReturn: finiteMetric(
        metrics,
        'validation_oos_net_return_proxy',
        'validation_net_return_proxy'
      ),
      sharpe: finiteMetric(
        metrics,
        'validation_oos_sharpe_proxy',
        'validation_sharpe_proxy'
      ),
      hitRate: finiteMetric(
        metrics,
        'validation_oos_directional_hit_rate',
        'validation_directional_hit_rate'
      ),
      activeTrades: finiteMetric(
        metrics,
        'validation_oos_active_trade_count',
        'validation_active_trade_count'
      ),
      balancedAccuracy: finiteMetric(
        metrics,
        'validation_oos_balanced_accuracy',
        'validation_balanced_accuracy'
      )
    },
    holdout: {
      netReturn: finiteMetric(metrics, 'test_net_return_proxy'),
      sharpe: finiteMetric(metrics, 'test_sharpe_proxy'),
      hitRate: finiteMetric(metrics, 'test_directional_hit_rate'),
      activeTrades: finiteMetric(metrics, 'test_active_trade_count'),
      maxDrawdown: finiteMetric(metrics, 'test_max_drawdown_proxy'),
      balancedAccuracy: finiteMetric(metrics, 'test_balanced_accuracy')
    },
    stress: {
      netReturn: finiteMetric(metrics, 'stress_test_net_return_proxy'),
      sharpe: finiteMetric(metrics, 'stress_test_sharpe_proxy'),
      hitRate: finiteMetric(metrics, 'stress_test_directional_hit_rate'),
      activeTrades: finiteMetric(metrics, 'stress_test_active_trade_count'),
      maxDrawdown: finiteMetric(metrics, 'stress_test_max_drawdown_proxy'),
      costMultiplier: finiteMetric(metrics, 'stress_test_cost_multiplier')
    },
    evaluation: {
      folds: finiteMetric(metrics, 'walk_forward_fold_count'),
      seeds: finiteMetric(metrics, 'walk_forward_seed_count'),
      evaluations: finiteMetric(metrics, 'walk_forward_evaluation_count'),
      trainSamples: finiteMetric(metrics, 'train_samples'),
      validationSamples: finiteMetric(metrics, 'validation_samples'),
      holdoutSamples: finiteMetric(metrics, 'test_samples')
    },
    ...(head.status === 'failed' && detail ? { error: detail } : {})
  };
  return result;
}

const sumAvailable = (
  reports: TrainingHeadResultReport[],
  select: (report: TrainingHeadResultReport) => number | null
): number | null => {
  const values = reports
    .map(select)
    .filter((value): value is number => value !== null);
  return values.length > 0
    ? values.reduce((total, value) => total + value, 0)
    : null;
};

const maximumAvailable = (
  reports: TrainingHeadResultReport[],
  select: (report: TrainingHeadResultReport) => number | null
): number | null => {
  const values = reports
    .map(select)
    .filter((value): value is number => value !== null);
  return values.length > 0 ? Math.max(...values) : null;
};

const normalizeBudget = (
  budget: TrainingBudgetInput | undefined
): Record<string, string | number | null> | null => {
  if (!budget) return null;
  const algorithm = boundedText(budget.algorithm, 100) ?? null;
  return {
    algorithm,
    epochs: finite(budget.epochs),
    datasetLimit: finite(budget.datasetLimit),
    walkForwardFolds: finite(budget.walkForwardFolds),
    walkForwardSeeds: finite(budget.walkForwardSeeds),
    sequenceLength: finite(budget.sequenceLength)
  };
};

/**
 * Build one bounded notification payload for every unified training lane.
 * It deliberately reports validation OOS, the untouched locked holdout and
 * cost-stress results separately so a short "training completed" event cannot
 * be mistaken for evidence that the model passed its market test.
 */
export function buildTrainingResultNotificationPayload(
  options: TrainingNotificationReportOptions
): Record<string, unknown> {
  const headResults = options.horizons.map(trainingHeadResultReport);
  const trained = headResults.filter((head) => head.status === 'trained').length;
  const rejected = headResults.filter((head) => head.status === 'rejected').length;
  const failed = headResults.filter((head) => head.status === 'failed').length;
  const skipped = headResults.filter((head) => head.status === 'skipped').length;
  return {
    ...(options.context ?? {}),
    resultStatus: options.resultStatus,
    bundleId: options.bundleId ?? null,
    heads: headResults.length,
    trained,
    rejected,
    failed,
    skipped,
    detail: boundedText(options.detail) ?? 'UNKNOWN',
    headResults,
    evaluationSummary: {
      heads: headResults.length,
      trained,
      rejected,
      failed,
      skipped,
      folds: maximumAvailable(headResults, (head) => head.evaluation.folds),
      seeds: maximumAvailable(headResults, (head) => head.evaluation.seeds),
      evaluations: sumAvailable(headResults, (head) => head.evaluation.evaluations),
      trainSamples: sumAvailable(headResults, (head) => head.evaluation.trainSamples),
      validationSamples: sumAvailable(
        headResults,
        (head) => head.evaluation.validationSamples
      ),
      holdoutSamples: sumAvailable(
        headResults,
        (head) => head.evaluation.holdoutSamples
      )
    },
    durationSeconds: finite(options.durationSeconds),
    trainingBudget: normalizeBudget(options.trainingBudget),
    executionAllowed: false
  };
}

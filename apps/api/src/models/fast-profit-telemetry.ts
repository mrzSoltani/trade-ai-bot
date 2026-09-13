type RecordDocument = Record<string, any>;

export type FastProfitTelemetry = {
  schemaVersion: 'fast-profit-neural-telemetry-v1';
  generatedAt: string;
  source: {
    modelVersion: string | null;
    bundleId: string | null;
    modelType: string | null;
    labelContractVersion: string | null;
    samples: number;
    activePredictionSamples: number;
    scoreSource: 'fast_profit_event_probability' | 'directional_probability_fallback' | 'unavailable';
    firstObservedAt: string | null;
    lastObservedAt: string | null;
    cohortSelection: string;
  };
  availability: Record<string, { available: boolean; reason: string | null; samples: number }>;
  fastProfitCdf: Array<{
    bar: number;
    cumulativeTargets: number;
    cumulativeRate: number;
    predictedCumulativeRate: number | null;
    predictedSamples: number;
  }>;
  cumulativeIncidence: Array<{
    bar: number;
    targetCount: number;
    stopCount: number;
    targetRate: number;
    stopRate: number;
  }>;
  predictedVsRealizedTime: Array<{
    timestamp: string;
    symbol: string;
    predictedBars: number;
    realizedBars: number;
  }>;
  thresholdCurve: Array<{
    threshold: number;
    selected: number;
    coverage: number;
    precision: number;
    lift: number | null;
  }>;
  calibration: Array<{
    binStart: number;
    binEnd: number;
    samples: number;
    meanPredicted: number;
    observedTargetRate: number;
  }>;
  sessionMonthHeatmap: Array<{
    month: string;
    session: string;
    samples: number;
    targets: number;
    targetRate: number;
  }>;
  excursionVelocity: Array<{
    timestamp: string;
    symbol: string;
    maxFavorableR: number;
    maxAdverseR: number;
    barsTo1R: number | null;
    profitVelocityRPerBar: number;
    predictedMfeR: number | null;
    predictedMaeR: number | null;
  }>;
  stability: Array<{
    runId: string;
    modelType: string;
    family: string;
    finishedAt: string | null;
    axis: 'seed' | 'fold';
    member: string;
    netReturn: number | null;
    sharpe: number | null;
    balancedAccuracy: number | null;
    activeTrades: number | null;
  }>;
};

const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

const record = (value: unknown): RecordDocument =>
  value && typeof value === 'object' && !Array.isArray(value)
    ? value as RecordDocument
    : {};

const iso = (value: unknown): string | null => {
  const date = value instanceof Date ? value : new Date(String(value ?? ''));
  return Number.isFinite(date.getTime()) ? date.toISOString() : null;
};

const boundedProbability = (value: unknown): number | null => {
  const parsed = finite(value);
  return parsed === null ? null : Math.max(0, Math.min(1, parsed));
};

const targetOutcomes = new Set(['long_target', 'short_target']);
const stopOutcomes = new Set(['long_stop', 'short_stop']);

type EvidenceRow = {
  source: RecordDocument;
  modelVersion: string;
  bundleId: string | null;
  modelType: string;
  labelContractVersion: string | null;
  symbol: string;
  timestamp: string;
  timestampMs: number;
  prediction: -1 | 0 | 1;
  directionalProbability: number | null;
  fastProbability: number | null;
  score: number | null;
  scoreKind: 'fast_profit_event_probability' | 'directional_probability_fallback' | null;
  actualDirection: -1 | 0 | 1;
  outcome: string;
  eventBar: number | null;
  predictedBars: number | null;
  fastLabel: 0 | 1 | null;
  fastDirection: -1 | 0 | 1;
  barsTo1R: number | null;
  maxFavorableR: number | null;
  maxAdverseR: number | null;
  predictedCdf1R: Array<number | null>;
  predictedMfeR: number | null;
  predictedMaeR: number | null;
};

const integerBar = (value: unknown): number | null => {
  const parsed = finite(value);
  return parsed !== null && Number.isInteger(parsed) && parsed >= 0 && parsed < 5
    ? parsed + 1
    : null;
};

const predictedBars = (source: RecordDocument): number | null => {
  const metadata = record(source.metadata);
  const canonical = record(metadata.fastProfitPrediction);
  const candidate = finite(canonical.predictedBarsTo1R)
    ?? finite(canonical.expectedBarsTo1R)
    ?? finite(source.predictedBarsToTarget)
    ?? finite(metadata.predictedBarsToTarget)
    ?? finite(metadata.predictedBarsTo1R)
    ?? finite(metadata.fastProfitPredictedBars);
  return candidate !== null && Number.isInteger(candidate) && candidate >= 1 && candidate <= 5
    ? candidate
    : null;
};

function evidenceRow(source: RecordDocument): EvidenceRow | null {
  const outcome = record(source.realizedOutcome);
  if (outcome.status !== 'labeled') return null;
  const timestamp = iso(source.timestamp);
  const modelVersion = typeof source.modelVersion === 'string' ? source.modelVersion.trim() : '';
  const symbol = typeof source.symbol === 'string' ? source.symbol.trim().toUpperCase() : '';
  if (!timestamp || !modelVersion || !symbol) return null;
  const rawPrediction = finite(source.prediction);
  const prediction: -1 | 0 | 1 = rawPrediction === 1 ? 1 : rawPrediction === -1 ? -1 : 0;
  const rawActual = finite(outcome.actualDirection);
  const actualDirection: -1 | 0 | 1 = rawActual === 1 ? 1 : rawActual === -1 ? -1 : 0;
  const probability = prediction === 1
    ? boundedProbability(source.probabilityUp ?? record(source.probabilities)['1'])
    : prediction === -1
      ? boundedProbability(source.probabilityDown ?? record(source.probabilities)['-1'])
      : null;
  const metadata = record(source.metadata);
  const fastPrediction = record(metadata.fastProfitPrediction);
  const eventProbabilities = record(fastPrediction.eventProbabilities);
  const fastProbability = boundedProbability(eventProbabilities.targetBeforeStop);
  const score = fastProbability ?? probability;
  const rawPredictedCdf = Array.isArray(fastPrediction.targetCdf1R)
    ? fastPrediction.targetCdf1R
    : [];
  const predictedCdf1R = Array.from({ length: 5 }, (_, index) =>
    boundedProbability(rawPredictedCdf[index]));
  const fastProfit = record(outcome.fastProfit);
  const rawFastLabel = finite(fastProfit.label);
  const rawFastDirection = finite(fastProfit.direction);
  const barsTo1R = finite(fastProfit.barsTo1R);
  return {
    source,
    modelVersion,
    bundleId: typeof metadata.bundleId === 'string' && metadata.bundleId.trim()
      ? metadata.bundleId.trim()
      : null,
    modelType: typeof source.modelType === 'string' ? source.modelType : 'unified_market_5m',
    labelContractVersion: typeof outcome.labelContractVersion === 'string' && outcome.labelContractVersion
      ? outcome.labelContractVersion
      : typeof metadata.labelContractVersion === 'string' && metadata.labelContractVersion
        ? metadata.labelContractVersion
        : null,
    symbol,
    timestamp,
    timestampMs: new Date(timestamp).getTime(),
    prediction,
    directionalProbability: probability,
    fastProbability,
    score,
    scoreKind: fastProbability !== null
      ? 'fast_profit_event_probability'
      : probability !== null
        ? 'directional_probability_fallback'
        : null,
    actualDirection,
    outcome: typeof outcome.barrierOutcome === 'string' ? outcome.barrierOutcome : 'unknown',
    eventBar: integerBar(outcome.labelEndIndex),
    predictedBars: predictedBars(source),
    fastLabel: rawFastLabel === 1 ? 1 : rawFastLabel === 0 ? 0 : null,
    fastDirection: rawFastDirection === 1 ? 1 : rawFastDirection === -1 ? -1 : 0,
    barsTo1R: barsTo1R !== null && Number.isInteger(barsTo1R) && barsTo1R >= 1 && barsTo1R <= 5
      ? barsTo1R
      : null,
    maxFavorableR: finite(fastProfit.maxFavorableMoveR),
    maxAdverseR: finite(fastProfit.maxAdverseMoveR),
    predictedCdf1R,
    predictedMfeR: finite(fastPrediction.mfeR),
    predictedMaeR: finite(fastPrediction.maeR)
  };
}

/**
 * Use one model version only. Mixing versions would count the same market
 * window several times and would make a historical opportunity look more
 * frequent merely because more experiments were run.
 */
function selectCohort(predictions: readonly RecordDocument[]): EvidenceRow[] {
  const grouped = new Map<string, EvidenceRow[]>();
  for (const source of predictions) {
    const row = evidenceRow(source);
    if (!row) continue;
    const key = row.modelVersion;
    const rows = grouped.get(key) ?? [];
    rows.push(row);
    grouped.set(key, rows);
  }
  const groups = [...grouped.values()].map((rows) => rows
    .sort((left, right) => left.timestampMs - right.timestampMs)
    .filter((row, index, sorted) => index === 0
      || row.timestamp !== sorted[index - 1]?.timestamp
      || row.symbol !== sorted[index - 1]?.symbol));
  groups.sort((left, right) => (right.at(-1)?.timestampMs ?? 0) - (left.at(-1)?.timestampMs ?? 0));
  return groups.find((rows) => rows.length >= 20)
    ?? groups.sort((left, right) => right.length - left.length || (right.at(-1)?.timestampMs ?? 0) - (left.at(-1)?.timestampMs ?? 0))[0]
    ?? [];
}

/** Canonical UTC session contract shared with the PIT historical census. */
export const fastProfitSessionAt = (timestamp: string): string => {
  const date = new Date(timestamp);
  const hour = date.getUTCHours() + date.getUTCMinutes() / 60;
  if (hour >= 12 && hour < 16) return 'london_new_york_overlap';
  if (hour >= 7 && hour < 12) return 'london';
  if (hour >= 16 && hour < 21) return 'new_york';
  if (hour < 7) return 'asia';
  return 'off_hours';
};

const metric = (source: RecordDocument, names: readonly string[]): number | null => {
  for (const name of names) {
    const value = finite(source[name]);
    if (value !== null) return value;
  }
  return null;
};

const family = (run: RecordDocument): string => {
  const identity = `${String(run.algorithm ?? '')} ${String(run.architecture ?? '')} ${String(run.modelType ?? '')}`.toLowerCase();
  if (identity.includes('patchtst')) return 'patchtst';
  if (identity.includes('tabm')) return 'tabm';
  if (identity.includes('temporal_cnn') || identity.includes('causal_tcn')) return 'tcn';
  if (identity.includes('lightgbm')) return 'lightgbm';
  return String(run.algorithm ?? run.modelType ?? 'unknown').slice(0, 48);
};

function stabilityRows(runs: readonly RecordDocument[]): FastProfitTelemetry['stability'] {
  const output: FastProfitTelemetry['stability'] = [];
  for (const run of runs.slice(0, 12)) {
    const evaluation = record(run.evaluation);
    const seedRows = Array.isArray(evaluation.stitched_oos_seed_results)
      ? evaluation.stitched_oos_seed_results
      : Array.isArray(evaluation.seed_results)
        ? evaluation.seed_results
        : [];
    const foldRows = Array.isArray(evaluation.fold_results) ? evaluation.fold_results : [];
    const common = {
      runId: String(run.runId ?? 'unknown-run').slice(0, 160),
      modelType: String(run.modelType ?? 'unknown').slice(0, 80),
      family: family(run),
      finishedAt: iso(run.finishedAt ?? run.createdAt)
    };
    for (const [axis, rows] of [['seed', seedRows], ['fold', foldRows]] as const) {
      for (const [index, raw] of rows.slice(0, 12).entries()) {
        const item = record(raw);
        const metrics = record(item.metrics);
        output.push({
          ...common,
          axis,
          member: String(axis === 'seed' ? item.seed ?? index : item.fold ?? index),
          netReturn: metric(metrics, [
            'validation_oos_net_return_proxy',
            'validation_net_return_proxy',
            'test_net_return_proxy'
          ]),
          sharpe: metric(metrics, [
            'validation_oos_sharpe_proxy',
            'validation_sharpe_proxy',
            'test_sharpe_proxy'
          ]),
          balancedAccuracy: metric(metrics, [
            'validation_oos_balanced_accuracy',
            'validation_balanced_accuracy',
            'test_balanced_accuracy'
          ]),
          activeTrades: metric(metrics, [
            'validation_oos_active_trade_count',
            'validation_active_trade_count',
            'test_active_trade_count'
          ])
        });
      }
    }
  }
  return output.filter((item) => item.netReturn !== null
    || item.sharpe !== null
    || item.balancedAccuracy !== null
    || item.activeTrades !== null).slice(0, 120);
}

export function buildFastProfitTelemetry(
  predictions: readonly RecordDocument[],
  trainingRuns: readonly RecordDocument[],
  generatedAt = new Date()
): FastProfitTelemetry {
  const rows = selectCohort(predictions);
  const fastRows = rows.filter((row) => row.fastLabel !== null);
  const canonicalScored = fastRows.filter((row) => row.fastProbability !== null);
  const active = canonicalScored.length
    ? canonicalScored
    : fastRows.filter((row) => row.prediction !== 0 && row.directionalProbability !== null);
  const successful = (row: EvidenceRow): boolean =>
    row.scoreKind === 'fast_profit_event_probability'
      ? row.fastLabel === 1
      : row.fastLabel === 1 && row.fastDirection === row.prediction;
  const basePrecision = active.length
    ? active.filter(successful).length / active.length
    : null;
  const fastProfitCdf = [1, 2, 3, 4, 5].map((bar) => {
    const cumulativeTargets = fastRows.filter((row) =>
      row.fastLabel === 1 && row.barsTo1R !== null && row.barsTo1R <= bar).length;
    const predicted = fastRows.flatMap((row) => {
      const value = row.predictedCdf1R[bar - 1];
      return value === null || value === undefined ? [] : [value];
    });
    return {
      bar,
      cumulativeTargets,
      cumulativeRate: fastRows.length ? cumulativeTargets / fastRows.length : 0,
      predictedCumulativeRate: predicted.length
        ? predicted.reduce((sum, value) => sum + value, 0) / predicted.length
        : null,
      predictedSamples: predicted.length
    };
  });
  const cumulativeIncidence = [1, 2, 3, 4, 5].map((bar) => {
    const targetCount = rows.filter((row) =>
      targetOutcomes.has(row.outcome) && row.eventBar !== null && row.eventBar <= bar).length;
    const stopCount = rows.filter((row) =>
      stopOutcomes.has(row.outcome) && row.eventBar !== null && row.eventBar <= bar).length;
    return {
      bar,
      targetCount,
      stopCount,
      targetRate: rows.length ? targetCount / rows.length : 0,
      stopRate: rows.length ? stopCount / rows.length : 0
    };
  });
  const predictedVsRealizedTime = fastRows.flatMap((row) =>
    row.predictedBars !== null && row.fastLabel === 1 && row.barsTo1R !== null
      ? [{ timestamp: row.timestamp, symbol: row.symbol, predictedBars: row.predictedBars, realizedBars: row.barsTo1R }]
      : []);
  const thresholds = [.35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9];
  const thresholdCurve = thresholds.flatMap((threshold) => {
    const selected = active.filter((row) => row.score! >= threshold);
    if (!selected.length) return [];
    const precision = selected.filter(successful).length / selected.length;
    return [{
      threshold,
      selected: selected.length,
      coverage: active.length ? selected.length / active.length : 0,
      precision,
      lift: basePrecision !== null && basePrecision > 0 ? precision / basePrecision : null
    }];
  });
  const calibration = Array.from({ length: 10 }, (_, index) => {
    const binStart = index / 10;
    const binEnd = (index + 1) / 10;
    const samples = active.filter((row) => row.score! >= binStart
      && (index === 9 ? row.score! <= binEnd : row.score! < binEnd));
    if (!samples.length) return null;
    return {
      binStart,
      binEnd,
      samples: samples.length,
      meanPredicted: samples.reduce((sum, row) => sum + row.score!, 0) / samples.length,
      observedTargetRate: samples.filter(successful).length / samples.length
    };
  }).filter((item): item is NonNullable<typeof item> => item !== null);
  const heatmap = new Map<string, { month: string; session: string; samples: number; targets: number }>();
  for (const row of fastRows) {
    const month = row.timestamp.slice(0, 7);
    const session = fastProfitSessionAt(row.timestamp);
    const key = `${month}:${session}`;
    const cell = heatmap.get(key) ?? { month, session, samples: 0, targets: 0 };
    cell.samples += 1;
    if (row.fastLabel === 1) cell.targets += 1;
    heatmap.set(key, cell);
  }
  const sessionMonthHeatmap = [...heatmap.values()]
    .sort((left, right) => left.month.localeCompare(right.month) || left.session.localeCompare(right.session))
    .map((cell) => ({ ...cell, targetRate: cell.targets / cell.samples }));
  const excursionVelocity = fastRows.flatMap((row) => {
    if (row.maxFavorableR === null || row.maxAdverseR === null) return [];
    const profitVelocityRPerBar = row.barsTo1R !== null
      ? 1 / row.barsTo1R
      : Math.max(0, row.maxFavorableR) / 5;
    return [{
      timestamp: row.timestamp,
      symbol: row.symbol,
      maxFavorableR: Math.max(0, row.maxFavorableR),
      maxAdverseR: Math.max(0, row.maxAdverseR),
      barsTo1R: row.barsTo1R,
      profitVelocityRPerBar,
      predictedMfeR: row.predictedMfeR,
      predictedMaeR: row.predictedMaeR
    }];
  });
  const stability = stabilityRows(trainingRuns);
  const source = rows[0];
  const availability = (
    available: boolean,
    reason: string | null,
    samples: number
  ): { available: boolean; reason: string | null; samples: number } => ({ available, reason, samples });
  return {
    schemaVersion: 'fast-profit-neural-telemetry-v1',
    generatedAt: generatedAt.toISOString(),
    source: {
      modelVersion: source?.modelVersion ?? null,
      bundleId: source?.bundleId ?? null,
      modelType: source?.modelType ?? null,
      labelContractVersion: source?.labelContractVersion ?? null,
      samples: fastRows.length,
      activePredictionSamples: active.length,
      scoreSource: canonicalScored.length
        ? 'fast_profit_event_probability'
        : active.length
          ? 'directional_probability_fallback'
          : 'unavailable',
      firstObservedAt: fastRows[0]?.timestamp ?? null,
      lastObservedAt: fastRows.at(-1)?.timestamp ?? null,
      cohortSelection: 'latest_model_version_with_at_least_20_matured_samples_else_largest_available_single_version'
    },
    availability: {
      fastProfitCdf: availability(fastRows.length > 0, fastRows.length ? null : 'FAST_PROFIT_FEEDBACK_NOT_RECORDED', fastRows.length),
      cumulativeIncidence: availability(rows.length > 0, rows.length ? null : 'NO_MATURED_5M_FIRST_PASSAGE_FEEDBACK', rows.length),
      predictedVsRealizedTime: availability(
        predictedVsRealizedTime.length > 0,
        predictedVsRealizedTime.length ? null : 'PREDICTED_TIME_TO_PROFIT_NOT_RECORDED',
        predictedVsRealizedTime.length
      ),
      thresholdCurve: availability(active.length > 0, active.length ? null : 'NO_ACTIVE_PREDICTIONS_WITH_DIRECTIONAL_PROBABILITY', active.length),
      calibration: availability(active.length > 0, active.length ? null : 'NO_ACTIVE_PREDICTIONS_WITH_DIRECTIONAL_PROBABILITY', active.length),
      sessionMonthHeatmap: availability(fastRows.length > 0, fastRows.length ? null : 'FAST_PROFIT_FEEDBACK_NOT_RECORDED', fastRows.length),
      excursionVelocity: availability(
        excursionVelocity.length > 0,
        excursionVelocity.length ? null : 'FAST_PROFIT_EXCURSION_NOT_RECORDED',
        excursionVelocity.length
      ),
      stability: availability(stability.length > 0, stability.length ? null : 'NO_FOLD_OR_SEED_AGGREGATES_RECORDED', stability.length)
    },
    fastProfitCdf,
    cumulativeIncidence,
    predictedVsRealizedTime,
    thresholdCurve,
    calibration,
    sessionMonthHeatmap,
    excursionVelocity,
    stability
  };
}

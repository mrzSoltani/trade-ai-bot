import { randomUUID } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import {
  assertUnifiedSymbolAwareDataset,
  fetchUnifiedMarketDataset,
  IMPULSE_LABEL_CONTRACT_VERSION,
  UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
  UNIFIED_STATE_VERSION,
  unifiedAverageUniquenessWeights,
  unifiedBoundedRecencyMultipliers,
  unifiedTrainingSymbols,
  type UnifiedTrainingRow
} from './unified-market-training';
import { qualityGateReasonsFromMetadata } from './training-result-report';
import {
  isTrainingDeferredError,
  postModelTrainingJson,
  trainingDeferredDetail
} from './training-http';

type TrainingResponse = {
  model_version?: string;
  status?: 'trained' | 'rejected';
  metrics?: Record<string, number>;
  metadata?: Record<string, unknown>;
  detail?: unknown;
};

export type ImpulsePrecursorTrainingResult = {
  component: 'impulse_precursor_5m';
  stage: 'opportunity_stage_a_shadow';
  target: 'binary_cost_aware_fast_impulse';
  status: 'trained' | 'rejected' | 'skipped' | 'failed';
  detail: string;
  samples: number;
  positives: number;
  positiveRate: number;
  tierCounts: OpportunityTierCounts;
  speedCounts: OpportunitySpeedCounts;
  xauSixDollar: XauSixDollarDiagnostics;
  weightDiagnostics?: OpportunityWeightDiagnostics;
  version?: string;
  metrics?: Record<string, number>;
  probabilityQuality?: OpportunityProbabilityQuality;
  featureStability?: OpportunityFeatureStability;
  qualityGateReasons?: string[];
  trainingSymbol?: string;
  researchOnly: true;
  directionAuthority: false;
  executionAllowed: false;
};

export type OpportunityTrainingRow = UnifiedTrainingRow & {
  /**
   * Stage A only answers whether either executable direction produced a
   * cost-aware 1R/1.5R/2R impulse within five bars. Direction remains audit
   * metadata and is never the target of this learner.
   */
  opportunityLabel: 0 | 1;
  opportunityDirection: -1 | 0 | 1;
  opportunityTier: 'quiet' | 'medium' | 'strong' | 'exceptional';
  opportunityStrength: 0 | 1 | 2 | 3;
  opportunitySpeedRPerBar: number;
  opportunityBarsTo1R: number | null;
  opportunityBarsTo1p5R: number | null;
  opportunityBarsTo2R: number | null;
  fastProfitBucket:
    | 'no_fast_profit'
    | 'immediate_1_2'
    | 'fast_3'
    | 'late_4_5';
  xauSixDollarLabel: 0 | 1 | null;
  xauSixDollarDirection: -1 | 0 | 1 | null;
  xauSixDollarBarsToTarget: number | null;
  labelMaturityAt: string;
};

export type OpportunityTierCounts = {
  quiet: number;
  medium: number;
  strong: number;
  exceptional: number;
};

export type OpportunitySpeedCounts = {
  noFastProfit: number;
  immediateOneToTwoBars: number;
  fastThreeBars: number;
  lateFourToFiveBars: number;
};

export type XauSixDollarDiagnostics = {
  eligible: number;
  positives: number;
  positiveRate: number;
  thresholdPrice: 6;
  unit: 'USD_per_troy_ounce_quote_price';
};

export type OpportunityWeightDiagnostics = {
  contract: string;
  effectiveSamples: number;
  minimum: number;
  maximum: number;
  average: number;
};

type ProbabilitySliceQuality = {
  rocAuc: number | null;
  averagePrecision: number | null;
  positiveRate: number | null;
  averagePrecisionLift: number | null;
  positiveCount: number | null;
  brierScore: number | null;
  expectedCalibrationError: number | null;
  logLoss: number | null;
};

export type OpportunityProbabilityQuality = {
  validationOos: ProbabilitySliceQuality;
  lockedHoldout: ProbabilitySliceQuality;
};

export type OpportunityFeatureStability = {
  available: boolean;
  recordCount: number;
  independentFoldCount: number;
  seedCount: number;
  semantics: 'training_fold_selection_stability_not_causal';
  topFeatures: Array<{
    name: string;
    robustScore: number;
    selectionFrequency: number;
    medianRankPercentile: number;
  }>;
};

export type OpportunityDatasetContract = {
  manifestId: string;
  featureSetVersion: string;
  costModelVersion: string;
  labelContractVersion: string;
  marketStructureFeatureNames: string[];
  metadata: Record<string, unknown>;
};

export const OPPORTUNITY_MARKET_STRUCTURE_SIDECAR_VERSION =
  'unified-liquidity-structure-sidecar-v1';
export const OPPORTUNITY_HYBRID_INPUT_VERSION =
  `${UNIFIED_STATE_VERSION}+liquidity-sidecar-v1`;
export const OPPORTUNITY_LABEL_CONTRACT_VERSION =
  'binary_cost_aware_1R_1p5R_2R_fast_profit_within_5m_v5';
export const OPPORTUNITY_SAMPLE_WEIGHT_CONTRACT_VERSION =
  'average_uniqueness_x_bounded_recency_magnitude_and_first_1R_speed_v4';

const opportunityMarketStructureKeys = [
  'quality',
  'priorHighDistanceAtr',
  'priorLowDistanceAtr',
  'equalHighPoolStrength',
  'equalLowPoolStrength',
  'upperSweepReclaimAtr',
  'lowerSweepReclaimAtr',
  'upperRejectionWickAtr',
  'lowerRejectionWickAtr',
  'bullishDisplacement',
  'bearishDisplacement',
  'bullishImbalanceAtr',
  'bearishImbalanceAtr',
  'compressionBeforeMove',
  'tickActivityExpansion'
] as const;

/**
 * This order intentionally duplicates the API sidecar contract. A mismatch
 * must stop research training instead of silently reinterpreting columns.
 */
export const OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES = (
  ['M1', 'M5'] as const
).flatMap((timeframe) => opportunityMarketStructureKeys.map((key) =>
  `${timeframe.toLowerCase()}_liquidity_${key}`));

const trainingBase = (): string =>
  (process.env.MODEL_TRAINING_URL ?? 'http://localhost:5006').replace(/\/$/, '');
const numeric = (value: string | undefined, fallback: number): number => {
  const parsed = Number.parseInt(value ?? '', 10);
  return Number.isFinite(parsed) ? parsed : fallback;
};

type OpportunitySymbolCheckpoint = {
  schemaVersion: 1;
  lastAttemptedSymbol: string;
  updatedAt: string;
};

const opportunitySymbolCheckpointPath = (): string => resolve(
  __dirname,
  '../../../storage/training-checkpoints/impulse-precursor-symbol.json'
);

export function selectOpportunityTrainingSymbol(
  symbols: readonly string[],
  lastAttemptedSymbol?: string | null
): string {
  const normalized = [...new Set(symbols
    .map((value) => value.trim().toUpperCase())
    .filter(Boolean))];
  if (!normalized.length) throw new Error('OPPORTUNITY_TRAINING_SYMBOLS_EMPTY');
  const previousIndex = lastAttemptedSymbol
    ? normalized.indexOf(lastAttemptedSymbol.trim().toUpperCase())
    : -1;
  return normalized[(previousIndex + 1) % normalized.length]!;
}

async function readOpportunitySymbolCheckpoint(): Promise<OpportunitySymbolCheckpoint | null> {
  try {
    const parsed = JSON.parse(
      await readFile(opportunitySymbolCheckpointPath(), 'utf8')
    ) as Partial<OpportunitySymbolCheckpoint>;
    if (parsed.schemaVersion !== 1
      || typeof parsed.lastAttemptedSymbol !== 'string'
      || !parsed.lastAttemptedSymbol.trim()) return null;
    return {
      schemaVersion: 1,
      lastAttemptedSymbol: parsed.lastAttemptedSymbol.trim().toUpperCase(),
      updatedAt: typeof parsed.updatedAt === 'string' ? parsed.updatedAt : ''
    };
  } catch {
    return null;
  }
}

async function writeOpportunitySymbolCheckpoint(trainingSymbol: string): Promise<void> {
  const target = opportunitySymbolCheckpointPath();
  const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
  await mkdir(dirname(target), { recursive: true });
  await writeFile(temporary, JSON.stringify({
    schemaVersion: 1,
    lastAttemptedSymbol: trainingSymbol,
    updatedAt: new Date().toISOString()
  } satisfies OpportunitySymbolCheckpoint, null, 2), 'utf8');
  await rename(temporary, target);
}
const finiteMetric = (
  metrics: Record<string, number> | undefined,
  name: string
): number | null => {
  const value = metrics?.[name];
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
};
const finiteMetricAlias = (
  metrics: Record<string, number> | undefined,
  names: string[]
): number | null => {
  for (const name of names) {
    const value = finiteMetric(metrics, name);
    if (value !== null) return value;
  }
  return null;
};
const probabilitySlice = (
  metrics: Record<string, number> | undefined,
  prefix: 'validation_oos' | 'test'
): ProbabilitySliceQuality => {
  // The training service historically exposed the aggregate walk-forward
  // slice as `validation_*`; newer callers may normalize it to
  // `validation_oos_*`. Accept both, preferring the explicit OOS name, so
  // Telegram/dashboard reports never replace valid evidence with zero.
  const names = (metric: string): string[] => prefix === 'validation_oos'
    ? [`validation_oos_${metric}`, `validation_${metric}`]
    : [`test_${metric}`];
  const averagePrecision = finiteMetricAlias(
    metrics,
    names('average_precision')
  );
  const positiveRate = finiteMetricAlias(metrics, names('positive_rate'));
  return {
    rocAuc: finiteMetricAlias(metrics, names('roc_auc')),
    averagePrecision,
    positiveRate,
    averagePrecisionLift: averagePrecision !== null && positiveRate !== null
      ? averagePrecision - positiveRate
      : null,
    positiveCount: finiteMetricAlias(metrics, names('positive_count')),
    brierScore: finiteMetricAlias(metrics, names('brier_score')),
    expectedCalibrationError: finiteMetricAlias(
      metrics,
      names('expected_calibration_error')
    ),
    logLoss: finiteMetricAlias(metrics, names('log_loss'))
  };
};

export function opportunityProbabilityQuality(
  metrics: Record<string, number> | undefined
): OpportunityProbabilityQuality {
  return {
    validationOos: probabilitySlice(metrics, 'validation_oos'),
    lockedHoldout: probabilitySlice(metrics, 'test')
  };
}

export function opportunityFeatureStability(
  metadata: Record<string, unknown> | undefined
): OpportunityFeatureStability | undefined {
  const evaluation = metadata?.evaluation;
  if (!evaluation || typeof evaluation !== 'object' || Array.isArray(evaluation)) {
    return undefined;
  }
  const raw = (evaluation as Record<string, unknown>).feature_selection_stability;
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const value = raw as Record<string, unknown>;
  const features = Array.isArray(value.features) ? value.features : [];
  const topFeatures = features.flatMap((item) => {
    if (!item || typeof item !== 'object' || Array.isArray(item)) return [];
    const feature = item as Record<string, unknown>;
    const name = typeof feature.name === 'string' ? feature.name.trim() : '';
    const robustScore = typeof feature.robust_score === 'number'
      ? feature.robust_score
      : Number.NaN;
    const selectionFrequency = typeof feature.selection_frequency === 'number'
      ? feature.selection_frequency
      : Number.NaN;
    const medianRankPercentile = typeof feature.median_rank_percentile === 'number'
      ? feature.median_rank_percentile
      : Number.NaN;
    if (
      !name
      || !Number.isFinite(robustScore)
      || !Number.isFinite(selectionFrequency)
      || !Number.isFinite(medianRankPercentile)
    ) return [];
    return [{
      name: name.slice(0, 160),
      robustScore,
      selectionFrequency,
      medianRankPercentile
    }];
  }).slice(0, 10);
  return {
    available: value.available === true,
    recordCount: Math.max(0, Number(value.record_count) || 0),
    independentFoldCount: Math.max(
      0,
      Number(value.independent_fold_count) || 0
    ),
    seedCount: Math.max(0, Number(value.seed_count) || 0),
    semantics: 'training_fold_selection_stability_not_causal',
    topFeatures
  };
}

/**
 * Refuse legacy/partial datasets before fitting. A Stage A artifact is
 * meaningful only when features are point-in-time and its binary target was
 * derived from the exact executable direction/cost contract used by the
 * current system.
 */
export function assertOpportunityDatasetContract(
  dataset: OpportunityDatasetContract,
  horizonMinutes = 5
): void {
  if (!dataset.manifestId || dataset.manifestId === 'unknown') {
    throw new Error('OPPORTUNITY_DATASET_MANIFEST_REQUIRED');
  }
  if (dataset.featureSetVersion !== UNIFIED_STATE_VERSION) {
    throw new Error('OPPORTUNITY_FEATURE_SET_CONTRACT_MISMATCH');
  }
  if (
    !dataset.costModelVersion
    || dataset.costModelVersion === 'unknown'
  ) {
    throw new Error('OPPORTUNITY_COST_MODEL_CONTRACT_REQUIRED');
  }
  if (
    dataset.labelContractVersion
    !== UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION
  ) {
    throw new Error('OPPORTUNITY_DIRECTION_LABEL_CONTRACT_MISMATCH');
  }
  if (dataset.metadata.pointInTime !== true) {
    throw new Error('OPPORTUNITY_POINT_IN_TIME_DATASET_REQUIRED');
  }
  if (
    dataset.metadata.marketStructureSidecarVersion
    !== OPPORTUNITY_MARKET_STRUCTURE_SIDECAR_VERSION
  ) {
    throw new Error('OPPORTUNITY_MARKET_STRUCTURE_VERSION_MISMATCH');
  }
  if (
    dataset.metadata.marketStructureFeatureCount
    !== OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES.length
  ) {
    throw new Error('OPPORTUNITY_MARKET_STRUCTURE_FEATURE_COUNT_MISMATCH');
  }
  if (
    !Array.isArray(dataset.marketStructureFeatureNames)
    || dataset.marketStructureFeatureNames.length
    !== OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES.length
  ) {
    throw new Error('OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES_REQUIRED');
  }
  if (dataset.marketStructureFeatureNames.some(
    (name, index) => name !== OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES[index]
  )) {
    throw new Error('OPPORTUNITY_MARKET_STRUCTURE_FEATURE_ORDER_MISMATCH');
  }
  if (
    dataset.metadata.impulseMaturityPolicy
    !== 'full_directional_horizon_close'
  ) {
    throw new Error('OPPORTUNITY_FULL_HORIZON_MATURITY_REQUIRED');
  }
  if (
    dataset.metadata.impulseDefinitionVersion
    !== IMPULSE_LABEL_CONTRACT_VERSION
  ) {
    throw new Error('OPPORTUNITY_IMPULSE_LABEL_CONTRACT_MISMATCH');
  }
  if (dataset.metadata.impulseWindowBars !== 5) {
    throw new Error('OPPORTUNITY_IMPULSE_WINDOW_CONTRACT_MISMATCH');
  }
  const plan = dataset.metadata.executionPlan;
  if (!plan || typeof plan !== 'object') {
    throw new Error('OPPORTUNITY_EXECUTION_PLAN_REQUIRED');
  }
  const executionPlan = plan as Record<string, unknown>;
  const rewardRisk = executionPlan.minimumRiskReward;
  const planHorizon = executionPlan.maxHorizonMinutes;
  if (
    typeof rewardRisk !== 'number'
    || !Number.isFinite(rewardRisk)
    || rewardRisk < 2
  ) {
    throw new Error('OPPORTUNITY_MINIMUM_2R_CONTRACT_REQUIRED');
  }
  if (
    typeof planHorizon !== 'number'
    || planHorizon !== horizonMinutes
  ) {
    throw new Error('OPPORTUNITY_HORIZON_CONTRACT_MISMATCH');
  }
  if (executionPlan.costModel !== dataset.costModelVersion) {
    throw new Error('OPPORTUNITY_EXECUTION_COST_MODEL_MISMATCH');
  }
}

/**
 * Verify the auxiliary matrix independently of the v6 primary matrix. This
 * runs before class/sample skips so malformed sidecar evidence is fail-closed
 * and can never produce a misleading research artifact.
 */
export function assertOpportunityMarketStructureRows(
  rows: readonly Pick<UnifiedTrainingRow, 'marketStructureFeatures'>[]
): void {
  for (const row of rows) {
    if (!Array.isArray(row.marketStructureFeatures)) {
      throw new Error('OPPORTUNITY_MARKET_STRUCTURE_ROW_REQUIRED');
    }
    if (
      row.marketStructureFeatures.length
      !== OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES.length
    ) {
      throw new Error('OPPORTUNITY_MARKET_STRUCTURE_ROW_WIDTH_MISMATCH');
    }
    if (row.marketStructureFeatures.some((value) => !Number.isFinite(value))) {
      throw new Error('OPPORTUNITY_MARKET_STRUCTURE_ROW_NON_FINITE');
    }
  }
}

/**
 * Select only fully matured event labels. The direction attached to a fast
 * move remains audit metadata and is never the sidecar target.
 */
export function buildImpulseTrainingRows(
  rows: UnifiedTrainingRow[],
  now = Date.now()
): Array<UnifiedTrainingRow & { impulseLabel: 0 | 1 }> {
  return rows.flatMap((row) => {
    if (
      row.impulseLabel === null
      || row.impulseDefinitionVersion !== IMPULSE_LABEL_CONTRACT_VERSION
      || !row.impulseMaturityAt
    ) return [];
    const maturity = Date.parse(row.impulseMaturityAt);
    if (!Number.isFinite(maturity) || maturity > now) return [];
    return [{ ...row, impulseLabel: row.impulseLabel }];
  });
}

const expectedImpulseTier = (
  strength: 0 | 1 | 2 | 3
): OpportunityTrainingRow['opportunityTier'] => strength === 3
  ? 'exceptional'
  : strength === 2
    ? 'strong'
    : strength === 1
      ? 'medium'
      : 'quiet';

const expectedImpulseRiskReward = (
  strength: 0 | 1 | 2 | 3
): 0 | 1 | 1.5 | 2 => strength === 3
  ? 2
  : strength === 2
    ? 1.5
    : strength === 1
      ? 1
      : 0;

/**
 * Build Stage A without changing the existing direction target. A positive
 * observation means the dedicated impulse contract found an unambiguous Buy
 * or Sell whose cost-aware 1R/1.5R/2R barrier was reached inside five future
 * M1 bars.
 * The primary direction label is deliberately ignored: Stage A must learn
 * the fast-move target, not silently fall back to generic 5m tradeability.
 *
 * `impulseMaturityAt` is intentionally used only as the API's explicit
 * full-horizon availability clock. Early target arrival never makes a row
 * trainable early, which avoids label leakage.
 */
export function buildOpportunityTrainingRows(
  rows: UnifiedTrainingRow[],
  now = Date.now(),
  horizonMinutes = 5
): OpportunityTrainingRow[] {
  const horizonMilliseconds = horizonMinutes * 60_000;
  const seen = new Set<string>();
  return rows.flatMap((row) => {
    if (
      row.impulseDefinitionVersion !== IMPULSE_LABEL_CONTRACT_VERSION
      || !row.impulseMaturityAt
      || row.impulseLabel === null
      || row.impulseStrength === null
      || row.impulseTier === null
      || row.impulseTargetRiskReward === null
    ) {
      throw new Error('OPPORTUNITY_ROW_MATURITY_CONTRACT_MISMATCH');
    }
    const decision = Date.parse(row.timestamp);
    const maturity = Date.parse(row.impulseMaturityAt);
    if (
      !Number.isFinite(decision)
      || !Number.isFinite(maturity)
      || maturity !== decision + horizonMilliseconds
    ) {
      throw new Error('OPPORTUNITY_ROW_MATURITY_CLOCK_INVALID');
    }
    if (maturity > now) return [];
    const expectedTier = expectedImpulseTier(row.impulseStrength);
    const expectedRiskReward = expectedImpulseRiskReward(row.impulseStrength);
    const positive = row.impulseLabel === 1;
    const barsToTarget = row.impulseBarsToTarget;
    const barsTo1R = row.impulseBarsTo1R;
    const barsTo1p5R = row.impulseBarsTo1p5R;
    const barsTo2R = row.impulseBarsTo2R;
    const direction = row.impulseDirection;
    const expectedBucket = barsTo1R === null
      ? 'no_fast_profit'
      : barsTo1R <= 2
        ? 'immediate_1_2'
        : barsTo1R === 3
          ? 'fast_3'
          : 'late_4_5';
    const xau = row.symbol.trim().toUpperCase() === 'XAUUSD';
    const xauContractValid = xau
      ? row.xauSixDollarThresholdPrice === 6
        && (row.xauSixDollarLabel === 0 || row.xauSixDollarLabel === 1)
        && (row.xauSixDollarLabel === 1
          ? (row.xauSixDollarDirection === -1
            || row.xauSixDollarDirection === 1)
            && row.xauSixDollarBarsToTarget !== null
            && row.xauSixDollarBarsToTarget >= 1
            && row.xauSixDollarBarsToTarget <= 5
          : row.xauSixDollarDirection === 0
            && row.xauSixDollarBarsToTarget === null)
      : row.xauSixDollarLabel === null
        && row.xauSixDollarDirection === null
        && row.xauSixDollarBarsToTarget === null
        && row.xauSixDollarThresholdPrice === null;
    if (
      row.impulseTier !== expectedTier
      || row.impulseTargetRiskReward !== expectedRiskReward
      || row.fastProfitBucket !== expectedBucket
      || row.impulseMaxFavorableMove5mPrice === null
      || row.impulseMaxAdverseMove5mPrice === null
      || row.impulseMaxFavorableMove5mR === null
      || row.impulseMaxAdverseMove5mR === null
      || !xauContractValid
      || (positive && (
        row.impulseStrength < 1
        || barsToTarget === null
        || barsToTarget < 1
        || barsToTarget > 5
        || (direction !== -1 && direction !== 1)
        || row.impulseTargetRPerBar === null
        || !(row.impulseTargetRPerBar > 0)
        || barsTo1R === null
        || barsTo1R < 1
        || barsTo1R > 5
        || (row.impulseStrength >= 2 && barsTo1p5R === null)
        || (row.impulseStrength < 2 && barsTo1p5R !== null)
        || (row.impulseStrength >= 3 && barsTo2R === null)
        || (row.impulseStrength < 3 && barsTo2R !== null)
        || (barsTo1p5R !== null && barsTo1p5R < barsTo1R)
        || (barsTo2R !== null
          && barsTo2R < (barsTo1p5R ?? barsTo1R))
        || Math.abs(
          row.impulseTargetRPerBar
            - (row.impulseTargetRiskReward / barsToTarget)
        ) > 1e-9
      ))
      || (!positive && (
        row.impulseStrength !== 0
        || row.impulseTier !== 'quiet'
        || barsToTarget !== null
        || barsTo1R !== null
        || barsTo1p5R !== null
        || barsTo2R !== null
        || direction !== 0
        || row.impulseTargetRPerBar !== 0
      ))
    ) {
      throw new Error('OPPORTUNITY_IMPULSE_ROW_CONTRACT_INVALID');
    }
    const observationId = `${row.symbol.trim().toUpperCase()}:${row.timestamp}`;
    if (seen.has(observationId)) {
      throw new Error('OPPORTUNITY_DUPLICATE_OBSERVATION');
    }
    seen.add(observationId);
    return [{
      ...row,
      opportunityLabel: row.impulseLabel,
      opportunityDirection: row.impulseDirection ?? 0,
      opportunityTier: row.impulseTier,
      opportunityStrength: row.impulseStrength,
      opportunitySpeedRPerBar: row.impulseTargetRPerBar ?? 0,
      opportunityBarsTo1R: barsTo1R,
      opportunityBarsTo1p5R: barsTo1p5R,
      opportunityBarsTo2R: barsTo2R,
      fastProfitBucket: row.fastProfitBucket,
      xauSixDollarLabel: row.xauSixDollarLabel,
      xauSixDollarDirection: row.xauSixDollarDirection,
      xauSixDollarBarsToTarget: row.xauSixDollarBarsToTarget,
      labelMaturityAt: row.impulseMaturityAt
    }];
  });
}

export function opportunitySpeedCounts(
  rows: readonly OpportunityTrainingRow[]
): OpportunitySpeedCounts {
  const counts: OpportunitySpeedCounts = {
    noFastProfit: 0,
    immediateOneToTwoBars: 0,
    fastThreeBars: 0,
    lateFourToFiveBars: 0
  };
  for (const row of rows) {
    if (row.fastProfitBucket === 'no_fast_profit') counts.noFastProfit += 1;
    else if (row.fastProfitBucket === 'immediate_1_2') {
      counts.immediateOneToTwoBars += 1;
    } else if (row.fastProfitBucket === 'fast_3') counts.fastThreeBars += 1;
    else counts.lateFourToFiveBars += 1;
  }
  return counts;
}

export function xauSixDollarDiagnostics(
  rows: readonly OpportunityTrainingRow[]
): XauSixDollarDiagnostics {
  const eligible = rows.filter(
    (row) => row.xauSixDollarLabel === 0 || row.xauSixDollarLabel === 1
  );
  const positives = eligible.filter(
    (row) => row.xauSixDollarLabel === 1
  ).length;
  return {
    eligible: eligible.length,
    positives,
    positiveRate: eligible.length ? positives / eligible.length : 0,
    thresholdPrice: 6,
    unit: 'USD_per_troy_ounce_quote_price'
  };
}

export function opportunityTierCounts(
  rows: readonly OpportunityTrainingRow[]
): OpportunityTierCounts {
  const counts: OpportunityTierCounts = {
    quiet: 0,
    medium: 0,
    strong: 0,
    exceptional: 0
  };
  for (const row of rows) counts[row.opportunityTier] += 1;
  return counts;
}

/**
 * Five consecutive M1 labels describe heavily overlapping future paths. The
 * uniqueness component prevents one move from being counted five times. The
 * small tier multipliers and first-1R speed multipliers let repeated larger,
 * faster moves matter more without allowing one exceptional candle to
 * dominate a fit. Raw XAUUSD $6 outcomes are audit-only because instrument
 * identity is not part of the shared feature vector. Values are
 * normalized to mean one so estimator regularization remains comparable.
 */
export function opportunitySampleWeights(
  rows: readonly OpportunityTrainingRow[]
): number[] {
  if (!rows.length) return [];
  const uniqueness = unifiedAverageUniquenessWeights(rows, 5);
  const recency = unifiedBoundedRecencyMultipliers(rows);
  const raw = rows.map((row, index) => {
    const tierMultiplier = 1 + (.1 * row.opportunityStrength);
    const speedMultiplier = row.opportunityLabel !== 1
      ? 1
      : row.opportunityBarsTo1R === 1
        ? 1.2
        : row.opportunityBarsTo1R === 2
          ? 1.15
          : row.opportunityBarsTo1R === 3
            ? 1.1
            : row.opportunityBarsTo1R === 4
              ? 1.05
              : 1;
    // Shrink uniqueness halfway back toward one. This retains overlap
    // correction while avoiding extreme weights at sparse window edges.
    const unique = 1 + (.5 * ((uniqueness[index] ?? 1) - 1));
    return Math.max(
      .25,
      Math.min(
        2,
        unique * (recency[index] ?? 1) * tierMultiplier * speedMultiplier
      )
    );
  });
  const average = raw.reduce((sum, value) => sum + value, 0) / raw.length;
  return raw.map((value) => value / Math.max(average, Number.EPSILON));
}

export function opportunityWeightDiagnostics(
  weights: readonly number[]
): OpportunityWeightDiagnostics {
  if (!weights.length) return {
    contract: OPPORTUNITY_SAMPLE_WEIGHT_CONTRACT_VERSION,
    effectiveSamples: 0,
    minimum: 0,
    maximum: 0,
    average: 0
  };
  const sum = weights.reduce((total, value) => total + value, 0);
  const sumSquares = weights.reduce(
    (total, value) => total + (value * value),
    0
  );
  return {
    contract: OPPORTUNITY_SAMPLE_WEIGHT_CONTRACT_VERSION,
    effectiveSamples: (sum * sum) / Math.max(sumSquares, Number.EPSILON),
    minimum: Math.min(...weights),
    maximum: Math.max(...weights),
    average: sum / weights.length
  };
}

const emptyResult = (
  status: ImpulsePrecursorTrainingResult['status'],
  detail: string,
  samples = 0,
  positives = 0,
  tierCounts: OpportunityTierCounts = {
    quiet: samples - positives,
    medium: 0,
    strong: 0,
    exceptional: 0
  },
  speedCounts: OpportunitySpeedCounts = {
    noFastProfit: samples - positives,
    immediateOneToTwoBars: positives,
    fastThreeBars: 0,
    lateFourToFiveBars: 0
  },
  xauSixDollar: XauSixDollarDiagnostics = {
    eligible: 0,
    positives: 0,
    positiveRate: 0,
    thresholdPrice: 6,
    unit: 'USD_per_troy_ounce_quote_price'
  }
): ImpulsePrecursorTrainingResult => ({
  component: 'impulse_precursor_5m',
  stage: 'opportunity_stage_a_shadow',
  target: 'binary_cost_aware_fast_impulse',
  status,
  detail,
  samples,
  positives,
  positiveRate: samples ? positives / samples : 0,
  tierCounts,
  speedCounts,
  xauSixDollar,
  researchOnly: true,
  directionAuthority: false,
  executionAllowed: false
});

export function buildOpportunityTrainingRequest(
  runId: string,
  dataset: {
    datasetVersion: string;
    manifestId: string;
    featureSetVersion: string;
    costModelVersion: string;
    featureNames: string[];
    marketStructureFeatureNames: string[];
  },
  rows: OpportunityTrainingRow[],
  trainingSymbol: string
): Record<string, unknown> {
  const normalizedTrainingSymbol = trainingSymbol.trim().toUpperCase();
  if (!normalizedTrainingSymbol) {
    throw new Error('OPPORTUNITY_TRAINING_SYMBOL_REQUIRED');
  }
  if (!rows.length || rows.some(
    (row) => row.symbol.trim().toUpperCase() !== normalizedTrainingSymbol
  )) {
    throw new Error('OPPORTUNITY_POOLED_SYMBOL_TRAINING_FORBIDDEN');
  }
  assertOpportunityMarketStructureRows(rows);
  if (
    !Array.isArray(dataset.marketStructureFeatureNames)
    || dataset.marketStructureFeatureNames.length
      !== OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES.length
    || dataset.marketStructureFeatureNames.some(
      (name, index) => name !== OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES[index]
    )
  ) {
    throw new Error('OPPORTUNITY_MARKET_STRUCTURE_FEATURE_ORDER_MISMATCH');
  }
  const primaryFeatureCount = dataset.featureNames.length;
  const marketStructureFeatureCount =
    dataset.marketStructureFeatureNames.length;
  const sampleWeights = opportunitySampleWeights(rows);
  const evaluationSampleWeights = unifiedAverageUniquenessWeights(rows, 5);
  return {
    run_id: runId,
    model_type: 'unified_opportunity_5m',
    training_symbol: normalizedTrainingSymbol,
    algorithm: process.env.IMPULSE_PRECURSOR_ALGORITHM ?? 'lightgbm',
    features: rows.map((row) => [
      ...row.features,
      ...row.marketStructureFeatures!
    ]),
    labels: rows.map((row) => row.opportunityLabel),
    timestamps: rows.map((row) => row.timestamp),
    symbols: rows.map((row) => row.symbol),
    observation_ids: rows.map(
      (row) => `${row.symbol.trim().toUpperCase()}:${row.timestamp}`
    ),
    sample_weights: sampleWeights,
    evaluation_sample_weights: evaluationSampleWeights,
    feature_names: [
      ...dataset.featureNames,
      ...dataset.marketStructureFeatureNames
    ],
    state_version: OPPORTUNITY_HYBRID_INPUT_VERSION,
    dataset_version: dataset.datasetVersion,
    dataset_manifest_id: dataset.manifestId,
    feature_set_version: OPPORTUNITY_HYBRID_INPUT_VERSION,
    cost_model_version: dataset.costModelVersion,
    code_commit: process.env.CODE_COMMIT ?? 'unknown',
    label_contract: {
      version: OPPORTUNITY_LABEL_CONTRACT_VERSION,
      sourceDirectionLabelContractVersion:
        UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
      sourcePrimaryFeatureSetVersion: dataset.featureSetVersion,
      inputFeatureContract: {
        version: OPPORTUNITY_HYBRID_INPUT_VERSION,
        primary: {
          version: UNIFIED_STATE_VERSION,
          featureCount: primaryFeatureCount
        },
        marketStructureSidecar: {
          version: OPPORTUNITY_MARKET_STRUCTURE_SIDECAR_VERSION,
          featureCount: marketStructureFeatureCount,
          provenance: 'closed_ohlc_and_mt5_tick_volume',
          interpretation: 'observable_liquidity_proxy_not_participant_intent',
          researchOnly: true,
          directionAuthority: false,
          executionAuthority: false
        },
        combinedFeatureCount:
          primaryFeatureCount + marketStructureFeatureCount
      },
      targetKind: 'binary_cost_aware_fast_impulse',
      horizonMinutes: 5,
      targetHorizonMinutes: 5,
      minimumImpulseRiskReward: 1,
      maximumImpulseRiskReward: 2,
      sourceExecutionMinimumRiskReward: 2,
      fillPolicy: 'next_m1_open_after_decision_v1',
      sourceImpulseLabelContractVersion: IMPULSE_LABEL_CONTRACT_VERSION,
      positivePolicy: 'unambiguous_cost_aware_at_least_1R_first_passage_within_5_future_m1_bars',
      negativePolicy: '1R_not_reached_before_stop_within_5_bars_or_ambiguous',
      magnitudeTierPolicy: {
        medium: 'cost_aware_1R_within_5_bars',
        strong: 'cost_aware_1p5R_within_5_bars',
        exceptional: 'cost_aware_2R_within_5_bars'
      },
      fastProfitTimingPolicy: {
        target: 'first_unambiguous_cost_aware_1R_arrival',
        immediate: 'bars_1_to_2',
        fast: 'bar_3',
        lateWithinWindow: 'bars_4_to_5',
        noFastProfit: '1R_not_reached_before_stop_or_ambiguous'
      },
      xauSixDollarAuditPolicy: {
        symbol: 'XAUUSD',
        thresholdPrice: 6,
        unit: 'USD_per_troy_ounce_quote_price',
        lossAuthority: false,
        reason: 'instrument_specific_diagnostic_target_not_shared_loss_authority'
      },
      trainingScope: {
        version: 'unified-per-symbol-estimator-v1',
        trainingSymbol: normalizedTrainingSymbol,
        pooledEstimator: false,
        crossSymbolContextMayBeInputOnly: true,
        crossSymbolRowsAllowed: false
      },
      sampleWeightContract: OPPORTUNITY_SAMPLE_WEIGHT_CONTRACT_VERSION,
      evaluationSampleWeightContract:
        'average_inverse_label_concurrency_per_symbol_v1',
      sampleWeightPolicy: {
        overlap: 'average_inverse_5m_label_concurrency_per_symbol',
        shrinkage: '50pct_toward_equal_weight',
        recency: {
          version: 'bounded_per_symbol_exponential_recency_v1',
          halfLifeDays: Number.parseFloat(
            process.env.UNIFIED_FIT_RECENCY_HALF_LIFE_DAYS ?? '30'
          ),
          minimumMultiplier: Number.parseFloat(
            process.env.UNIFIED_FIT_RECENCY_MIN_MULTIPLIER ?? '0.85'
          ),
          maximumMultiplier: Number.parseFloat(
            process.env.UNIFIED_FIT_RECENCY_MAX_MULTIPLIER ?? '1.25'
          ),
          evaluationAuthority: false
        },
        tierMultipliers: { quiet: 1, medium: 1.1, strong: 1.2, exceptional: 1.3 },
        first1RSpeedMultipliers: { bar1: 1.2, bar2: 1.15, bar3: 1.1, bar4: 1.05, bar5: 1 },
        normalization: 'mean_one',
        purpose: 'repeatable_magnitude_evidence_not_single_event_reward'
      },
      ambiguousBarrierPolicy: 'not_opportunity',
      maturityPolicy: 'full_5m_horizon_close',
      pointInTime: true,
      costAware: true,
      costModel: dataset.costModelVersion,
      stage: 'opportunity_stage_a_shadow',
      executionAuthority: false,
      directionAuthority: false,
      researchOnly: true,
      executionAllowed: false
    },
    validation_mode: 'purged_walk_forward',
    walk_forward_folds: Math.max(
      3,
      Math.min(
        10,
        numeric(process.env.MODEL_WALK_FORWARD_FOLDS, 5)
      )
    ),
    // Five deterministic fits are required by the configured quality gate.
    // A single lucky seed can therefore never promote this research model.
    walk_forward_seeds: [41, 43, 47, 53, 59],
    purge_bars: 5,
    embargo_bars: 5,
    purge_gap_samples: 10,
    // Costs are already embedded in the target-distance/first-passage label.
    // Sending another synthetic bps penalty would double-count friction.
    transaction_cost_bps: 0
  };
}

export async function runImpulsePrecursorTraining(): Promise<ImpulsePrecursorTrainingResult> {
  if ((process.env.IMPULSE_PRECURSOR_TRAINING_ENABLED ?? 'true').toLowerCase() !== 'true') {
    return emptyResult(
      'skipped',
      'OPPORTUNITY_STAGE_A_TRAINING_DISABLED'
    );
  }
  const minimum = Math.max(
    500,
    numeric(process.env.IMPULSE_PRECURSOR_MIN_SAMPLES, 2_000)
  );
  const minimumPositives = Math.max(
    20,
    numeric(process.env.IMPULSE_PRECURSOR_MIN_POSITIVES, 100)
  );
  const limit = Math.max(
    minimum,
    Math.min(
      100_000,
      numeric(
        process.env.IMPULSE_PRECURSOR_DATASET_LIMIT
          ?? process.env.UNIFIED_MARKET_DATASET_LIMIT,
        30_000
      )
    )
  );
  let samples = 0;
  let positives = 0;
  let positiveRate = 0;
  let tierCounts: OpportunityTierCounts = {
    quiet: 0,
    medium: 0,
    strong: 0,
    exceptional: 0
  };
  let speedCounts: OpportunitySpeedCounts = {
    noFastProfit: 0,
    immediateOneToTwoBars: 0,
    fastThreeBars: 0,
    lateFourToFiveBars: 0
  };
  let xauSixDollar: XauSixDollarDiagnostics = {
    eligible: 0,
    positives: 0,
    positiveRate: 0,
    thresholdPrice: 6,
    unit: 'USD_per_troy_ounce_quote_price'
  };
  let weightDiagnostics: OpportunityWeightDiagnostics | undefined;
  let trainingSymbol = '';
  try {
    const configuredSymbols = unifiedTrainingSymbols();
    const checkpoint = await readOpportunitySymbolCheckpoint();
    trainingSymbol = selectOpportunityTrainingSymbol(
      configuredSymbols,
      checkpoint?.lastAttemptedSymbol
    );
    const dataset = await fetchUnifiedMarketDataset(5, limit, trainingSymbol);
    assertUnifiedSymbolAwareDataset(dataset, trainingSymbol);
    assertOpportunityDatasetContract(dataset, 5);
    assertOpportunityMarketStructureRows(dataset.rows);
    const rows = buildOpportunityTrainingRows(dataset.rows);
    samples = rows.length;
    positives = rows.filter((row) => row.opportunityLabel === 1).length;
    positiveRate = samples ? positives / samples : 0;
    tierCounts = opportunityTierCounts(rows);
    speedCounts = opportunitySpeedCounts(rows);
    xauSixDollar = xauSixDollarDiagnostics(rows);
    weightDiagnostics = opportunityWeightDiagnostics(
      opportunitySampleWeights(rows)
    );
    if (rows.length < minimum) {
      return {
        ...emptyResult(
        'skipped',
        'OPPORTUNITY_STAGE_A_MINIMUM_SAMPLES_NOT_MET',
        samples,
        positives,
        tierCounts,
        speedCounts,
        xauSixDollar
        ),
        trainingSymbol
      };
    }
    if (positives < minimumPositives || samples - positives < minimumPositives) {
      return {
        ...emptyResult(
        'skipped',
        'OPPORTUNITY_STAGE_A_CLASS_EVIDENCE_NOT_MET',
        samples,
        positives,
        tierCounts,
        speedCounts,
        xauSixDollar
        ),
        trainingSymbol
      };
    }
    const runId = `opportunity-stage-a-${trainingSymbol.toLowerCase()}-${new Date()
      .toISOString()
      .replace(/[-:.TZ]/g, '')}-${randomUUID().slice(0, 8)}`;
    const response = await postModelTrainingJson<TrainingResponse>(
      `${trainingBase()}/train`,
       buildOpportunityTrainingRequest(runId, dataset, rows, trainingSymbol),
      {
        timeoutMs: Math.max(
          300,
          Math.min(
            3_600,
            numeric(process.env.IMPULSE_PRECURSOR_TIMEOUT_SECONDS, 1_200)
          )
        ) * 1_000,
        idempotent: true,
        transportRetries: 1,
        waitForBusy: false
      }
    );
    const training = response.body;
    if (response.statusCode < 200 || response.statusCode >= 300) {
      const detail = typeof training?.detail === 'string'
        ? training.detail
        : `HTTP_${response.statusCode}`;
      throw new Error(`OPPORTUNITY_STAGE_A_TRAINING_${detail}`);
    }
    if (training?.status !== 'trained' && training?.status !== 'rejected') {
      throw new Error('OPPORTUNITY_STAGE_A_TRAINING_RESPONSE_INVALID');
    }
    const qualityGateReasons = qualityGateReasonsFromMetadata(training.metadata);
    const probabilityQuality = opportunityProbabilityQuality(training.metrics);
    const featureStability = opportunityFeatureStability(training.metadata);
    return {
      component: 'impulse_precursor_5m',
      stage: 'opportunity_stage_a_shadow',
      target: 'binary_cost_aware_fast_impulse',
      status: training.status,
      detail: training.status === 'trained'
        ? 'OPPORTUNITY_STAGE_A_OOS_GATES_PASSED_RESEARCH_ONLY'
        : 'OPPORTUNITY_STAGE_A_OOS_GATES_REJECTED',
      samples,
      positives,
      positiveRate,
      tierCounts,
      speedCounts,
      xauSixDollar,
      weightDiagnostics,
      version: training.model_version,
      metrics: training.metrics,
      probabilityQuality,
      ...(featureStability ? { featureStability } : {}),
      ...(qualityGateReasons.length ? { qualityGateReasons } : {}),
      trainingSymbol,
      researchOnly: true,
      directionAuthority: false,
      executionAllowed: false
    };
  } catch (error) {
    if (isTrainingDeferredError(error)) {
      const result = emptyResult(
        'skipped',
        trainingDeferredDetail(error),
        samples,
        positives,
        tierCounts,
        speedCounts,
        xauSixDollar
      );
      return trainingSymbol ? { ...result, trainingSymbol } : result;
    }
    return {
      component: 'impulse_precursor_5m',
      stage: 'opportunity_stage_a_shadow',
      target: 'binary_cost_aware_fast_impulse',
      status: 'failed',
      detail: error instanceof Error
        ? error.message
        : 'OPPORTUNITY_STAGE_A_TRAINING_FAILED',
      samples,
      positives,
      positiveRate,
      tierCounts,
      speedCounts,
      xauSixDollar,
      ...(weightDiagnostics ? { weightDiagnostics } : {}),
      ...(trainingSymbol ? { trainingSymbol } : {}),
      researchOnly: true,
      directionAuthority: false,
      executionAllowed: false
    };
  } finally {
    if (trainingSymbol) {
      await writeOpportunitySymbolCheckpoint(trainingSymbol).catch(() => undefined);
    }
  }
}

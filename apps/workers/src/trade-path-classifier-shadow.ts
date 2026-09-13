import { createHash, randomUUID } from 'node:crypto';
import {
  mkdir, open, readFile, rename, stat, unlink, writeFile
} from 'node:fs/promises';
import path from 'node:path';
import { fetchLearningCanaryExperiences } from './learning-canary-analysis';
import {
  buildTradePathQualityTrainingDataset,
  type TradePathQualityTrainingExample,
  type TradePathDirection,
  type TradePathSession
} from './trade-path-quality-shadow';

export const TRADE_PATH_CLASSIFIER_SHADOW_CONTRACT =
  'trade-path-classifier-shadow-v1' as const;
export const TRADE_PATH_CLASSIFIER_INFERENCE_CONTRACT =
  'trade-path-classifier-inference-v1' as const;
export const TRADE_PATH_CLASSIFIER_PREQUENTIAL_CONTRACT =
  'trade-path-classifier-prequential-evidence-v1' as const;
export const TRADE_PATH_CLASSIFIER_LEDGER_CONTRACT =
  'trade-path-classifier-prediction-ledger-v1' as const;

export const TRADE_PATH_CLASSIFIER_POLICY = Object.freeze({
  temporalSplit: 'strict_chronological_decision_day_60_20_20_v1',
  maximumScopes: 32,
  maximumSelectedFeaturesPerHead: 24,
  minimumDiscoverySamplesForFit: 24,
  minimumDiscoveryIndependentDaysForFit: 6,
  minimumDiscoveryClassSamplesForFit: 6,
  minimumValidationSamplesForGate: 12,
  minimumValidationIndependentDaysForGate: 3,
  minimumValidationClassSamplesForGate: 3,
  minimumLockedSamplesForGate: 20,
  minimumLockedIndependentDaysForGate: 4,
  minimumLockedClassSamplesForGate: 5,
  minimumValidationBalancedAccuracy: .52,
  minimumValidationRocAuc: .52,
  minimumLockedBalancedAccuracy: .55,
  minimumLockedRocAuc: .57,
  minimumLockedLogLossSkill: .005,
  minimumProspectiveSamplesForGate: 100,
  minimumProspectiveIndependentDaysForGate: 20,
  minimumProspectiveClassSamplesForGate: 20,
  minimumProspectiveBalancedAccuracy: .55,
  minimumProspectiveRocAuc: .57,
  minimumProspectiveLogLossSkill: .005,
  maximumProspectiveEvidenceRows: 10_000,
  maximumPredictionLedgerEntries: 5_000,
  maximumArtifactBytes: 4 * 1024 * 1024,
  maximumPredictionLedgerBytes: 8 * 1024 * 1024,
  unmatchedPredictionRetentionDays: 45,
  minimumBlockedCandidateRefreshHours: 6,
  minimumBlockedCandidateAdditionalMatureExamples: 24,
  l2Candidates: [.001, .01, .1, 1] as readonly number[],
  thresholdCandidates: [.35, .40, .45, .50, .55, .60, .65] as readonly number[],
  trainingIterations: 320,
  learningRate: .05,
  maximumAbsoluteStandardScore: 8,
  coefficientPrecisionDigits: 10,
  metricPrecisionDigits: 6
} as const);

export type TradePathClassifierHeadName =
  | 'direction_opportunity'
  | 'adverse_entry_timing'
  | 'directional_grind';

type BinaryRow = {
  example: TradePathQualityTrainingExample;
  positive: boolean;
};

type Partition<T> = {
  discovery: T[];
  validation: T[];
  lockedHoldout: T[];
};

export type BinaryMetrics = {
  samples: number;
  positiveSamples: number;
  negativeSamples: number;
  independentDays: number;
  balancedAccuracy: number | null;
  sensitivity: number | null;
  specificity: number | null;
  precision: number | null;
  rocAuc: number | null;
  brierScore: number;
  logLoss: number;
  constantBaselineLogLoss: number;
  logLossSkill: number;
  predictedPositiveRate: number;
  observedPositiveRate: number;
  meanPredictedProbability: number;
};

export type SelectedClassifierFeature = {
  name: string;
  sourceIndex: number;
  discoveryMean: number;
  discoveryScale: number;
  discoveryStandardizedMeanDifference: number;
  coefficient: number;
};

type GateStatus = 'passed' | 'failed' | 'not_evaluated';

export type TradePathClassifierHead = {
  head: TradePathClassifierHeadName;
  positiveLabel: string;
  negativeLabel: string;
  conditioning: string;
  status: 'fitted_research_shadow' | 'blocked';
  split: {
    method: typeof TRADE_PATH_CLASSIFIER_POLICY.temporalSplit;
    discovery: SplitSummary;
    validation: SplitSummary;
    lockedHoldout: SplitSummary;
    dayOverlap: false;
    discoveryOnlyFeatureSelection: true;
    validationOnlyHyperparameterSelection: true;
    lockedHoldoutExcludedFromTrainingAndTuning: true;
  };
  model: null | {
    algorithm: 'deterministic_l2_logistic_regression_v1';
    selectedFeatures: SelectedClassifierFeature[];
    intercept: number;
    l2: number;
    threshold: number;
    discoveryPositivePrior: number;
    iterations: number;
    modelFingerprint: string;
    hyperparameterSelectionSource: 'chronological_validation' | 'conservative_default';
  };
  evaluation: {
    validation: BinaryMetrics | null;
    lockedHoldout: BinaryMetrics | null;
  };
  gates: {
    researchFit: { status: GateStatus; blockers: string[] };
    validationOos: { status: GateStatus; blockers: string[] };
    lockedOos: { status: GateStatus; blockers: string[] };
    prospectivePrequential: {
      status: GateStatus;
      blockers: string[];
      evidence: BinaryMetrics | null;
      modelFingerprintMatchedSamples: number;
      invalidOrMismatchedSamples: number;
      evidenceChecksum: string | null;
      evaluatedAt: string | null;
    };
  };
  promotionEligible: false;
  promotionBlockers: string[];
  executionAuthority: false;
};

type SplitSummary = {
  samples: number;
  positiveSamples: number;
  negativeSamples: number;
  independentDays: number;
  periodStart: string | null;
  periodEnd: string | null;
};

export type TradePathClassifierScope = {
  scopeKey: string;
  symbol: string;
  session: TradePathSession;
  direction: TradePathDirection;
  suppliedExamples: number;
  featureContract: {
    stateVersion: 'unified-market-v7';
    featureCount: 242;
    featureSetHash: string | null;
    homogeneous: boolean;
    immutableEntryStateOnly: true;
    outcomesExtremaPathAndExitFieldsExcluded: true;
  };
  heads: Record<TradePathClassifierHeadName, TradePathClassifierHead>;
  promotion: {
    eligible: false;
    lockedOosAllHeadsPassed: boolean;
    prospectivePrequentialAllHeadsPassed: boolean;
    manualPromotionRequired: true;
    blockers: string[];
  };
};

export type TradePathClassifierPrequentialEvidence = {
  contractVersion: typeof TRADE_PATH_CLASSIFIER_PREQUENTIAL_CONTRACT;
  predictionId: string;
  modelFingerprint: string;
  head: TradePathClassifierHeadName;
  symbol: string;
  session: TradePathSession;
  direction: TradePathDirection;
  decisionTimestamp: string;
  predictedAt: string;
  labelAvailableAt: string;
  probability: number;
  threshold: number;
  actualPositive: boolean;
};

export type TradePathClassifierShadowSnapshot = {
  contractVersion: typeof TRADE_PATH_CLASSIFIER_SHADOW_CONTRACT;
  generatedAt: string;
  stage: 'fitted_research_shadow' | 'blocked_research_shadow';
  sourceContracts: {
    experienceFeed: 'canary-experience-feed-v2';
    labels: 'trade-path-quality-training-dataset-v1';
    state: 'unified-market-v7';
  };
  authority: NoAuthority;
  causalContract: {
    modelInputs: 'immutable_unified_market_v7_242_entry_vector_only';
    targets: 'mature_trade_path_quality_labels_only';
    scope: 'exact_symbol_session_executed_direction';
    partitionClock: 'decision_day';
    discoveryBeforeValidationBeforeLocked: true;
    lockedHoldoutNeverUsedForTrainingFeatureSelectionOrTuning: true;
    aggregateMfeMaeNeverUsedToInferEventOrder: true;
    postTradeValuesAbsentFromModelInputsAndArtifacts: true;
    prospectiveEvidenceRequiresPredictionBeforeLabelAvailability: true;
  };
  policy: typeof TRADE_PATH_CLASSIFIER_POLICY;
  lifecycle: {
    candidateId: string;
    modelFrozenAt: string;
    fitDatasetChecksum: string;
    refitPolicy: 'explicit_versioned_candidate_only';
    implicitRefitAllowed: false;
    implicitArtifactReplacementAllowed: false;
    blockedNoModelRefreshPolicy:
      'bounded_new_version_when_unissued_and_fit_gate_crossed_v1';
    prospectiveEvidenceUpdatesMayNotChangeModelFingerprints: true;
  };
  summary: {
    suppliedRows: number;
    matureValidatedExamples: number;
    excludedRows: number;
    totalScopes: number;
    retainedScopes: number;
    truncatedScopes: number;
    fittedHeads: number;
    validationPassedHeads: number;
    lockedPassedHeads: number;
    prospectivePassedHeads: number;
    promotionEligibleScopes: 0;
  };
  labelExclusionReasonCounts: Record<string, number>;
  scopes: TradePathClassifierScope[];
};

type NoAuthority = {
  researchOnly: true;
  shadowOnly: true;
  executionAllowed: false;
  orderAuthority: false;
  riskAuthority: false;
  directionAuthority: false;
  exitAuthority: false;
  automaticPromotionAllowed: false;
  automaticWeightMutation: false;
  demoTradeReductionAllowed: false;
};

export type BuildTradePathClassifierOptions = {
  generatedAt?: string;
};

export type TradePathClassifierDecisionInput = {
  symbol: string;
  direction: TradePathDirection;
  decisionKey?: string;
  stateVersion: 'unified-market-v7';
  featureCount: 242;
  featureNames: readonly string[];
  features: readonly number[];
  stateTimestamp: string;
  decisionTimestamp: string;
};

export type TradePathClassifierInference = {
  contractVersion: typeof TRADE_PATH_CLASSIFIER_INFERENCE_CONTRACT;
  generatedAt: string;
  artifactGeneratedAt: string;
  symbol: string;
  session: TradePathSession | null;
  direction: TradePathDirection | null;
  decisionTimestamp: string;
  featureVectorHash: string | null;
  status: 'scored' | 'blocked';
  blocker: string | null;
  predictions: Record<TradePathClassifierHeadName, null | {
    probability: number;
    threshold: number;
    predictedPositive: boolean;
    modelFingerprint: string;
    validationStatus: GateStatus;
    lockedOosStatus: GateStatus;
    prospectivePrequentialStatus: GateStatus;
    predictionId: string;
  }>;
  recommendation: 'observe_only';
  authority: NoAuthority;
};

type LedgerHeadPrediction = {
  probability: number;
  threshold: number;
  modelFingerprint: string;
  predictionId: string;
};

export type TradePathClassifierPredictionLedgerEntry = {
  entryId: string;
  candidateId: string;
  artifactGeneratedAt: string;
  symbol: string;
  session: TradePathSession;
  direction: TradePathDirection;
  stateTimestamp: string;
  decisionTimestamp: string;
  predictedAt: string;
  featureVectorHash: string;
  decisionKeyHash: string | null;
  predictions: Record<TradePathClassifierHeadName, LedgerHeadPrediction | null>;
  maturity: 'pending' | 'mature_joined';
  labelAvailableAt: string | null;
  joinedAt: string | null;
  actual: Record<TradePathClassifierHeadName, boolean | null> | null;
};

export type TradePathClassifierPredictionLedger = {
  contractVersion: typeof TRADE_PATH_CLASSIFIER_LEDGER_CONTRACT;
  createdAt: string;
  updatedAt: string;
  authority: NoAuthority;
  retention: {
    maximumEntries: typeof TRADE_PATH_CLASSIFIER_POLICY.maximumPredictionLedgerEntries;
    unmatchedRetentionDays: typeof TRADE_PATH_CLASSIFIER_POLICY.unmatchedPredictionRetentionDays;
    rawFeatureVectorsPersisted: false;
    outcomesOrExitValuesPersisted: false;
    matureClassLabelsOnly: true;
    atomicRewrite: true;
  };
  entries: TradePathClassifierPredictionLedgerEntry[];
};

export type RecordTradePathClassifierDecisionResult = {
  status: 'recorded' | 'unchanged' | 'skipped';
  reason: string;
  entryId: string | null;
  artifactCandidateId: string | null;
  ledgerEntries: number | null;
  executionAuthority: false;
};

export type TradePathClassifierSuiteResult = {
  artifact: TradePathClassifierShadowSnapshot;
  artifactLifecycle:
    | 'created_frozen_candidate'
    | 'reused_frozen_candidate'
    | 'refreshed_unissued_blocked_candidate';
  modelFingerprintsChanged: false;
  joinedPredictions: number;
  pendingPredictions: number;
  matureEvidenceRows: number;
  ledgerEntries: number;
  executionAuthority: false;
};

const PROJECT_ROOT = path.resolve(__dirname, '../../..');
const FEATURE_COUNT = 242;
const STATE_VERSION = 'unified-market-v7';
const FORBIDDEN_FEATURE_NAME = /(^|[_.:-])(mfe|mae|realized_pnl|realized_r|r_multiple|exit_price|closed_at|bars_held|outcome_label|path_telemetry)([_.:-]|$)/i;
const EPSILON = 1e-12;

const noAuthority = (): NoAuthority => ({
  researchOnly: true,
  shadowOnly: true,
  executionAllowed: false,
  orderAuthority: false,
  riskAuthority: false,
  directionAuthority: false,
  exitAuthority: false,
  automaticPromotionAllowed: false,
  automaticWeightMutation: false,
  demoTradeReductionAllowed: false
});

const finite = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value);
const rounded = (
  value: number,
  digits: number = TRADE_PATH_CLASSIFIER_POLICY.metricPrecisionDigits
): number =>
  Number(value.toFixed(digits));
const timestamp = (value: unknown): number => {
  const parsed = Date.parse(String(value ?? ''));
  return Number.isFinite(parsed) ? parsed : Number.NaN;
};
const clamp = (value: number, minimum: number, maximum: number): number =>
  Math.max(minimum, Math.min(maximum, value));
const sigmoid = (value: number): number => {
  if (value >= 0) {
    const inverse = Math.exp(-Math.min(value, 40));
    return 1 / (1 + inverse);
  }
  const exponent = Math.exp(Math.max(value, -40));
  return exponent / (1 + exponent);
};
const hash = (value: unknown): string => createHash('sha256')
  .update(JSON.stringify(value))
  .digest('hex');
const compareTrainingExamples = (
  left: TradePathQualityTrainingExample,
  right: TradePathQualityTrainingExample
): number => left.symbol.localeCompare(right.symbol)
  || left.session.localeCompare(right.session)
  || left.direction.localeCompare(right.direction)
  || left.decisionTimestamp.localeCompare(right.decisionTimestamp)
  || left.featureVectorHash.localeCompare(right.featureVectorHash);

function temporalPartition<T extends { example: TradePathQualityTrainingExample }>(
  rows: T[]
): Partition<T> {
  const days = [...new Set(rows.map((row) => row.example.decisionDay))].sort();
  const discoveryEnd = Math.floor(days.length * .60);
  const validationEnd = Math.floor(days.length * .80);
  const discoveryDays = new Set(days.slice(0, discoveryEnd));
  const validationDays = new Set(days.slice(discoveryEnd, validationEnd));
  const lockedDays = new Set(days.slice(validationEnd));
  return {
    discovery: rows.filter((row) => discoveryDays.has(row.example.decisionDay)),
    validation: rows.filter((row) => validationDays.has(row.example.decisionDay)),
    lockedHoldout: rows.filter((row) => lockedDays.has(row.example.decisionDay))
  };
}

function splitSummary(rows: BinaryRow[]): SplitSummary {
  const ordered = [...rows].sort((left, right) =>
    left.example.decisionTimestamp.localeCompare(right.example.decisionTimestamp)
  );
  const positiveSamples = ordered.filter((row) => row.positive).length;
  return {
    samples: ordered.length,
    positiveSamples,
    negativeSamples: ordered.length - positiveSamples,
    independentDays: new Set(ordered.map((row) => row.example.decisionDay)).size,
    periodStart: ordered[0]?.example.decisionTimestamp ?? null,
    periodEnd: ordered.at(-1)?.example.decisionTimestamp ?? null
  };
}

function targetsForHead(
  examples: TradePathQualityTrainingExample[],
  head: TradePathClassifierHeadName
): BinaryRow[] {
  if (head === 'direction_opportunity') {
    return examples.flatMap((example): BinaryRow[] =>
      example.directionQuality === 'direction_opportunity'
        ? [{ example, positive: true }]
        : example.directionQuality === 'direction_failure'
          ? [{ example, positive: false }]
          : []
    );
  }
  if (head === 'adverse_entry_timing') {
    return examples.flatMap((example): BinaryRow[] =>
      example.directionQuality !== 'direction_opportunity'
        ? []
        : example.entryTiming === 'adverse_before_recovery'
          ? [{ example, positive: true }]
          : example.entryTiming === 'clean_entry_path'
            ? [{ example, positive: false }]
            : []
    );
  }
  return examples.flatMap((example): BinaryRow[] =>
    example.directionQuality !== 'direction_opportunity'
      ? []
      : example.holdingFriction === 'directionally_valid_grind'
        ? [{ example, positive: true }]
        : example.holdingFriction === 'productive_slow_path'
          || example.holdingFriction === 'efficient_or_normal_path'
          ? [{ example, positive: false }]
          : []
  );
}

function headLabels(head: TradePathClassifierHeadName): {
  positiveLabel: string;
  negativeLabel: string;
  conditioning: string;
} {
  if (head === 'direction_opportunity') {
    return {
      positiveLabel: 'direction_opportunity',
      negativeLabel: 'direction_failure',
      conditioning: 'direction_inconclusive_excluded'
    };
  }
  if (head === 'adverse_entry_timing') {
    return {
      positiveLabel: 'adverse_before_recovery',
      negativeLabel: 'clean_entry_path',
      conditioning: 'direction_opportunity_only;_mixed_entry_path_excluded;_ordered_path_label_required'
    };
  }
  return {
    positiveLabel: 'directionally_valid_grind',
    negativeLabel: 'non_grind_directional_path',
    conditioning: 'direction_opportunity_only;_path_friction_label_required'
  };
}

function mean(values: number[]): number {
  return values.reduce((total, value) => total + value, 0) / values.length;
}

function sampleStandardDeviation(values: number[], average: number): number {
  if (values.length < 2) return 0;
  return Math.sqrt(values.reduce(
    (total, value) => total + ((value - average) ** 2), 0
  ) / (values.length - 1));
}

type FeatureSelection = {
  name: string;
  sourceIndex: number;
  mean: number;
  scale: number;
  standardizedMeanDifference: number;
};

function selectDiscoveryFeatures(rows: BinaryRow[]): FeatureSelection[] {
  if (!rows.length) return [];
  const featureNames = rows[0]!.example.featureNames;
  const positive = rows.filter((row) => row.positive);
  const negative = rows.filter((row) => !row.positive);
  if (!positive.length || !negative.length) return [];
  return featureNames.map((name, sourceIndex): FeatureSelection | null => {
    const allValues = rows.map((row) => row.example.features[sourceIndex]!);
    const average = mean(allValues);
    const scale = sampleStandardDeviation(allValues, average);
    if (!finite(scale) || scale <= EPSILON) return null;
    const positiveValues = positive.map((row) => row.example.features[sourceIndex]!);
    const negativeValues = negative.map((row) => row.example.features[sourceIndex]!);
    const positiveMean = mean(positiveValues);
    const negativeMean = mean(negativeValues);
    const positiveScale = sampleStandardDeviation(positiveValues, positiveMean);
    const negativeScale = sampleStandardDeviation(negativeValues, negativeMean);
    const pooledVariance = (
      ((positiveValues.length - 1) * (positiveScale ** 2))
      + ((negativeValues.length - 1) * (negativeScale ** 2))
    ) / Math.max(1, positiveValues.length + negativeValues.length - 2);
    const pooledScale = Math.sqrt(Math.max(0, pooledVariance));
    const effectScale = pooledScale > EPSILON ? pooledScale : scale;
    const standardizedMeanDifference = clamp(
      (positiveMean - negativeMean) / effectScale, -10, 10
    );
    return { name, sourceIndex, mean: average, scale, standardizedMeanDifference };
  }).filter((feature): feature is FeatureSelection => feature !== null)
    .sort((left, right) =>
      Math.abs(right.standardizedMeanDifference)
        - Math.abs(left.standardizedMeanDifference)
      || left.name.localeCompare(right.name)
      || left.sourceIndex - right.sourceIndex
    ).slice(0, TRADE_PATH_CLASSIFIER_POLICY.maximumSelectedFeaturesPerHead);
}

type LogisticModel = {
  intercept: number;
  coefficients: number[];
  l2: number;
  threshold: number;
  discoveryPositivePrior: number;
};

function standardizedVector(
  row: BinaryRow,
  features: FeatureSelection[]
): number[] {
  return features.map((feature) => clamp(
    (row.example.features[feature.sourceIndex]! - feature.mean) / feature.scale,
    -TRADE_PATH_CLASSIFIER_POLICY.maximumAbsoluteStandardScore,
    TRADE_PATH_CLASSIFIER_POLICY.maximumAbsoluteStandardScore
  ));
}

function trainLogistic(
  rows: BinaryRow[],
  features: FeatureSelection[],
  l2: number
): LogisticModel {
  const positivePrior = clamp(
    rows.filter((row) => row.positive).length / rows.length,
    .001,
    .999
  );
  let intercept = Math.log(positivePrior / (1 - positivePrior));
  const coefficients = Array.from({ length: features.length }, () => 0);
  const vectors = rows.map((row) => standardizedVector(row, features));
  for (let iteration = 0; iteration < TRADE_PATH_CLASSIFIER_POLICY.trainingIterations; iteration += 1) {
    let interceptGradient = 0;
    const gradients = Array.from({ length: features.length }, () => 0);
    rows.forEach((row, rowIndex) => {
      const vector = vectors[rowIndex]!;
      const linear = coefficients.reduce(
        (total, coefficient, index) => total + coefficient * vector[index]!,
        intercept
      );
      const error = sigmoid(linear) - (row.positive ? 1 : 0);
      interceptGradient += error;
      gradients.forEach((_, index) => {
        gradients[index] = gradients[index]! + error * vector[index]!;
      });
    });
    const learningRate = TRADE_PATH_CLASSIFIER_POLICY.learningRate
      / Math.sqrt(1 + iteration / 40);
    intercept -= learningRate * (interceptGradient / rows.length);
    coefficients.forEach((coefficient, index) => {
      const gradient = gradients[index]! / rows.length + l2 * coefficient;
      coefficients[index] = coefficient - learningRate * gradient;
    });
  }
  return {
    intercept,
    coefficients,
    l2,
    threshold: .5,
    discoveryPositivePrior: positivePrior
  };
}

function probability(
  model: LogisticModel,
  features: FeatureSelection[],
  row: BinaryRow
): number {
  const vector = standardizedVector(row, features);
  return sigmoid(model.coefficients.reduce(
    (total, coefficient, index) => total + coefficient * vector[index]!,
    model.intercept
  ));
}

function rocAuc(values: Array<{ probability: number; positive: boolean }>): number | null {
  const positiveCount = values.filter((value) => value.positive).length;
  const negativeCount = values.length - positiveCount;
  if (!positiveCount || !negativeCount) return null;
  const ordered = [...values].sort((left, right) =>
    left.probability - right.probability
  );
  let positiveRankSum = 0;
  let index = 0;
  while (index < ordered.length) {
    let end = index + 1;
    while (
      end < ordered.length
      && Math.abs(ordered[end]!.probability - ordered[index]!.probability) <= 1e-12
    ) end += 1;
    const averageRank = ((index + 1) + end) / 2;
    for (let cursor = index; cursor < end; cursor += 1) {
      if (ordered[cursor]!.positive) positiveRankSum += averageRank;
    }
    index = end;
  }
  return (
    positiveRankSum - (positiveCount * (positiveCount + 1)) / 2
  ) / (positiveCount * negativeCount);
}

function evaluate(
  rows: BinaryRow[],
  features: FeatureSelection[],
  model: LogisticModel
): BinaryMetrics | null {
  if (!rows.length) return null;
  const values = rows.map((row) => ({
    probability: clamp(probability(model, features, row), 1e-9, 1 - 1e-9),
    positive: row.positive,
    day: row.example.decisionDay
  }));
  let truePositive = 0;
  let falsePositive = 0;
  let trueNegative = 0;
  let falseNegative = 0;
  let brier = 0;
  let logLoss = 0;
  for (const value of values) {
    const predictedPositive = value.probability >= model.threshold;
    if (value.positive && predictedPositive) truePositive += 1;
    else if (value.positive) falseNegative += 1;
    else if (predictedPositive) falsePositive += 1;
    else trueNegative += 1;
    const actual = value.positive ? 1 : 0;
    brier += (value.probability - actual) ** 2;
    logLoss -= actual * Math.log(value.probability)
      + (1 - actual) * Math.log(1 - value.probability);
  }
  const positives = truePositive + falseNegative;
  const negatives = trueNegative + falsePositive;
  const sensitivity = positives ? truePositive / positives : null;
  const specificity = negatives ? trueNegative / negatives : null;
  const precision = truePositive + falsePositive
    ? truePositive / (truePositive + falsePositive)
    : null;
  const baseline = clamp(model.discoveryPositivePrior, 1e-9, 1 - 1e-9);
  const constantBaselineLogLoss = -values.reduce((total, value) => {
    const actual = value.positive ? 1 : 0;
    return total + actual * Math.log(baseline)
      + (1 - actual) * Math.log(1 - baseline);
  }, 0) / values.length;
  const averageLogLoss = logLoss / values.length;
  return {
    samples: values.length,
    positiveSamples: positives,
    negativeSamples: negatives,
    independentDays: new Set(values.map((value) => value.day)).size,
    balancedAccuracy: sensitivity === null || specificity === null
      ? null
      : rounded((sensitivity + specificity) / 2),
    sensitivity: sensitivity === null ? null : rounded(sensitivity),
    specificity: specificity === null ? null : rounded(specificity),
    precision: precision === null ? null : rounded(precision),
    rocAuc: (() => {
      const value = rocAuc(values);
      return value === null ? null : rounded(value);
    })(),
    brierScore: rounded(brier / values.length),
    logLoss: rounded(averageLogLoss),
    constantBaselineLogLoss: rounded(constantBaselineLogLoss),
    logLossSkill: rounded(constantBaselineLogLoss - averageLogLoss),
    predictedPositiveRate: rounded(
      values.filter((value) => value.probability >= model.threshold).length / values.length
    ),
    observedPositiveRate: rounded(positives / values.length),
    meanPredictedProbability: rounded(
      values.reduce((total, value) => total + value.probability, 0) / values.length
    )
  };
}

function structuralBlockers(
  summary: SplitSummary,
  partition: 'discovery' | 'validation' | 'locked'
): string[] {
  const blockers: string[] = [];
  const minimumSamples = partition === 'discovery'
    ? TRADE_PATH_CLASSIFIER_POLICY.minimumDiscoverySamplesForFit
    : partition === 'validation'
      ? TRADE_PATH_CLASSIFIER_POLICY.minimumValidationSamplesForGate
      : TRADE_PATH_CLASSIFIER_POLICY.minimumLockedSamplesForGate;
  const minimumDays = partition === 'discovery'
    ? TRADE_PATH_CLASSIFIER_POLICY.minimumDiscoveryIndependentDaysForFit
    : partition === 'validation'
      ? TRADE_PATH_CLASSIFIER_POLICY.minimumValidationIndependentDaysForGate
      : TRADE_PATH_CLASSIFIER_POLICY.minimumLockedIndependentDaysForGate;
  const minimumClass = partition === 'discovery'
    ? TRADE_PATH_CLASSIFIER_POLICY.minimumDiscoveryClassSamplesForFit
    : partition === 'validation'
      ? TRADE_PATH_CLASSIFIER_POLICY.minimumValidationClassSamplesForGate
      : TRADE_PATH_CLASSIFIER_POLICY.minimumLockedClassSamplesForGate;
  const prefix = partition.toUpperCase();
  if (summary.samples < minimumSamples) blockers.push(`${prefix}_MINIMUM_SAMPLES_NOT_MET`);
  if (summary.independentDays < minimumDays) {
    blockers.push(`${prefix}_MINIMUM_INDEPENDENT_DAYS_NOT_MET`);
  }
  if (
    summary.positiveSamples < minimumClass
    || summary.negativeSamples < minimumClass
  ) blockers.push(`${prefix}_MINIMUM_CLASS_SAMPLES_NOT_MET`);
  return blockers;
}

function validationPerformanceBlockers(metrics: BinaryMetrics | null): string[] {
  if (!metrics) return ['VALIDATION_METRICS_UNAVAILABLE'];
  const blockers: string[] = [];
  if (
    metrics.balancedAccuracy === null
    || metrics.balancedAccuracy
      < TRADE_PATH_CLASSIFIER_POLICY.minimumValidationBalancedAccuracy
  ) blockers.push('VALIDATION_BALANCED_ACCURACY_GATE_NOT_MET');
  if (
    metrics.rocAuc === null
    || metrics.rocAuc < TRADE_PATH_CLASSIFIER_POLICY.minimumValidationRocAuc
  ) blockers.push('VALIDATION_ROC_AUC_GATE_NOT_MET');
  return blockers;
}

function lockedPerformanceBlockers(metrics: BinaryMetrics | null): string[] {
  if (!metrics) return ['LOCKED_METRICS_UNAVAILABLE'];
  const blockers: string[] = [];
  if (
    metrics.balancedAccuracy === null
    || metrics.balancedAccuracy < TRADE_PATH_CLASSIFIER_POLICY.minimumLockedBalancedAccuracy
  ) blockers.push('LOCKED_BALANCED_ACCURACY_GATE_NOT_MET');
  if (
    metrics.rocAuc === null
    || metrics.rocAuc < TRADE_PATH_CLASSIFIER_POLICY.minimumLockedRocAuc
  ) blockers.push('LOCKED_ROC_AUC_GATE_NOT_MET');
  if (metrics.logLossSkill < TRADE_PATH_CLASSIFIER_POLICY.minimumLockedLogLossSkill) {
    blockers.push('LOCKED_LOG_LOSS_SKILL_GATE_NOT_MET');
  }
  return blockers;
}

function gateStatus(blockers: string[], evaluated: boolean): GateStatus {
  if (!evaluated) return 'not_evaluated';
  return blockers.length ? 'failed' : 'passed';
}

function metricsFromPrequentialEvidence(
  evidence: TradePathClassifierPrequentialEvidence[],
  discoveryPositivePrior: number
): BinaryMetrics | null {
  if (!evidence.length) return null;
  let truePositive = 0;
  let falsePositive = 0;
  let trueNegative = 0;
  let falseNegative = 0;
  let brier = 0;
  let logLoss = 0;
  const aucValues: Array<{ probability: number; positive: boolean }> = [];
  for (const item of evidence) {
    const itemProbability = clamp(item.probability, 1e-9, 1 - 1e-9);
    const predictedPositive = itemProbability >= item.threshold;
    if (item.actualPositive && predictedPositive) truePositive += 1;
    else if (item.actualPositive) falseNegative += 1;
    else if (predictedPositive) falsePositive += 1;
    else trueNegative += 1;
    const actual = item.actualPositive ? 1 : 0;
    brier += (itemProbability - actual) ** 2;
    logLoss -= actual * Math.log(itemProbability)
      + (1 - actual) * Math.log(1 - itemProbability);
    aucValues.push({ probability: itemProbability, positive: item.actualPositive });
  }
  const positives = truePositive + falseNegative;
  const negatives = trueNegative + falsePositive;
  const sensitivity = positives ? truePositive / positives : null;
  const specificity = negatives ? trueNegative / negatives : null;
  const precision = truePositive + falsePositive
    ? truePositive / (truePositive + falsePositive)
    : null;
  const baseline = clamp(discoveryPositivePrior, 1e-9, 1 - 1e-9);
  const baselineLogLoss = -evidence.reduce((total, item) => {
    const actual = item.actualPositive ? 1 : 0;
    return total + actual * Math.log(baseline)
      + (1 - actual) * Math.log(1 - baseline);
  }, 0) / evidence.length;
  const averageLogLoss = logLoss / evidence.length;
  const auc = rocAuc(aucValues);
  return {
    samples: evidence.length,
    positiveSamples: positives,
    negativeSamples: negatives,
    independentDays: new Set(evidence.map((item) =>
      item.decisionTimestamp.slice(0, 10)
    )).size,
    balancedAccuracy: sensitivity === null || specificity === null
      ? null : rounded((sensitivity + specificity) / 2),
    sensitivity: sensitivity === null ? null : rounded(sensitivity),
    specificity: specificity === null ? null : rounded(specificity),
    precision: precision === null ? null : rounded(precision),
    rocAuc: auc === null ? null : rounded(auc),
    brierScore: rounded(brier / evidence.length),
    logLoss: rounded(averageLogLoss),
    constantBaselineLogLoss: rounded(baselineLogLoss),
    logLossSkill: rounded(baselineLogLoss - averageLogLoss),
    predictedPositiveRate: rounded(evidence.filter((item) =>
      item.probability >= item.threshold
    ).length / evidence.length),
    observedPositiveRate: rounded(positives / evidence.length),
    meanPredictedProbability: rounded(evidence.reduce(
      (total, item) => total + item.probability, 0
    ) / evidence.length)
  };
}

function prospectivePerformanceBlockers(metrics: BinaryMetrics | null): string[] {
  if (!metrics) return ['PROSPECTIVE_PREQUENTIAL_EVIDENCE_REQUIRED'];
  const blockers: string[] = [];
  if (metrics.samples < TRADE_PATH_CLASSIFIER_POLICY.minimumProspectiveSamplesForGate) {
    blockers.push('PROSPECTIVE_MINIMUM_SAMPLES_NOT_MET');
  }
  if (
    metrics.independentDays
      < TRADE_PATH_CLASSIFIER_POLICY.minimumProspectiveIndependentDaysForGate
  ) blockers.push('PROSPECTIVE_MINIMUM_INDEPENDENT_DAYS_NOT_MET');
  if (
    metrics.positiveSamples
      < TRADE_PATH_CLASSIFIER_POLICY.minimumProspectiveClassSamplesForGate
    || metrics.negativeSamples
      < TRADE_PATH_CLASSIFIER_POLICY.minimumProspectiveClassSamplesForGate
  ) blockers.push('PROSPECTIVE_MINIMUM_CLASS_SAMPLES_NOT_MET');
  if (
    metrics.balancedAccuracy === null
    || metrics.balancedAccuracy
      < TRADE_PATH_CLASSIFIER_POLICY.minimumProspectiveBalancedAccuracy
  ) blockers.push('PROSPECTIVE_BALANCED_ACCURACY_GATE_NOT_MET');
  if (
    metrics.rocAuc === null
    || metrics.rocAuc < TRADE_PATH_CLASSIFIER_POLICY.minimumProspectiveRocAuc
  ) blockers.push('PROSPECTIVE_ROC_AUC_GATE_NOT_MET');
  if (
    metrics.logLossSkill
      < TRADE_PATH_CLASSIFIER_POLICY.minimumProspectiveLogLossSkill
  ) blockers.push('PROSPECTIVE_LOG_LOSS_SKILL_GATE_NOT_MET');
  return blockers;
}

function normalizedProspectiveEvidence(
  values: readonly unknown[],
  scopeKey: string,
  head: TradePathClassifierHeadName,
  model: NonNullable<TradePathClassifierHead['model']>,
  artifactGeneratedAt: number,
  generatedAt: number
): { accepted: TradePathClassifierPrequentialEvidence[]; invalid: number } {
  const [symbol, session, direction] = scopeKey.split(':') as [
    string, TradePathSession, TradePathDirection
  ];
  const accepted: TradePathClassifierPrequentialEvidence[] = [];
  const seen = new Set<string>();
  let invalid = 0;
  for (const value of values) {
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      continue;
    }
    const item = value as Record<string, unknown>;
    if (
      item.head !== head
      || item.symbol !== symbol
      || item.session !== session
      || item.direction !== direction
    ) continue;
    const decisionAt = timestamp(item.decisionTimestamp);
    const predictedAt = timestamp(item.predictedAt);
    const labelAvailableAt = timestamp(item.labelAvailableAt);
    const predictionId = typeof item.predictionId === 'string'
      ? item.predictionId.trim() : '';
    if (
      item.contractVersion !== TRADE_PATH_CLASSIFIER_PREQUENTIAL_CONTRACT
      || item.modelFingerprint !== model.modelFingerprint
      || item.head !== head
      || item.symbol !== symbol
      || item.session !== session
      || item.direction !== direction
      || !predictionId || seen.has(predictionId)
      || !finite(item.probability) || item.probability < 0 || item.probability > 1
      || !finite(item.threshold)
      || Math.abs(item.threshold - model.threshold) > 1e-9
      || typeof item.actualPositive !== 'boolean'
      || !Number.isFinite(decisionAt)
      || !Number.isFinite(predictedAt)
      || !Number.isFinite(labelAvailableAt)
      || decisionAt < artifactGeneratedAt
      || predictedAt < decisionAt
      || predictedAt >= labelAvailableAt
      || labelAvailableAt > generatedAt
    ) {
      invalid += 1;
      continue;
    }
    seen.add(predictionId);
    accepted.push({
      contractVersion: TRADE_PATH_CLASSIFIER_PREQUENTIAL_CONTRACT,
      predictionId,
      modelFingerprint: model.modelFingerprint,
      head,
      symbol,
      session,
      direction,
      decisionTimestamp: new Date(decisionAt).toISOString(),
      predictedAt: new Date(predictedAt).toISOString(),
      labelAvailableAt: new Date(labelAvailableAt).toISOString(),
      probability: item.probability,
      threshold: item.threshold,
      actualPositive: item.actualPositive
    });
  }
  return { accepted, invalid };
}

function fitHead(
  scopeKey: string,
  examples: TradePathQualityTrainingExample[],
  head: TradePathClassifierHeadName,
  featureSetHomogeneous: boolean,
  featureSetHash: string | null
): TradePathClassifierHead {
  const labels = headLabels(head);
  const targets = targetsForHead(examples, head).sort((left, right) =>
    compareTrainingExamples(left.example, right.example)
  );
  const partition = temporalPartition(targets);
  const discovery = splitSummary(partition.discovery);
  const validation = splitSummary(partition.validation);
  const locked = splitSummary(partition.lockedHoldout);
  const discoveryBlockers = structuralBlockers(discovery, 'discovery');
  if (!featureSetHomogeneous || !featureSetHash) {
    discoveryBlockers.push('MIXED_FEATURE_SET_IN_SCOPE');
  }
  const selected = discoveryBlockers.length
    ? [] : selectDiscoveryFeatures(partition.discovery);
  if (!selected.length) discoveryBlockers.push('NO_NONCONSTANT_DISCOVERY_FEATURES');

  const validationStructuralBlockers = structuralBlockers(validation, 'validation');
  const lockedStructuralBlockers = structuralBlockers(locked, 'locked');
  let selectedModel: LogisticModel | null = null;
  let hyperparameterSelectionSource:
    'chronological_validation' | 'conservative_default' = 'conservative_default';
  if (!discoveryBlockers.length) {
    if (!validationStructuralBlockers.length) {
      const candidates = TRADE_PATH_CLASSIFIER_POLICY.l2Candidates.flatMap((l2) => {
        const base = trainLogistic(partition.discovery, selected, l2);
        return TRADE_PATH_CLASSIFIER_POLICY.thresholdCandidates.map((threshold) => {
          const model = { ...base, threshold };
          return { model, metrics: evaluate(partition.validation, selected, model)! };
        });
      }).sort((left, right) =>
        left.metrics.logLoss - right.metrics.logLoss
        || (right.metrics.balancedAccuracy ?? -1) - (left.metrics.balancedAccuracy ?? -1)
        || (right.metrics.rocAuc ?? -1) - (left.metrics.rocAuc ?? -1)
        || Math.abs(left.model.threshold - .5) - Math.abs(right.model.threshold - .5)
        || left.model.l2 - right.model.l2
      );
      selectedModel = candidates[0]!.model;
      hyperparameterSelectionSource = 'chronological_validation';
    } else {
      selectedModel = trainLogistic(partition.discovery, selected, .1);
    }
  }

  const validationMetrics = selectedModel
    ? evaluate(partition.validation, selected, selectedModel) : null;
  const validationPerformance = validationStructuralBlockers.length
    ? [] : validationPerformanceBlockers(validationMetrics);
  const validationBlockers = [
    ...validationStructuralBlockers,
    ...validationPerformance,
    ...(selectedModel === null && validationStructuralBlockers.length === 0
      ? ['VALIDATION_REQUIRES_FITTED_DISCOVERY_MODEL'] : [])
  ];
  const lockedEvaluated = selectedModel !== null
    && validationStructuralBlockers.length === 0
    && lockedStructuralBlockers.length === 0;
  const lockedMetrics = lockedEvaluated
    ? evaluate(partition.lockedHoldout, selected, selectedModel!) : null;
  const lockedBlockers = [
    ...lockedStructuralBlockers,
    ...(lockedEvaluated ? lockedPerformanceBlockers(lockedMetrics) : []),
    ...(!lockedEvaluated && lockedStructuralBlockers.length === 0
      ? ['LOCKED_EVALUATION_REQUIRES_FROZEN_VALIDATION_SELECTED_MODEL'] : [])
  ];

  let artifactModel: TradePathClassifierHead['model'] = null;
  if (selectedModel) {
    const selectedFeatures = selected.map((feature, index) => ({
      name: feature.name,
      sourceIndex: feature.sourceIndex,
      discoveryMean: rounded(
        feature.mean, TRADE_PATH_CLASSIFIER_POLICY.coefficientPrecisionDigits
      ),
      discoveryScale: rounded(
        feature.scale, TRADE_PATH_CLASSIFIER_POLICY.coefficientPrecisionDigits
      ),
      discoveryStandardizedMeanDifference: rounded(
        feature.standardizedMeanDifference
      ),
      coefficient: rounded(
        selectedModel!.coefficients[index]!,
        TRADE_PATH_CLASSIFIER_POLICY.coefficientPrecisionDigits
      )
    }));
    const modelCore = {
      algorithm: 'deterministic_l2_logistic_regression_v1' as const,
      selectedFeatures,
      intercept: rounded(
        selectedModel.intercept,
        TRADE_PATH_CLASSIFIER_POLICY.coefficientPrecisionDigits
      ),
      l2: selectedModel.l2,
      threshold: selectedModel.threshold,
      discoveryPositivePrior: rounded(selectedModel.discoveryPositivePrior, 10),
      iterations: TRADE_PATH_CLASSIFIER_POLICY.trainingIterations,
      hyperparameterSelectionSource
    };
    artifactModel = {
      ...modelCore,
      modelFingerprint: hash({
        contractVersion: TRADE_PATH_CLASSIFIER_SHADOW_CONTRACT,
        scopeKey,
        head,
        featureSetHash,
        ...modelCore
      })
    };
  }

  const researchFitStatus = gateStatus(discoveryBlockers, true);
  const validationEvaluated = selectedModel !== null
    && validationStructuralBlockers.length === 0;
  const validationStatus = gateStatus(validationBlockers, validationEvaluated);
  const lockedStatus = gateStatus(lockedBlockers, lockedEvaluated);
  const promotionBlockers = [
    ...discoveryBlockers,
    ...validationBlockers,
    ...lockedBlockers,
    'PROSPECTIVE_PREQUENTIAL_EVIDENCE_REQUIRED',
    'MANUAL_REVIEW_AND_EXPLICIT_PROMOTION_PATH_REQUIRED'
  ].filter((value, index, values) => values.indexOf(value) === index);
  return {
    head,
    ...labels,
    status: artifactModel ? 'fitted_research_shadow' : 'blocked',
    split: {
      method: TRADE_PATH_CLASSIFIER_POLICY.temporalSplit,
      discovery,
      validation,
      lockedHoldout: locked,
      dayOverlap: false,
      discoveryOnlyFeatureSelection: true,
      validationOnlyHyperparameterSelection: true,
      lockedHoldoutExcludedFromTrainingAndTuning: true
    },
    model: artifactModel,
    evaluation: {
      validation: validationMetrics,
      lockedHoldout: lockedMetrics
    },
    gates: {
      researchFit: { status: researchFitStatus, blockers: discoveryBlockers },
      validationOos: { status: validationStatus, blockers: validationBlockers },
      lockedOos: { status: lockedStatus, blockers: lockedBlockers },
      prospectivePrequential: {
        status: 'not_evaluated',
        blockers: ['PROSPECTIVE_PREQUENTIAL_EVIDENCE_REQUIRED'],
        evidence: null,
        modelFingerprintMatchedSamples: 0,
        invalidOrMismatchedSamples: 0,
        evidenceChecksum: null,
        evaluatedAt: null
      }
    },
    promotionEligible: false,
    promotionBlockers,
    executionAuthority: false
  };
}

function buildScope(examples: TradePathQualityTrainingExample[]): TradePathClassifierScope {
  const ordered = [...examples].sort((left, right) =>
    compareTrainingExamples(left, right)
  );
  const symbol = ordered[0]!.symbol;
  const session = ordered[0]!.session;
  const direction = ordered[0]!.direction;
  const scopeKey = `${symbol}:${session}:${direction}`;
  const hashes = [...new Set(ordered.map((row) => row.featureSetHash))];
  const homogeneous = hashes.length === 1;
  const featureSetHash = homogeneous ? hashes[0]! : null;
  const heads = Object.fromEntries(([
    'direction_opportunity', 'adverse_entry_timing', 'directional_grind'
  ] as const).map((head) => [
    head,
    fitHead(scopeKey, ordered, head, homogeneous, featureSetHash)
  ])) as Record<TradePathClassifierHeadName, TradePathClassifierHead>;
  const lockedOosAllHeadsPassed = Object.values(heads).every((head) =>
    head.gates.lockedOos.status === 'passed'
  );
  const prospectivePrequentialAllHeadsPassed = Object.values(heads).every((head) =>
    head.gates.prospectivePrequential.status === 'passed'
  );
  const blockers = Object.values(heads).flatMap((head) =>
    head.promotionBlockers.map((blocker) => `${head.head}:${blocker}`)
  );
  return {
    scopeKey,
    symbol,
    session,
    direction,
    suppliedExamples: ordered.length,
    featureContract: {
      stateVersion: STATE_VERSION,
      featureCount: FEATURE_COUNT,
      featureSetHash,
      homogeneous,
      immutableEntryStateOnly: true,
      outcomesExtremaPathAndExitFieldsExcluded: true
    },
    heads,
    promotion: {
      eligible: false,
      lockedOosAllHeadsPassed,
      prospectivePrequentialAllHeadsPassed,
      manualPromotionRequired: true,
      blockers
    }
  };
}

export function buildTradePathClassifierShadow(
  experiences: unknown[],
  options: BuildTradePathClassifierOptions = {}
): TradePathClassifierShadowSnapshot {
  const dataset = buildTradePathQualityTrainingDataset(experiences, {
    generatedAt: options.generatedAt
  });
  const byScope = new Map<string, TradePathQualityTrainingExample[]>();
  for (const example of dataset.examples) {
    const scopeKey = `${example.symbol}:${example.session}:${example.direction}`;
    const group = byScope.get(scopeKey) ?? [];
    group.push(example);
    byScope.set(scopeKey, group);
  }
  const allScopes = [...byScope.entries()].sort((left, right) =>
    right[1].length - left[1].length || left[0].localeCompare(right[0])
  );
  const retained = allScopes
    .slice(0, TRADE_PATH_CLASSIFIER_POLICY.maximumScopes)
    .map(([, examples]) => buildScope(examples))
    .sort((left, right) => left.scopeKey.localeCompare(right.scopeKey));
  const heads = retained.flatMap((scope) => Object.values(scope.heads));
  const fitDatasetChecksum = hash([...dataset.examples]
    .sort(compareTrainingExamples).map((example) => ({
    symbol: example.symbol,
    session: example.session,
    direction: example.direction,
    decisionTimestamp: example.decisionTimestamp,
    featureVectorHash: example.featureVectorHash,
    directionQuality: example.directionQuality,
    entryTiming: example.entryTiming,
    holdingFriction: example.holdingFriction
  })));
  const candidateId = hash({
    contractVersion: TRADE_PATH_CLASSIFIER_SHADOW_CONTRACT,
    generatedAt: dataset.generatedAt,
    fitDatasetChecksum,
    models: retained.map((scope) => ({
      scopeKey: scope.scopeKey,
      heads: Object.values(scope.heads).map((head) => ({
        head: head.head,
        modelFingerprint: head.model?.modelFingerprint ?? null
      }))
    }))
  });
  return {
    contractVersion: TRADE_PATH_CLASSIFIER_SHADOW_CONTRACT,
    generatedAt: dataset.generatedAt,
    stage: heads.some((head) => head.model !== null)
      ? 'fitted_research_shadow'
      : 'blocked_research_shadow',
    sourceContracts: {
      experienceFeed: 'canary-experience-feed-v2',
      labels: 'trade-path-quality-training-dataset-v1',
      state: STATE_VERSION
    },
    authority: noAuthority(),
    causalContract: {
      modelInputs: 'immutable_unified_market_v7_242_entry_vector_only',
      targets: 'mature_trade_path_quality_labels_only',
      scope: 'exact_symbol_session_executed_direction',
      partitionClock: 'decision_day',
      discoveryBeforeValidationBeforeLocked: true,
      lockedHoldoutNeverUsedForTrainingFeatureSelectionOrTuning: true,
      aggregateMfeMaeNeverUsedToInferEventOrder: true,
      postTradeValuesAbsentFromModelInputsAndArtifacts: true,
      prospectiveEvidenceRequiresPredictionBeforeLabelAvailability: true
    },
    policy: TRADE_PATH_CLASSIFIER_POLICY,
    lifecycle: {
      candidateId,
      modelFrozenAt: dataset.generatedAt,
      fitDatasetChecksum,
      refitPolicy: 'explicit_versioned_candidate_only',
      implicitRefitAllowed: false,
      implicitArtifactReplacementAllowed: false,
      blockedNoModelRefreshPolicy:
        'bounded_new_version_when_unissued_and_fit_gate_crossed_v1',
      prospectiveEvidenceUpdatesMayNotChangeModelFingerprints: true
    },
    summary: {
      suppliedRows: dataset.suppliedRows,
      matureValidatedExamples: dataset.acceptedRows,
      excludedRows: dataset.excludedRows,
      totalScopes: allScopes.length,
      retainedScopes: retained.length,
      truncatedScopes: Math.max(0, allScopes.length - retained.length),
      fittedHeads: heads.filter((head) => head.model !== null).length,
      validationPassedHeads: heads.filter((head) =>
        head.gates.validationOos.status === 'passed'
      ).length,
      lockedPassedHeads: heads.filter((head) =>
        head.gates.lockedOos.status === 'passed'
      ).length,
      prospectivePassedHeads: 0,
      promotionEligibleScopes: 0
    },
    labelExclusionReasonCounts: { ...dataset.exclusionReasonCounts },
    scopes: retained
  };
}

function artifactAuthorityValid(
  value: unknown
): value is TradePathClassifierShadowSnapshot {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const snapshot = value as Partial<TradePathClassifierShadowSnapshot>;
  const authority = snapshot.authority as Partial<NoAuthority> | undefined;
  const lifecycle = snapshot.lifecycle;
  if (
    snapshot.contractVersion !== TRADE_PATH_CLASSIFIER_SHADOW_CONTRACT
    || !Number.isFinite(timestamp(snapshot.generatedAt))
    || (snapshot.stage !== 'fitted_research_shadow'
      && snapshot.stage !== 'blocked_research_shadow')
    || !Array.isArray(snapshot.scopes)
    || !snapshot.summary
    || !authority
    || authority.researchOnly !== true
    || authority.shadowOnly !== true
    || authority.executionAllowed !== false
    || authority.orderAuthority !== false
    || authority.riskAuthority !== false
    || authority.directionAuthority !== false
    || authority.exitAuthority !== false
    || authority.automaticPromotionAllowed !== false
    || !lifecycle
    || !/^[a-f0-9]{64}$/.test(lifecycle.candidateId ?? '')
    || !/^[a-f0-9]{64}$/.test(lifecycle.fitDatasetChecksum ?? '')
    || lifecycle.modelFrozenAt !== snapshot.generatedAt
    || lifecycle.refitPolicy !== 'explicit_versioned_candidate_only'
    || lifecycle.implicitRefitAllowed !== false
    || lifecycle.implicitArtifactReplacementAllowed !== false
    || lifecycle.blockedNoModelRefreshPolicy
      !== 'bounded_new_version_when_unissued_and_fit_gate_crossed_v1'
  ) return false;
  if (snapshot.scopes.length > TRADE_PATH_CLASSIFIER_POLICY.maximumScopes) return false;
  let fittedHeads = 0;
  for (const scope of snapshot.scopes) {
    if (
      !scope || typeof scope !== 'object'
      || scope.promotion?.eligible !== false
      || (scope.direction !== 'buy' && scope.direction !== 'sell')
      || scope.scopeKey !== `${scope.symbol}:${scope.session}:${scope.direction}`
      || scope.featureContract?.stateVersion !== STATE_VERSION
      || scope.featureContract?.featureCount !== FEATURE_COUNT
      || !scope.heads || typeof scope.heads !== 'object'
    ) return false;
    for (const headName of [
      'direction_opportunity', 'adverse_entry_timing', 'directional_grind'
    ] as const) {
      const head = scope.heads[headName];
      if (
        !head || head.head !== headName
        || head.executionAuthority !== false
        || head.promotionEligible !== false
      ) return false;
      if (head.model) {
        fittedHeads += 1;
        if (
          head.status !== 'fitted_research_shadow'
          || !/^[a-f0-9]{64}$/.test(head.model.modelFingerprint)
          || !Array.isArray(head.model.selectedFeatures)
          || head.model.selectedFeatures.length
            > TRADE_PATH_CLASSIFIER_POLICY.maximumSelectedFeaturesPerHead
          || !finite(head.model.intercept)
          || !finite(head.model.threshold)
          || head.model.threshold < 0 || head.model.threshold > 1
          || head.model.selectedFeatures.some((feature) =>
            !feature || !Number.isSafeInteger(feature.sourceIndex)
            || feature.sourceIndex < 0 || feature.sourceIndex >= FEATURE_COUNT
            || !finite(feature.coefficient)
            || !finite(feature.discoveryMean)
            || !finite(feature.discoveryScale)
            || feature.discoveryScale <= 0
          )
        ) return false;
      } else if (head.status !== 'blocked') return false;
    }
  }
  return snapshot.summary.fittedHeads === fittedHeads
    && snapshot.summary.retainedScopes === snapshot.scopes.length
    && snapshot.summary.promotionEligibleScopes === 0
    && snapshot.stage === (fittedHeads > 0
      ? 'fitted_research_shadow' : 'blocked_research_shadow');
}

export function applyTradePathClassifierPrequentialEvidence(
  snapshot: TradePathClassifierShadowSnapshot,
  evidence: readonly unknown[],
  options: { evaluatedAt?: string } = {}
): TradePathClassifierShadowSnapshot {
  if (!artifactAuthorityValid(snapshot)) {
    throw new Error('TRADE_PATH_CLASSIFIER_ARTIFACT_AUTHORITY_INVALID');
  }
  if (!Array.isArray(evidence)) {
    throw new Error('TRADE_PATH_CLASSIFIER_PREQUENTIAL_EVIDENCE_INVALID');
  }
  if (evidence.length > TRADE_PATH_CLASSIFIER_POLICY.maximumProspectiveEvidenceRows) {
    throw new Error('TRADE_PATH_CLASSIFIER_PREQUENTIAL_EVIDENCE_LIMIT_EXCEEDED');
  }
  const evaluatedAt = options.evaluatedAt ?? new Date().toISOString();
  const evaluatedAtMs = timestamp(evaluatedAt);
  const artifactGeneratedAtMs = timestamp(snapshot.generatedAt);
  if (
    !Number.isFinite(evaluatedAtMs)
    || !Number.isFinite(artifactGeneratedAtMs)
    || evaluatedAtMs < artifactGeneratedAtMs
  ) throw new Error('TRADE_PATH_CLASSIFIER_PREQUENTIAL_CLOCK_INVALID');

  const updated = JSON.parse(JSON.stringify(snapshot)) as TradePathClassifierShadowSnapshot;
  for (const scope of updated.scopes) {
    for (const head of Object.values(scope.heads)) {
      if (!head.model) continue;
      const normalized = normalizedProspectiveEvidence(
        evidence,
        scope.scopeKey,
        head.head,
        head.model,
        artifactGeneratedAtMs,
        evaluatedAtMs
      );
      const metrics = metricsFromPrequentialEvidence(
        normalized.accepted,
        head.model.discoveryPositivePrior
      );
      const evidenceChecksum = normalized.accepted.length || normalized.invalid > 0
        ? hash({ accepted: normalized.accepted, invalid: normalized.invalid })
        : null;
      if (
        evidenceChecksum === null
        && head.gates.prospectivePrequential.evidenceChecksum === null
      ) continue;
      if (
        evidenceChecksum !== null
        && head.gates.prospectivePrequential.evidenceChecksum === evidenceChecksum
        && head.gates.prospectivePrequential.invalidOrMismatchedSamples
          === normalized.invalid
      ) continue;
      const blockers = prospectivePerformanceBlockers(metrics);
      head.gates.prospectivePrequential = {
        status: gateStatus(blockers, metrics !== null),
        blockers,
        evidence: metrics,
        modelFingerprintMatchedSamples: normalized.accepted.length,
        invalidOrMismatchedSamples: normalized.invalid,
        evidenceChecksum,
        evaluatedAt: new Date(evaluatedAtMs).toISOString()
      };
      head.promotionBlockers = head.promotionBlockers.filter((blocker) =>
        blocker !== 'PROSPECTIVE_PREQUENTIAL_EVIDENCE_REQUIRED'
      );
      if (blockers.length) head.promotionBlockers.push(...blockers);
      head.promotionBlockers = head.promotionBlockers.filter(
        (blocker, index, values) => values.indexOf(blocker) === index
      );
    }
    scope.promotion.lockedOosAllHeadsPassed = Object.values(scope.heads).every((head) =>
      head.gates.lockedOos.status === 'passed'
    );
    scope.promotion.prospectivePrequentialAllHeadsPassed = Object.values(scope.heads)
      .every((head) => head.gates.prospectivePrequential.status === 'passed');
    scope.promotion.eligible = false;
    scope.promotion.blockers = Object.values(scope.heads).flatMap((head) =>
      head.promotionBlockers.map((blocker) => `${head.head}:${blocker}`)
    );
  }
  const updatedHeads = updated.scopes.flatMap((scope) => Object.values(scope.heads));
  updated.summary.prospectivePassedHeads = updatedHeads.filter((head) =>
    head.gates.prospectivePrequential.status === 'passed'
  ).length;
  updated.summary.promotionEligibleScopes = 0;
  return updated;
}

function decisionSession(
  featureNames: readonly string[],
  features: readonly number[]
): TradePathSession | null {
  const indices = new Map(featureNames.map((name, index) => [name, index]));
  const required = [
    'session_asia', 'session_london', 'session_new_york', 'session_overlap'
  ];
  if (required.some((name) => indices.get(name) === undefined)) return null;
  const enabled = (name: string): boolean => features[indices.get(name)!]! >= .5;
  if (enabled('session_overlap')) return 'london_new_york_overlap';
  const active = [
    ['asia', enabled('session_asia')],
    ['london', enabled('session_london')],
    ['new_york', enabled('session_new_york')]
  ].filter(([, on]) => on) as Array<[TradePathSession, boolean]>;
  return active.length > 1 ? null : active[0]?.[0] ?? 'off_session';
}

function blockedInference(
  snapshot: TradePathClassifierShadowSnapshot,
  input: TradePathClassifierDecisionInput,
  generatedAt: string,
  blocker: string,
  session: TradePathSession | null = null,
  featureVectorHash: string | null = null
): TradePathClassifierInference {
  return {
    contractVersion: TRADE_PATH_CLASSIFIER_INFERENCE_CONTRACT,
    generatedAt,
    artifactGeneratedAt: snapshot.generatedAt,
    symbol: String(input.symbol ?? '').trim().toUpperCase(),
    session,
    direction: input.direction === 'buy' || input.direction === 'sell'
      ? input.direction : null,
    decisionTimestamp: String(input.decisionTimestamp ?? ''),
    featureVectorHash,
    status: 'blocked',
    blocker,
    predictions: {
      direction_opportunity: null,
      adverse_entry_timing: null,
      directional_grind: null
    },
    recommendation: 'observe_only',
    authority: noAuthority()
  };
}

export function inferTradePathClassifierShadow(
  snapshot: TradePathClassifierShadowSnapshot,
  input: TradePathClassifierDecisionInput,
  options: { generatedAt?: string } = {}
): TradePathClassifierInference {
  const generatedAt = options.generatedAt ?? new Date().toISOString();
  const generatedAtMs = timestamp(generatedAt);
  if (!artifactAuthorityValid(snapshot)) {
    return blockedInference(snapshot, input, generatedAt, 'ARTIFACT_AUTHORITY_INVALID');
  }
  const artifactGeneratedAt = timestamp(snapshot.generatedAt);
  const stateAt = timestamp(input.stateTimestamp);
  const decisionAt = timestamp(input.decisionTimestamp);
  const symbol = typeof input.symbol === 'string' ? input.symbol.trim().toUpperCase() : '';
  const direction = input.direction === 'buy' || input.direction === 'sell'
    ? input.direction : null;
  const names = Array.isArray(input.featureNames) ? [...input.featureNames] : [];
  const values = Array.isArray(input.features) ? [...input.features] : [];
  if (
    !Number.isFinite(generatedAtMs)
    || !Number.isFinite(artifactGeneratedAt)
    || input.stateVersion !== STATE_VERSION
    || input.featureCount !== FEATURE_COUNT
    || names.length !== FEATURE_COUNT
    || values.length !== FEATURE_COUNT
    || new Set(names).size !== FEATURE_COUNT
    || names.some((name) => typeof name !== 'string' || FORBIDDEN_FEATURE_NAME.test(name))
    || values.some((value) => !finite(value))
    || !/^[A-Z0-9._-]{1,24}$/.test(symbol)
  ) return blockedInference(snapshot, input, generatedAt, 'CURRENT_ENTRY_FEATURE_CONTRACT_INVALID');
  if (!direction) {
    return blockedInference(snapshot, input, generatedAt, 'CURRENT_ENTRY_DIRECTION_INVALID');
  }
  if (
    !Number.isFinite(stateAt)
    || !Number.isFinite(decisionAt)
    || stateAt > decisionAt
    || decisionAt > generatedAtMs
    || decisionAt < artifactGeneratedAt
  ) return blockedInference(snapshot, input, generatedAt, 'CURRENT_DECISION_CLOCK_INVALID');
  const session = decisionSession(names, values);
  const featureVectorHash = hash([names, values]);
  if (!session) {
    return blockedInference(
      snapshot, input, generatedAt, 'CURRENT_ENTRY_SESSION_INVALID', null, featureVectorHash
    );
  }
  const scope = snapshot.scopes.find((candidate) =>
    candidate.symbol === symbol
    && candidate.session === session
    && candidate.direction === direction
  );
  if (!scope) {
    return blockedInference(
      snapshot, input, generatedAt, 'SYMBOL_SESSION_DIRECTION_SCOPE_UNAVAILABLE', session,
      featureVectorHash
    );
  }
  const currentFeatureSetHash = hash(names);
  if (
    !scope.featureContract.homogeneous
    || scope.featureContract.featureSetHash !== currentFeatureSetHash
  ) return blockedInference(
    snapshot, input, generatedAt, 'CURRENT_FEATURE_SET_HASH_MISMATCH', session,
    featureVectorHash
  );

  const predictions = Object.fromEntries(Object.entries(scope.heads).map(
    ([headName, head]) => {
      if (!head.model) return [headName, null];
      const invalidFeature = head.model.selectedFeatures.some((feature) =>
        feature.sourceIndex < 0
        || feature.sourceIndex >= FEATURE_COUNT
        || names[feature.sourceIndex] !== feature.name
        || !finite(feature.discoveryScale)
        || feature.discoveryScale <= EPSILON
      );
      if (invalidFeature) return [headName, null];
      const linear = head.model.selectedFeatures.reduce((total, feature) => {
        const standardized = clamp(
          (values[feature.sourceIndex]! - feature.discoveryMean)
            / feature.discoveryScale,
          -TRADE_PATH_CLASSIFIER_POLICY.maximumAbsoluteStandardScore,
          TRADE_PATH_CLASSIFIER_POLICY.maximumAbsoluteStandardScore
        );
        return total + standardized * feature.coefficient;
      }, head.model.intercept);
      const headProbability = rounded(sigmoid(linear));
      const predictionId = hash({
        contractVersion: TRADE_PATH_CLASSIFIER_INFERENCE_CONTRACT,
        modelFingerprint: head.model.modelFingerprint,
        symbol,
        session,
        direction,
        head: headName,
        decisionTimestamp: new Date(decisionAt).toISOString(),
        featureVectorHash
      });
      return [headName, {
        probability: headProbability,
        threshold: head.model.threshold,
        predictedPositive: headProbability >= head.model.threshold,
        modelFingerprint: head.model.modelFingerprint,
        validationStatus: head.gates.validationOos.status,
        lockedOosStatus: head.gates.lockedOos.status,
        prospectivePrequentialStatus: head.gates.prospectivePrequential.status,
        predictionId
      }];
    }
  )) as TradePathClassifierInference['predictions'];
  if (Object.values(predictions).every((prediction) => prediction === null)) {
    return blockedInference(
      snapshot, input, generatedAt, 'NO_FITTED_RESEARCH_HEAD_IN_SCOPE', session,
      featureVectorHash
    );
  }
  return {
    contractVersion: TRADE_PATH_CLASSIFIER_INFERENCE_CONTRACT,
    generatedAt: new Date(generatedAtMs).toISOString(),
    artifactGeneratedAt: snapshot.generatedAt,
    symbol,
    session,
    direction,
    decisionTimestamp: new Date(decisionAt).toISOString(),
    featureVectorHash,
    status: 'scored',
    blocker: null,
    predictions,
    recommendation: 'observe_only',
    authority: noAuthority()
  };
}

export const tradePathClassifierPredictionLedgerPath = (
  configured = process.env.TRADE_PATH_CLASSIFIER_PREDICTION_LEDGER_PATH
    ?? './storage/runtime/trade-path-classifier-prediction-ledger.json'
): string => path.isAbsolute(configured)
  ? path.resolve(configured)
  : path.resolve(PROJECT_ROOT, configured);

function emptyPredictionLedger(now: string): TradePathClassifierPredictionLedger {
  return {
    contractVersion: TRADE_PATH_CLASSIFIER_LEDGER_CONTRACT,
    createdAt: now,
    updatedAt: now,
    authority: noAuthority(),
    retention: {
      maximumEntries: TRADE_PATH_CLASSIFIER_POLICY.maximumPredictionLedgerEntries,
      unmatchedRetentionDays: TRADE_PATH_CLASSIFIER_POLICY.unmatchedPredictionRetentionDays,
      rawFeatureVectorsPersisted: false,
      outcomesOrExitValuesPersisted: false,
      matureClassLabelsOnly: true,
      atomicRewrite: true
    },
    entries: []
  };
}

function enforcePredictionLedgerByteBound(
  ledger: TradePathClassifierPredictionLedger
): void {
  while (ledger.entries.length) {
    const bytes = Buffer.byteLength(JSON.stringify(ledger), 'utf8') + 1;
    if (bytes <= TRADE_PATH_CLASSIFIER_POLICY.maximumPredictionLedgerBytes) return;
    const averageEntryBytes = Math.max(1, bytes / ledger.entries.length);
    const excess = bytes - TRADE_PATH_CLASSIFIER_POLICY.maximumPredictionLedgerBytes;
    ledger.entries.splice(0, Math.max(1, Math.ceil(excess / averageEntryBytes)));
  }
}

function ledgerContractValid(value: unknown): value is TradePathClassifierPredictionLedger {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const ledger = value as Partial<TradePathClassifierPredictionLedger>;
  const authority = ledger.authority as Partial<NoAuthority> | undefined;
  if (
    ledger.contractVersion !== TRADE_PATH_CLASSIFIER_LEDGER_CONTRACT
    || !Number.isFinite(timestamp(ledger.createdAt))
    || !Number.isFinite(timestamp(ledger.updatedAt))
    || !authority
    || authority.researchOnly !== true
    || authority.executionAllowed !== false
    || authority.orderAuthority !== false
    || authority.riskAuthority !== false
    || authority.directionAuthority !== false
    || authority.exitAuthority !== false
    || ledger.retention?.rawFeatureVectorsPersisted !== false
    || ledger.retention?.outcomesOrExitValuesPersisted !== false
    || ledger.retention?.matureClassLabelsOnly !== true
    || !Array.isArray(ledger.entries)
    || ledger.entries.length > TRADE_PATH_CLASSIFIER_POLICY.maximumPredictionLedgerEntries
  ) return false;
  const seen = new Set<string>();
  return ledger.entries.every((entry) => {
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) return false;
    const entryRecord = entry as unknown as Record<string, unknown>;
    if ([
      'features', 'featureNames', 'maxFavorableR', 'maxAdverseR',
      'realizedR', 'rMultiple', 'pathTelemetry', 'exitPrice'
    ].some((key) => Object.prototype.hasOwnProperty.call(entryRecord, key))) return false;
    const artifactGeneratedAt = timestamp(entry.artifactGeneratedAt);
    const stateAt = timestamp(entry.stateTimestamp);
    const decisionAt = timestamp(entry.decisionTimestamp);
    const predictedAt = timestamp(entry.predictedAt);
    if (
      !/^[a-f0-9]{64}$/.test(entry.entryId ?? '')
      || seen.has(entry.entryId)
      || !/^[a-f0-9]{64}$/.test(entry.candidateId ?? '')
      || !/^[a-f0-9]{64}$/.test(entry.featureVectorHash ?? '')
      || (entry.decisionKeyHash !== null
        && !/^[a-f0-9]{64}$/.test(entry.decisionKeyHash ?? ''))
      || !/^[A-Z0-9._-]{1,24}$/.test(entry.symbol ?? '')
      || !['asia', 'london', 'london_new_york_overlap', 'new_york', 'off_session']
        .includes(entry.session)
      || (entry.direction !== 'buy' && entry.direction !== 'sell')
      || !Number.isFinite(artifactGeneratedAt)
      || !Number.isFinite(stateAt)
      || !Number.isFinite(decisionAt)
      || !Number.isFinite(predictedAt)
      || artifactGeneratedAt > decisionAt
      || stateAt > decisionAt
      || decisionAt > predictedAt
      || (entry.maturity !== 'pending' && entry.maturity !== 'mature_joined')
      || !entry.predictions || typeof entry.predictions !== 'object'
    ) return false;
    for (const headName of [
      'direction_opportunity', 'adverse_entry_timing', 'directional_grind'
    ] as const) {
      const prediction = entry.predictions[headName];
      if (prediction === null) continue;
      if (
        !prediction
        || !finite(prediction.probability)
        || prediction.probability < 0 || prediction.probability > 1
        || !finite(prediction.threshold)
        || prediction.threshold < 0 || prediction.threshold > 1
        || !/^[a-f0-9]{64}$/.test(prediction.modelFingerprint ?? '')
        || !/^[a-f0-9]{64}$/.test(prediction.predictionId ?? '')
      ) return false;
    }
    if (entry.maturity === 'pending') {
      if (
        entry.labelAvailableAt !== null
        || entry.joinedAt !== null
        || entry.actual !== null
      ) return false;
    } else {
      const labelAvailableAt = timestamp(entry.labelAvailableAt);
      const joinedAt = timestamp(entry.joinedAt);
      if (
        !Number.isFinite(labelAvailableAt)
        || !Number.isFinite(joinedAt)
        || predictedAt >= labelAvailableAt
        || labelAvailableAt > joinedAt
        || !entry.actual
      ) return false;
    }
    seen.add(entry.entryId);
    return true;
  });
}

export async function loadTradePathClassifierPredictionLedger(
  configuredPath?: string
): Promise<TradePathClassifierPredictionLedger | null> {
  const target = tradePathClassifierPredictionLedgerPath(configuredPath);
  try {
    const metadata = await stat(target);
    if (metadata.size > TRADE_PATH_CLASSIFIER_POLICY.maximumPredictionLedgerBytes) {
      throw new Error('TRADE_PATH_CLASSIFIER_LEDGER_BYTE_CAP_EXCEEDED');
    }
    const raw = await readFile(target, 'utf8');
    if (
      Buffer.byteLength(raw, 'utf8')
        > TRADE_PATH_CLASSIFIER_POLICY.maximumPredictionLedgerBytes
    ) throw new Error('TRADE_PATH_CLASSIFIER_LEDGER_BYTE_CAP_EXCEEDED');
    const parsed = JSON.parse(raw) as unknown;
    if (!ledgerContractValid(parsed)) {
      throw new Error('TRADE_PATH_CLASSIFIER_LEDGER_CONTRACT_INVALID');
    }
    return parsed;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return null;
    throw error;
  }
}

export async function persistTradePathClassifierPredictionLedger(
  ledger: TradePathClassifierPredictionLedger,
  configuredPath?: string
): Promise<string> {
  if (!ledgerContractValid(ledger)) {
    throw new Error('TRADE_PATH_CLASSIFIER_LEDGER_CONTRACT_INVALID');
  }
  const target = tradePathClassifierPredictionLedgerPath(configuredPath);
  const serialized = `${JSON.stringify(ledger)}\n`;
  if (
    Buffer.byteLength(serialized, 'utf8')
      > TRADE_PATH_CLASSIFIER_POLICY.maximumPredictionLedgerBytes
  ) throw new Error('TRADE_PATH_CLASSIFIER_LEDGER_BYTE_CAP_EXCEEDED');
  await mkdir(path.dirname(target), { recursive: true });
  const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
  await writeFile(temporary, serialized, { encoding: 'utf8', flag: 'wx' });
  try {
    await atomicReplaceWithRetry(temporary, target);
  } finally {
    await unlink(temporary).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== 'ENOENT') throw error;
    });
  }
  return target;
}

type LockHandle = { close: () => Promise<void> };

async function acquireLedgerLock(lockPath: string): Promise<LockHandle | null> {
  await mkdir(path.dirname(lockPath), { recursive: true });
  for (let attempt = 0; attempt < 5; attempt += 1) {
    try {
      const handle = await open(lockPath, 'wx');
      try {
        await handle.writeFile(`${process.pid}:${Date.now()}`, 'utf8');
      } catch (error) {
        await handle.close().catch(() => undefined);
        await unlink(lockPath).catch(() => undefined);
        throw error;
      }
      return { close: async () => {
        await handle.close();
        await unlink(lockPath).catch((error: NodeJS.ErrnoException) => {
          if (error.code !== 'ENOENT') throw error;
        });
      } };
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
      const metadata = await stat(lockPath).catch(() => null);
      if (metadata && Date.now() - metadata.mtimeMs > 60_000) {
        await unlink(lockPath).catch(() => undefined);
        continue;
      }
      await new Promise((resolveWait) => setTimeout(resolveWait, 10 * (attempt + 1)));
    }
  }
  return null;
}

let ledgerMutationQueue: Promise<unknown> = Promise.resolve();

function serializeLedgerMutation<T>(work: () => Promise<T>): Promise<T> {
  const task = ledgerMutationQueue.then(work, work);
  ledgerMutationQueue = task.then(() => undefined, () => undefined);
  return task;
}

let artifactCache: {
  target: string;
  loadedAtMs: number;
  snapshot: TradePathClassifierShadowSnapshot | null;
} | null = null;

async function loadCachedTradePathClassifierArtifact(
  configuredPath?: string
): Promise<TradePathClassifierShadowSnapshot | null> {
  const target = tradePathClassifierShadowPath(configuredPath);
  if (
    artifactCache?.target === target
    && Date.now() - artifactCache.loadedAtMs < 60_000
  ) return artifactCache.snapshot;
  const snapshot = await loadTradePathClassifierShadow(configuredPath);
  artifactCache = { target, loadedAtMs: Date.now(), snapshot };
  return snapshot;
}

export async function recordTradePathClassifierDecisionShadow(
  input: TradePathClassifierDecisionInput,
  options: {
    generatedAt?: string;
    artifactPath?: string;
    ledgerPath?: string;
  } = {}
): Promise<RecordTradePathClassifierDecisionResult> {
  try {
    const artifact = await loadCachedTradePathClassifierArtifact(options.artifactPath);
    if (!artifact) return {
      status: 'skipped',
      reason: 'FROZEN_CLASSIFIER_ARTIFACT_UNAVAILABLE',
      entryId: null,
      artifactCandidateId: null,
      ledgerEntries: null,
      executionAuthority: false
    };
    const inference = inferTradePathClassifierShadow(artifact, input, {
      generatedAt: options.generatedAt
    });
    if (
      inference.status !== 'scored'
      || !inference.session
      || !inference.direction
      || !inference.featureVectorHash
    ) {
      return {
        status: 'skipped',
        reason: inference.blocker ?? 'CLASSIFIER_SHADOW_INFERENCE_UNAVAILABLE',
        entryId: null,
        artifactCandidateId: artifact.lifecycle.candidateId,
        ledgerEntries: null,
        executionAuthority: false
      };
    }
    const predictions = Object.fromEntries(Object.entries(inference.predictions).map(
      ([head, prediction]) => [head, prediction ? {
        probability: prediction.probability,
        threshold: prediction.threshold,
        modelFingerprint: prediction.modelFingerprint,
        predictionId: prediction.predictionId
      } : null]
    )) as TradePathClassifierPredictionLedgerEntry['predictions'];
    if (Object.values(predictions).every((prediction) => prediction === null)) {
      return {
        status: 'skipped',
        reason: 'NO_FITTED_CLASSIFIER_HEAD_FOR_LEDGER',
        entryId: null,
        artifactCandidateId: artifact.lifecycle.candidateId,
        ledgerEntries: null,
        executionAuthority: false
      };
    }
    const entryId = hash({
      contractVersion: TRADE_PATH_CLASSIFIER_LEDGER_CONTRACT,
      candidateId: artifact.lifecycle.candidateId,
      symbol: inference.symbol,
      session: inference.session,
      direction: inference.direction,
      decisionTimestamp: inference.decisionTimestamp,
      featureVectorHash: inference.featureVectorHash
    });
    return await serializeLedgerMutation(async () => {
      const target = tradePathClassifierPredictionLedgerPath(options.ledgerPath);
      const lock = await acquireLedgerLock(`${target}.lock`);
      if (!lock) return {
        status: 'skipped' as const,
        reason: 'PREDICTION_LEDGER_BUSY',
        entryId: null,
        artifactCandidateId: artifact.lifecycle.candidateId,
        ledgerEntries: null,
        executionAuthority: false as const
      };
      try {
        const ledger = await loadTradePathClassifierPredictionLedger(options.ledgerPath)
          ?? emptyPredictionLedger(inference.generatedAt);
        const existing = ledger.entries.find((entry) => entry.entryId === entryId);
        if (existing) return {
          status: 'unchanged' as const,
          reason: 'EXACT_DECISION_PREDICTION_ALREADY_RECORDED',
          entryId,
          artifactCandidateId: artifact.lifecycle.candidateId,
          ledgerEntries: ledger.entries.length,
          executionAuthority: false as const
        };
        const predictedAtMs = timestamp(inference.generatedAt);
        const retentionCutoff = predictedAtMs
          - TRADE_PATH_CLASSIFIER_POLICY.unmatchedPredictionRetentionDays * 86_400_000;
        ledger.entries = ledger.entries.filter((entry) =>
          entry.maturity === 'mature_joined'
          || timestamp(entry.predictedAt) >= retentionCutoff
        );
        ledger.entries.push({
          entryId,
          candidateId: artifact.lifecycle.candidateId,
          artifactGeneratedAt: artifact.generatedAt,
          symbol: inference.symbol,
          session: inference.session!,
          direction: inference.direction!,
          stateTimestamp: new Date(timestamp(input.stateTimestamp)).toISOString(),
          decisionTimestamp: inference.decisionTimestamp,
          predictedAt: inference.generatedAt,
          featureVectorHash: inference.featureVectorHash!,
          decisionKeyHash: typeof input.decisionKey === 'string' && input.decisionKey.trim()
            ? hash(input.decisionKey.trim()) : null,
          predictions,
          maturity: 'pending',
          labelAvailableAt: null,
          joinedAt: null,
          actual: null
        });
        ledger.entries.sort((left, right) =>
          left.predictedAt.localeCompare(right.predictedAt)
          || left.entryId.localeCompare(right.entryId)
        );
        if (
          ledger.entries.length
            > TRADE_PATH_CLASSIFIER_POLICY.maximumPredictionLedgerEntries
        ) ledger.entries = ledger.entries.slice(
          -TRADE_PATH_CLASSIFIER_POLICY.maximumPredictionLedgerEntries
        );
        enforcePredictionLedgerByteBound(ledger);
        ledger.updatedAt = inference.generatedAt;
        await persistTradePathClassifierPredictionLedger(ledger, options.ledgerPath);
        return {
          status: 'recorded' as const,
          reason: 'RESEARCH_SHADOW_PREDICTION_RECORDED',
          entryId,
          artifactCandidateId: artifact.lifecycle.candidateId,
          ledgerEntries: ledger.entries.length,
          executionAuthority: false as const
        };
      } finally {
        await lock.close();
      }
    });
  } catch (error) {
    return {
      status: 'skipped',
      reason: error instanceof Error
        ? error.message : 'TRADE_PATH_CLASSIFIER_DECISION_RECORD_FAILED',
      entryId: null,
      artifactCandidateId: null,
      ledgerEntries: null,
      executionAuthority: false
    };
  }
}

/**
 * The sole live-path hook. Scheduling starts after the caller yields and every
 * synchronous throw/rejection is contained. The caller receives no opinion,
 * recommendation, gate, or promise that could influence its cycle.
 */
export function scheduleTradePathClassifierDecisionShadow(
  input: TradePathClassifierDecisionInput,
  recorder: (
    value: TradePathClassifierDecisionInput
  ) => Promise<RecordTradePathClassifierDecisionResult> =
    recordTradePathClassifierDecisionShadow
): void {
  queueMicrotask(() => {
    try {
      void recorder(input).catch(() => undefined);
    } catch {
      // Research telemetry is fail-open relative to Unified execution.
    }
  });
}

export const tradePathClassifierShadowPath = (
  configured = process.env.TRADE_PATH_CLASSIFIER_SHADOW_PATH
    ?? './storage/runtime/trade-path-classifier-shadow.json'
): string => path.isAbsolute(configured)
  ? path.resolve(configured)
  : path.resolve(PROJECT_ROOT, configured);

const RETRYABLE_WINDOWS_RENAME_ERRORS = new Set(['EPERM', 'EACCES', 'EBUSY']);

async function atomicReplaceWithRetry(source: string, destination: string): Promise<void> {
  for (let attempt = 0; attempt < 9; attempt += 1) {
    try {
      await rename(source, destination);
      return;
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code ?? '';
      if (!RETRYABLE_WINDOWS_RENAME_ERRORS.has(code) || attempt === 8) throw error;
      await new Promise((resolveWait) => setTimeout(
        resolveWait,
        Math.min(1_000, 25 * (2 ** attempt))
      ));
    }
  }
}

export async function loadTradePathClassifierShadow(
  configuredPath?: string
): Promise<TradePathClassifierShadowSnapshot | null> {
  const target = tradePathClassifierShadowPath(configuredPath);
  try {
    const metadata = await stat(target);
    if (metadata.size > TRADE_PATH_CLASSIFIER_POLICY.maximumArtifactBytes) {
      throw new Error('TRADE_PATH_CLASSIFIER_ARTIFACT_BYTE_CAP_EXCEEDED');
    }
    const raw = await readFile(target, 'utf8');
    if (Buffer.byteLength(raw, 'utf8') > TRADE_PATH_CLASSIFIER_POLICY.maximumArtifactBytes) {
      throw new Error('TRADE_PATH_CLASSIFIER_ARTIFACT_BYTE_CAP_EXCEEDED');
    }
    const parsed = JSON.parse(raw) as unknown;
    if (!artifactAuthorityValid(parsed)) {
      throw new Error('TRADE_PATH_CLASSIFIER_ARTIFACT_CONTRACT_INVALID');
    }
    return parsed;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return null;
    throw error;
  }
}

export async function persistTradePathClassifierShadow(
  snapshot: TradePathClassifierShadowSnapshot,
  configuredPath?: string
): Promise<string> {
  if (!artifactAuthorityValid(snapshot)) {
    throw new Error('TRADE_PATH_CLASSIFIER_SNAPSHOT_AUTHORITY_INVALID');
  }
  const target = tradePathClassifierShadowPath(configuredPath);
  const serialized = `${JSON.stringify(snapshot)}\n`;
  if (
    Buffer.byteLength(serialized, 'utf8')
      > TRADE_PATH_CLASSIFIER_POLICY.maximumArtifactBytes
  ) throw new Error('TRADE_PATH_CLASSIFIER_ARTIFACT_BYTE_CAP_EXCEEDED');
  await mkdir(path.dirname(target), { recursive: true });
  const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
  await writeFile(temporary, serialized, { encoding: 'utf8', flag: 'wx' });
  try {
    await atomicReplaceWithRetry(temporary, target);
  } finally {
    await unlink(temporary).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== 'ENOENT') throw error;
    });
  }
  return target;
}

const exactPredictionJoinKey = (value: {
  symbol: string;
  session: TradePathSession;
  direction: TradePathDirection;
  decisionTimestamp: string;
  featureVectorHash: string;
}): string => [
  value.symbol,
  value.session,
  value.direction,
  value.decisionTimestamp,
  value.featureVectorHash
].join('\u001f');

function artifactModelFingerprints(
  artifact: TradePathClassifierShadowSnapshot
): string[] {
  return artifact.scopes.flatMap((scope) => Object.values(scope.heads).flatMap((head) =>
    head.model ? [`${scope.scopeKey}:${head.head}:${head.model.modelFingerprint}`] : []
  )).sort();
}

function prospectiveEvidenceFromLedger(
  artifact: TradePathClassifierShadowSnapshot,
  ledger: TradePathClassifierPredictionLedger
): TradePathClassifierPrequentialEvidence[] {
  return ledger.entries.flatMap((entry): TradePathClassifierPrequentialEvidence[] => {
    if (
      entry.candidateId !== artifact.lifecycle.candidateId
      || entry.maturity !== 'mature_joined'
      || !entry.actual
      || !entry.labelAvailableAt
    ) return [];
    return (Object.keys(entry.predictions) as TradePathClassifierHeadName[])
      .flatMap((head): TradePathClassifierPrequentialEvidence[] => {
        const prediction = entry.predictions[head];
        const actualPositive = entry.actual?.[head];
        if (!prediction || actualPositive === null || actualPositive === undefined) return [];
        return [{
          contractVersion: TRADE_PATH_CLASSIFIER_PREQUENTIAL_CONTRACT,
          predictionId: prediction.predictionId,
          modelFingerprint: prediction.modelFingerprint,
          head,
          symbol: entry.symbol,
          session: entry.session,
          direction: entry.direction,
          decisionTimestamp: entry.decisionTimestamp,
          predictedAt: entry.predictedAt,
          labelAvailableAt: entry.labelAvailableAt!,
          probability: prediction.probability,
          threshold: prediction.threshold,
          actualPositive
        }];
      });
  });
}

export async function runTradePathClassifierShadowSuite(
  experiences: unknown[],
  options: {
    generatedAt?: string;
    artifactPath?: string;
    ledgerPath?: string;
  } = {}
): Promise<TradePathClassifierSuiteResult> {
  if (!Array.isArray(experiences)) {
    throw new Error('TRADE_PATH_CLASSIFIER_SUITE_EXPERIENCES_INVALID');
  }
  const generatedAt = options.generatedAt ?? new Date().toISOString();
  const generatedAtMs = timestamp(generatedAt);
  if (!Number.isFinite(generatedAtMs)) {
    throw new Error('TRADE_PATH_CLASSIFIER_SUITE_CLOCK_INVALID');
  }
  return serializeLedgerMutation(async () => {
    const ledgerTarget = tradePathClassifierPredictionLedgerPath(options.ledgerPath);
    const lock = await acquireLedgerLock(`${ledgerTarget}.lock`);
    if (!lock) throw new Error('TRADE_PATH_CLASSIFIER_PREDICTION_LEDGER_BUSY');
    try {
      let artifact = await loadTradePathClassifierShadow(options.artifactPath);
      const dataset = buildTradePathQualityTrainingDataset(experiences, { generatedAt });
      const ledger = await loadTradePathClassifierPredictionLedger(options.ledgerPath)
        ?? emptyPredictionLedger(new Date(generatedAtMs).toISOString());
      let artifactLifecycle: TradePathClassifierSuiteResult['artifactLifecycle'] =
        'reused_frozen_candidate';
      if (!artifact) {
        artifact = buildTradePathClassifierShadow(experiences, { generatedAt });
        await persistTradePathClassifierShadow(artifact, options.artifactPath);
        artifactLifecycle = 'created_frozen_candidate';
      } else {
        const artifactGeneratedAtMs = timestamp(artifact.generatedAt);
        if (generatedAtMs < artifactGeneratedAtMs) {
          throw new Error('TRADE_PATH_CLASSIFIER_SUITE_PRECEDES_FROZEN_ARTIFACT');
        }
        const hasIssuedPrediction = ledger.entries.some((entry) =>
          entry.candidateId === artifact!.lifecycle.candidateId
        );
        const refreshAgeHours = (generatedAtMs - artifactGeneratedAtMs) / 3_600_000;
        const additionalExamples = dataset.acceptedRows
          - artifact.summary.matureValidatedExamples;
        if (
          artifact.summary.fittedHeads === 0
          && !hasIssuedPrediction
          && refreshAgeHours
            >= TRADE_PATH_CLASSIFIER_POLICY.minimumBlockedCandidateRefreshHours
          && additionalExamples
            >= TRADE_PATH_CLASSIFIER_POLICY.minimumBlockedCandidateAdditionalMatureExamples
        ) {
          const versionedCandidate = buildTradePathClassifierShadow(experiences, {
            generatedAt
          });
          if (versionedCandidate.summary.fittedHeads > 0) {
            const activePath = tradePathClassifierShadowPath(options.artifactPath);
            const versionedPath = `${activePath}.${versionedCandidate.lifecycle.candidateId.slice(0, 16)}.candidate.json`;
            await persistTradePathClassifierShadow(versionedCandidate, versionedPath);
            await persistTradePathClassifierShadow(
              versionedCandidate, options.artifactPath
            );
            artifact = versionedCandidate;
            artifactLifecycle = 'refreshed_unissued_blocked_candidate';
          }
        }
      }
      const fingerprintsBefore = artifactModelFingerprints(artifact);
      const exactLabels = new Map(dataset.examples.map((example) => [
        exactPredictionJoinKey(example), example
      ]));
      let joinedPredictions = 0;
      for (const entry of ledger.entries) {
        if (
          entry.candidateId !== artifact.lifecycle.candidateId
          || entry.maturity !== 'pending'
        ) continue;
        const label = exactLabels.get(exactPredictionJoinKey(entry));
        if (!label) continue;
        const predictedAt = timestamp(entry.predictedAt);
        const labelAvailableAt = timestamp(label.labelAvailableAt);
        if (
          !Number.isFinite(predictedAt)
          || !Number.isFinite(labelAvailableAt)
          || predictedAt >= labelAvailableAt
          || labelAvailableAt > generatedAtMs
        ) continue;
        entry.maturity = 'mature_joined';
        entry.labelAvailableAt = label.labelAvailableAt;
        entry.joinedAt = new Date(generatedAtMs).toISOString();
        entry.actual = {
          direction_opportunity: label.directionQuality === 'direction_opportunity'
            ? true : label.directionQuality === 'direction_failure' ? false : null,
          adverse_entry_timing: label.entryTiming === 'adverse_before_recovery'
            ? true : label.entryTiming === 'clean_entry_path' ? false : null,
          directional_grind: label.holdingFriction === 'directionally_valid_grind'
            ? true
            : label.holdingFriction === 'productive_slow_path'
              || label.holdingFriction === 'efficient_or_normal_path'
              ? false : null
        };
        joinedPredictions += 1;
      }
      ledger.updatedAt = new Date(generatedAtMs).toISOString();
      enforcePredictionLedgerByteBound(ledger);
      const evidence = prospectiveEvidenceFromLedger(artifact, ledger);
      artifact = applyTradePathClassifierPrequentialEvidence(artifact, evidence, {
        evaluatedAt: generatedAt
      });
      const fingerprintsAfter = artifactModelFingerprints(artifact);
      if (fingerprintsBefore.join('\u001f') !== fingerprintsAfter.join('\u001f')) {
        throw new Error('FROZEN_CLASSIFIER_MODEL_FINGERPRINT_MUTATED');
      }
      await persistTradePathClassifierPredictionLedger(ledger, options.ledgerPath);
      await persistTradePathClassifierShadow(artifact, options.artifactPath);
      artifactCache = {
        target: tradePathClassifierShadowPath(options.artifactPath),
        loadedAtMs: Date.now(),
        snapshot: artifact
      };
      return {
        artifact,
        artifactLifecycle,
        modelFingerprintsChanged: false,
        joinedPredictions,
        pendingPredictions: ledger.entries.filter((entry) =>
          entry.candidateId === artifact!.lifecycle.candidateId
          && entry.maturity === 'pending'
        ).length,
        matureEvidenceRows: evidence.length,
        ledgerEntries: ledger.entries.length,
        executionAuthority: false
      };
    } finally {
      await lock.close();
    }
  });
}

export async function runTradePathClassifierShadow(): Promise<TradePathClassifierShadowSnapshot> {
  const experiences = await fetchLearningCanaryExperiences(2_000);
  const result = await runTradePathClassifierShadowSuite(experiences);
  return result.artifact;
}

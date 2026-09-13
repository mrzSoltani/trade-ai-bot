import { createHash } from 'node:crypto';

type RecordDocument = Record<string, any>;

export type RawFeatureTradeRecord = {
  tradeId?: unknown;
  symbol?: unknown;
  source?: unknown;
  direction?: unknown;
  result?: unknown;
  rMultiple?: unknown;
  openedAt?: unknown;
  closedAt?: unknown;
  decisionKey?: unknown;
  decisionTimestamp?: unknown;
  stateVersion?: unknown;
  featureSetVersion?: unknown;
  featureNames?: unknown;
  features?: unknown;
  factorCalibration?: unknown;
};

export type RawFeatureLearningOptions = {
  expectedFeatureCount?: number;
  maximumRecords?: number;
  minimumSamplesPerWindow?: number;
  minimumIndependentDays?: number;
  discoveryFraction?: number;
  screenedFeatureLimit?: number;
  topFeatureLimit?: number;
  topInteractionLimit?: number;
};

type LearningRow = {
  tradeId: string | null;
  symbol: string;
  source: 'demo' | 'paper';
  direction: 'buy' | 'sell';
  result: string | null;
  rawR: number;
  robustR: number;
  decisionAt: Date;
  closedAt: Date;
  stateVersion: string | null;
  featureSetVersion: string | null;
  featureNames: string[];
  features: number[];
  factorCalibration: RecordDocument;
  contractSignature: string;
};

type FeatureWork = {
  index: number;
  feature: string;
  center: number;
  scale: number;
  discoveryValues: number[];
  evaluationValues: number[];
  discoveryAssociation: number | null;
  evaluationAssociation: number | null;
  signStable: boolean;
  reliability: number;
  shrunkenStableAssociation: number | null;
  status: 'reviewable' | 'weak' | 'unstable' | 'undefined_association' | 'constant';
};

const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;
const clip = (value: number, minimum: number, maximum: number): number =>
  Math.max(minimum, Math.min(maximum, value));
const record = (value: unknown): RecordDocument =>
  value && typeof value === 'object' && !Array.isArray(value)
    ? value as RecordDocument
    : {};
const date = (value: unknown): Date | null => {
  const parsed = value instanceof Date ? value : new Date(String(value ?? ''));
  return Number.isFinite(parsed.getTime()) ? parsed : null;
};
const iso = (value: Date | null): string | null => value?.toISOString() ?? null;
const mean = (values: readonly number[]): number | null => values.length
  ? values.reduce((sum, value) => sum + value, 0) / values.length
  : null;
const median = (values: readonly number[]): number | null => {
  if (!values.length) return null;
  const ordered = [...values].sort((left, right) => left - right);
  const middle = Math.floor(ordered.length / 2);
  return ordered.length % 2
    ? ordered[middle]
    : (ordered[middle - 1] + ordered[middle]) / 2;
};
const variance = (values: readonly number[], center?: number): number => {
  if (values.length < 2) return 0;
  const average = center ?? mean(values) ?? 0;
  return values.reduce((sum, value) => sum + ((value - average) ** 2), 0)
    / (values.length - 1);
};
const correlation = (left: readonly number[], right: readonly number[]): number | null => {
  if (left.length !== right.length || left.length < 3) return null;
  const leftMean = mean(left);
  const rightMean = mean(right);
  if (leftMean === null || rightMean === null) return null;
  let covariance = 0;
  let leftVariance = 0;
  let rightVariance = 0;
  for (let index = 0; index < left.length; index += 1) {
    const centeredLeft = left[index] - leftMean;
    const centeredRight = right[index] - rightMean;
    covariance += centeredLeft * centeredRight;
    leftVariance += centeredLeft ** 2;
    rightVariance += centeredRight ** 2;
  }
  const denominator = Math.sqrt(leftVariance * rightVariance);
  return denominator > Number.EPSILON ? clip(covariance / denominator, -1, 1) : null;
};
const independentDays = (rows: readonly LearningRow[]): number => new Set(
  rows.map((row) => row.closedAt.toISOString().slice(0, 10))
).size;
const round = (value: number | null, digits = 6): number | null => value === null
  ? null
  : Number(value.toFixed(digits));
const contractSignature = (
  stateVersion: string | null,
  featureSetVersion: string | null,
  names: readonly string[]
): string => createHash('sha256')
  .update(JSON.stringify([stateVersion, featureSetVersion, names]))
  .digest('hex');

function robustScale(values: readonly number[]): { center: number; scale: number } | null {
  const center = median(values);
  if (center === null) return null;
  const mad = median(values.map((value) => Math.abs(value - center))) ?? 0;
  const madScale = 1.4826 * mad;
  if (madScale > 1e-12) return { center, scale: madScale };
  const standardDeviation = Math.sqrt(variance(values));
  return standardDeviation > 1e-12 ? { center, scale: standardDeviation } : null;
}

const transform = (value: number, center: number, scale: number): number =>
  Math.tanh((value - center) / (3 * scale));

function parseRow(
  item: RawFeatureTradeRecord,
  expectedFeatureCount: number
): { row?: LearningRow; exclusion?: string } {
  const source = String(item.source ?? '');
  if (source !== 'demo' && source !== 'paper') return { exclusion: 'source_not_demo_or_paper' };
  const direction = String(item.direction ?? '');
  if (direction !== 'buy' && direction !== 'sell') return { exclusion: 'direction_missing' };
  const rawR = finite(item.rMultiple);
  if (rawR === null) return { exclusion: 'realized_r_missing' };
  const decisionAt = date(item.decisionTimestamp);
  const closedAt = date(item.closedAt);
  if (!decisionAt || !closedAt || decisionAt.getTime() > closedAt.getTime()) {
    return { exclusion: 'causal_timestamps_invalid' };
  }
  if (!Array.isArray(item.featureNames) || !Array.isArray(item.features)) {
    return { exclusion: 'feature_vector_missing' };
  }
  if (
    item.featureNames.length !== expectedFeatureCount
    || item.features.length !== expectedFeatureCount
  ) return { exclusion: 'feature_count_not_expected' };
  const featureNames = item.featureNames.map((value) => String(value ?? ''));
  if (
    featureNames.some((value) => !value)
    || new Set(featureNames).size !== featureNames.length
  ) return { exclusion: 'feature_names_invalid' };
  const features = item.features.map(finite);
  if (features.some((value) => value === null)) return { exclusion: 'feature_value_missing_or_invalid' };
  const stateVersion = typeof item.stateVersion === 'string' ? item.stateVersion : null;
  const featureSetVersion = typeof item.featureSetVersion === 'string'
    ? item.featureSetVersion
    : null;
  return {
    row: {
      tradeId: typeof item.tradeId === 'string' ? item.tradeId : null,
      symbol: String(item.symbol ?? ''),
      source,
      direction,
      result: typeof item.result === 'string' ? item.result : null,
      rawR,
      robustR: clip(rawR, -2, 4),
      decisionAt,
      closedAt,
      stateVersion,
      featureSetVersion,
      featureNames,
      features: features as number[],
      factorCalibration: record(item.factorCalibration),
      contractSignature: contractSignature(stateVersion, featureSetVersion, featureNames)
    }
  };
}

function solveLinearSystem(matrix: number[][], vector: number[]): number[] | null {
  const size = vector.length;
  const augmented = matrix.map((row, index) => [...row, vector[index]]);
  for (let column = 0; column < size; column += 1) {
    let pivot = column;
    for (let row = column + 1; row < size; row += 1) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) pivot = row;
    }
    if (Math.abs(augmented[pivot][column]) <= 1e-12) return null;
    [augmented[column], augmented[pivot]] = [augmented[pivot], augmented[column]];
    const divisor = augmented[column][column];
    for (let index = column; index <= size; index += 1) augmented[column][index] /= divisor;
    for (let row = 0; row < size; row += 1) {
      if (row === column) continue;
      const multiplier = augmented[row][column];
      for (let index = column; index <= size; index += 1) {
        augmented[row][index] -= multiplier * augmented[column][index];
      }
    }
  }
  return augmented.map((row) => row[size]);
}

function fitRidge(rows: readonly number[][], targets: readonly number[]): number[] | null {
  if (!rows.length || rows.length !== targets.length) return null;
  const width = rows[0].length;
  const matrix = Array.from({ length: width }, () => Array(width).fill(0));
  const vector = Array(width).fill(0);
  for (let row = 0; row < rows.length; row += 1) {
    for (let left = 0; left < width; left += 1) {
      vector[left] += rows[row][left] * targets[row];
      for (let right = 0; right < width; right += 1) {
        matrix[left][right] += rows[row][left] * rows[row][right];
      }
    }
  }
  const ridge = Math.max(1e-9, rows.length * 1e-8);
  for (let index = 1; index < width; index += 1) matrix[index][index] += ridge;
  return solveLinearSystem(matrix, vector);
}

const predict = (coefficients: readonly number[], values: readonly number[]): number =>
  coefficients.reduce((sum, coefficient, index) => sum + coefficient * values[index], 0);

function aggregateOutcomes(rows: readonly LearningRow[]): Record<string, unknown> {
  if (!rows.length) return { samples: 0, meanRobustR: null, medianRawR: null, winRate: null };
  return {
    samples: rows.length,
    meanRobustR: round(mean(rows.map((row) => row.robustR))),
    medianRawR: round(median(rows.map((row) => row.rawR))),
    winRate: round(rows.filter((row) => row.rawR > 0).length / rows.length)
  };
}

function buildFeatureWork(
  discovery: readonly LearningRow[],
  evaluation: readonly LearningRow[],
  minimumSamples: number,
  minimumDays: number
): FeatureWork[] {
  const discoveryOutcome = discovery.map((row) => row.robustR);
  const evaluationOutcome = evaluation.map((row) => row.robustR);
  const discoveryDays = independentDays(discovery);
  const evaluationDays = independentDays(evaluation);
  const names = discovery[0]?.featureNames ?? [];
  return names.map((feature, index): FeatureWork => {
    const scaling = robustScale(discovery.map((row) => row.features[index]));
    if (!scaling) {
      return {
        index,
        feature,
        center: 0,
        scale: 0,
        discoveryValues: [],
        evaluationValues: [],
        discoveryAssociation: null,
        evaluationAssociation: null,
        signStable: false,
        reliability: 0,
        shrunkenStableAssociation: null,
        status: 'constant'
      };
    }
    const discoveryValues = discovery.map((row) =>
      transform(row.features[index], scaling.center, scaling.scale));
    const evaluationValues = evaluation.map((row) =>
      transform(row.features[index], scaling.center, scaling.scale));
    const discoveryAssociation = correlation(discoveryValues, discoveryOutcome);
    const evaluationAssociation = correlation(evaluationValues, evaluationOutcome);
    const enoughEvidence = discovery.length >= minimumSamples
      && evaluation.length >= minimumSamples
      && discoveryDays >= minimumDays
      && evaluationDays >= minimumDays;
    const associationsDefined = discoveryAssociation !== null && evaluationAssociation !== null;
    const signStable = associationsDefined && discoveryAssociation * evaluationAssociation > 0;
    const maximumMagnitude = associationsDefined
      ? Math.max(Math.abs(discoveryAssociation), Math.abs(evaluationAssociation))
      : null;
    const magnitudeAgreement = maximumMagnitude !== null
      && maximumMagnitude > Number.EPSILON
      && signStable
      && discoveryAssociation !== null
      && evaluationAssociation !== null
      ? Math.min(Math.abs(discoveryAssociation), Math.abs(evaluationAssociation)) / maximumMagnitude
      : 0;
    const sampleReliability = Math.min(1, Math.min(discovery.length, evaluation.length) / 100);
    const dayReliability = Math.min(1, Math.min(discoveryDays, evaluationDays) / minimumDays);
    const reliability = enoughEvidence && signStable
      ? sampleReliability * dayReliability * (.5 + (.5 * magnitudeAgreement))
      : 0;
    const shrinkage = evaluation.length / (evaluation.length + 50);
    const shrunkenStableAssociation = enoughEvidence && signStable && evaluationAssociation !== null
      ? evaluationAssociation * reliability * shrinkage
      : null;
    const minimumMagnitude = associationsDefined
      ? Math.min(Math.abs(discoveryAssociation), Math.abs(evaluationAssociation))
      : null;
    const status = !associationsDefined
      ? 'undefined_association'
      : !enoughEvidence
      ? 'weak'
      : !signStable
        ? 'unstable'
        : minimumMagnitude !== null && minimumMagnitude >= .02 && reliability >= .35
          ? 'reviewable'
          : 'weak';
    return {
      index,
      feature,
      center: scaling.center,
      scale: scaling.scale,
      discoveryValues,
      evaluationValues,
      discoveryAssociation,
      evaluationAssociation,
      signStable,
      reliability,
      shrunkenStableAssociation,
      status
    };
  });
}

function publicFeature(item: FeatureWork): Record<string, unknown> {
  return {
    feature: item.feature,
    featureIndex: item.index,
    discoveryAssociation: round(item.discoveryAssociation),
    laterAssociation: round(item.evaluationAssociation),
    signStable: item.signStable,
    reliability: round(item.reliability),
    shrunkenStableAssociation: round(item.shrunkenStableAssociation),
    status: item.status
  };
}

function interactionReport(
  discovery: readonly LearningRow[],
  evaluation: readonly LearningRow[],
  features: readonly FeatureWork[],
  screenLimit: number,
  resultLimit: number,
  minimumSamples: number,
  minimumDays: number
): Record<string, unknown> {
  const discoveryOutcome = discovery.map((row) => row.robustR);
  const evaluationOutcome = evaluation.map((row) => row.robustR);
  const screened = features
    .filter((item) => item.status !== 'constant' && item.discoveryAssociation !== null)
    .sort((left, right) =>
      Math.abs(right.discoveryAssociation as number) - Math.abs(left.discoveryAssociation as number))
    .slice(0, screenLimit);
  const results: RecordDocument[] = [];
  for (let leftIndex = 0; leftIndex < screened.length; leftIndex += 1) {
    for (let rightIndex = leftIndex + 1; rightIndex < screened.length; rightIndex += 1) {
      const left = screened[leftIndex];
      const right = screened[rightIndex];
      const discoveryMain = discovery.map((_, index) => [
        1,
        left.discoveryValues[index],
        right.discoveryValues[index]
      ]);
      const interactionValues = discovery.map((_, index) =>
        left.discoveryValues[index] * right.discoveryValues[index]);
      const mainOutcomeModel = fitRidge(discoveryMain, discoveryOutcome);
      const interactionMainModel = fitRidge(discoveryMain, interactionValues);
      if (!mainOutcomeModel || !interactionMainModel) continue;
      const discoveryBaseErrors = discoveryOutcome.map((outcome, index) =>
        outcome - predict(mainOutcomeModel, discoveryMain[index]));
      const discoveryInteractionResidual = interactionValues.map((value, index) =>
        value - predict(interactionMainModel, discoveryMain[index]));
      const denominator = discoveryInteractionResidual.reduce(
        (sum, value) => sum + (value ** 2),
        0
      );
      if (denominator <= 1e-12) continue;
      const coefficient = discoveryInteractionResidual.reduce(
        (sum, value, index) => sum + (value * discoveryBaseErrors[index]),
        0
      ) / denominator;
      const discoveryAssociation = correlation(
        discoveryInteractionResidual,
        discoveryBaseErrors
      );
      const evaluationMain = evaluation.map((_, index) => [
        1,
        left.evaluationValues[index],
        right.evaluationValues[index]
      ]);
      const evaluationBaseErrors = evaluationOutcome.map((outcome, index) =>
        outcome - predict(mainOutcomeModel, evaluationMain[index]));
      const evaluationInteractionResidual = evaluation.map((_, index) => {
        const interaction = left.evaluationValues[index] * right.evaluationValues[index];
        return interaction - predict(interactionMainModel, evaluationMain[index]);
      });
      const laterAssociation = correlation(
        evaluationInteractionResidual,
        evaluationBaseErrors
      );
      const baseMse = mean(evaluationBaseErrors.map((value) => value ** 2));
      const enhancedMse = mean(evaluationBaseErrors.map((value, index) =>
        (value - (coefficient * evaluationInteractionResidual[index])) ** 2));
      const relativeMseImprovement = baseMse !== null && enhancedMse !== null && baseMse > 1e-12
        ? (baseMse - enhancedMse) / baseMse
        : null;
      const enoughEvidence = discovery.length >= minimumSamples
        && evaluation.length >= minimumSamples
        && independentDays(discovery) >= minimumDays
        && independentDays(evaluation) >= minimumDays;
      const signStable = discoveryAssociation !== null
        && laterAssociation !== null
        && discoveryAssociation * laterAssociation > 0;
      const sampleReliability = Math.min(1, Math.min(discovery.length, evaluation.length) / 100);
      const reliability = enoughEvidence && signStable
        ? sampleReliability * Math.min(1, Math.min(independentDays(discovery), independentDays(evaluation)) / minimumDays)
        : 0;
      const reviewable = enoughEvidence
        && signStable
        && relativeMseImprovement !== null
        && relativeMseImprovement > 0
        && discoveryAssociation !== null
        && laterAssociation !== null
        && Math.min(Math.abs(discoveryAssociation), Math.abs(laterAssociation)) >= .02;
      const shrinkage = evaluation.length / (evaluation.length + 75);
      results.push({
        featureA: left.feature,
        featureB: right.feature,
        discoveryInteractionCoefficient: round(coefficient),
        discoveryResidualAssociation: round(discoveryAssociation),
        laterResidualAssociation: round(laterAssociation),
        laterRelativeMseImprovement: round(relativeMseImprovement),
        signStable,
        reliability: round(reliability),
        shrunkenInteractionScore: reviewable && laterAssociation !== null
          ? round(laterAssociation * reliability * shrinkage)
          : null,
        status: reviewable ? 'reviewable' : enoughEvidence ? 'unstable_or_no_later_gain' : 'insufficient_evidence'
      });
    }
  }
  const reviewable = results
    .filter((item) => item.status === 'reviewable')
    .sort((left, right) =>
      Math.abs(finite(right.shrunkenInteractionScore) ?? 0)
      - Math.abs(finite(left.shrunkenInteractionScore) ?? 0));
  return {
    method: 'discovery_screen_then_main_effect_residualized_pair_test_on_later_trades',
    screenedFeatureCount: screened.length,
    screenedFeatures: screened.map((item) => item.feature),
    possiblePairCountAcrossAllFeatures: features.length * (features.length - 1) / 2,
    testedPairCount: results.length,
    reviewablePairCount: reviewable.length,
    topInteractions: reviewable.slice(0, resultLimit),
    screeningUsesLaterOutcomes: false,
    warning: 'top_interactions_are_exploratory_associations_not_shap_and_not_causal'
  };
}

function featureBasketReport(
  evaluation: readonly LearningRow[],
  features: readonly FeatureWork[]
): Record<string, unknown> {
  const selected = features
    .filter((item) =>
      item.status !== 'constant'
      && item.discoveryAssociation !== null
      && Math.abs(item.discoveryAssociation) >= .01)
    .sort((left, right) =>
      Math.abs(right.discoveryAssociation as number) - Math.abs(left.discoveryAssociation as number))
    .slice(0, 12);
  if (!selected.length || !evaluation.length) {
    return {
      status: 'insufficient_evidence',
      selectedFeatures: [],
      laterSamples: evaluation.length,
      scoreOutcomeAssociation: null,
      highMinusLowMeanRobustR: null
    };
  }
  const weightDenominator = selected.reduce(
    (sum, item) => sum + Math.abs(item.discoveryAssociation as number),
    0
  );
  const weights = selected.map((item) => ({
    item,
    weight: (item.discoveryAssociation as number) / weightDenominator
  }));
  const scored = evaluation.map((row, rowIndex) => ({
    row,
    score: weights.reduce(
      (sum, item) => sum + (item.weight * item.item.evaluationValues[rowIndex]),
      0
    )
  })).sort((left, right) => left.score - right.score);
  const scores = scored.map((item) => item.score);
  const outcomes = scored.map((item) => item.row.robustR);
  const third = Math.max(1, Math.floor(scored.length / 3));
  const low = scored.slice(0, third).map((item) => item.row);
  const middle = scored.slice(third, scored.length - third).map((item) => item.row);
  const high = scored.slice(scored.length - third).map((item) => item.row);
  const lowMean = mean(low.map((row) => row.robustR));
  const highMean = mean(high.map((row) => row.robustR));
  const association = correlation(scores, outcomes);
  const difference = lowMean !== null && highMean !== null ? highMean - lowMean : null;
  const enoughEvidence = evaluation.length >= 30 && independentDays(evaluation) >= 5;
  const status = !enoughEvidence
    ? 'insufficient_evidence'
    : (association ?? 0) > .03 && (difference ?? 0) > .05
      ? 'associated_with_better_later_outcomes'
      : (association ?? 0) < -.03 && (difference ?? 0) < -.05
        ? 'associated_with_worse_later_outcomes'
        : 'inconclusive';
  return {
    method: 'weights_discovered_only_on_earlier_trades_then_scored_on_later_trades',
    status,
    selectedFeatures: weights.map((item) => ({
      feature: item.item.feature,
      discoveryWeight: round(item.weight)
    })),
    laterSamples: evaluation.length,
    laterIndependentDays: independentDays(evaluation),
    scoreOutcomeAssociation: round(association),
    highMinusLowMeanRobustR: round(difference),
    scoreBuckets: {
      low: aggregateOutcomes(low),
      middle: aggregateOutcomes(middle),
      high: aggregateOutcomes(high)
    },
    executionAuthority: false,
    wasAppliedToTheseTrades: false,
    warning: 'research_counterfactual_only_not_an_executed_policy'
  };
}

function calibrationReport(evaluation: readonly LearningRow[]): Record<string, unknown> {
  const eligible = evaluation.flatMap((row) => {
    const calibration = row.factorCalibration;
    if (calibration.applied !== true) return [];
    const rawBuy = finite(calibration.rawConditionalBuy);
    const calibratedBuy = finite(calibration.calibratedConditionalBuy);
    const evidenceSamples = finite(calibration.evidenceSamples);
    const evidenceDays = finite(calibration.independentDays);
    if (
      rawBuy === null || calibratedBuy === null
      || rawBuy < 0 || rawBuy > 1 || calibratedBuy < 0 || calibratedBuy > 1
      || evidenceSamples === null || evidenceDays === null
      || row.rawR === 0
    ) return [];
    const profitLabel = row.rawR > 0 ? 1 : 0;
    const rawProbability = row.direction === 'buy' ? rawBuy : 1 - rawBuy;
    const calibratedProbability = row.direction === 'buy' ? calibratedBuy : 1 - calibratedBuy;
    const shiftTowardExecuted = calibratedProbability - rawProbability;
    const boundedRawProbability = clip(rawProbability, 1e-6, 1 - 1e-6);
    const boundedCalibratedProbability = clip(calibratedProbability, 1e-6, 1 - 1e-6);
    return [{
      ...row,
      profitLabel,
      rawProbability,
      calibratedProbability,
      shiftTowardExecuted,
      rawBrier: (boundedRawProbability - profitLabel) ** 2,
      calibratedBrier: (boundedCalibratedProbability - profitLabel) ** 2,
      rawLogLoss: -(profitLabel * Math.log(boundedRawProbability)
        + ((1 - profitLabel) * Math.log(1 - boundedRawProbability))),
      calibratedLogLoss: -(profitLabel * Math.log(boundedCalibratedProbability)
        + ((1 - profitLabel) * Math.log(1 - boundedCalibratedProbability))),
      alignment: shiftTowardExecuted * row.robustR,
      evidenceSamples,
      evidenceDays,
      rawDirection: rawBuy >= .5 ? 'buy' : 'sell',
      calibratedDirection: calibratedBuy >= .5 ? 'buy' : 'sell'
    }];
  });
  const rawBrier = mean(eligible.map((row) => row.rawBrier));
  const calibratedBrier = mean(eligible.map((row) => row.calibratedBrier));
  const rawLogLoss = mean(eligible.map((row) => row.rawLogLoss));
  const calibratedLogLoss = mean(eligible.map((row) => row.calibratedLogLoss));
  const brierImprovement = rawBrier !== null && calibratedBrier !== null
    ? rawBrier - calibratedBrier
    : null;
  const logLossImprovement = rawLogLoss !== null && calibratedLogLoss !== null
    ? rawLogLoss - calibratedLogLoss
    : null;
  const alignment = mean(eligible.map((row) => row.alignment));
  const days = new Set(eligible.map((row) => row.closedAt.toISOString().slice(0, 10))).size;
  const enoughEvidence = eligible.length >= 30 && days >= 5;
  const status = !enoughEvidence
    ? 'insufficient_evidence'
    : (brierImprovement ?? 0) > .002 && (alignment ?? 0) > 0
      ? 'associated_with_improvement'
      : (brierImprovement ?? 0) < -.002 && (alignment ?? 0) < 0
        ? 'associated_with_deterioration'
        : 'inconclusive_or_mixed';
  const supported = eligible.filter((row) => row.shiftTowardExecuted > 1e-9);
  const opposed = eligible.filter((row) => row.shiftTowardExecuted < -1e-9);
  const neutral = eligible.filter((row) => Math.abs(row.shiftTowardExecuted) <= 1e-9);
  return {
    method: 'point_in_time_prior_factor_calibration_scored_on_later_executed_trade_profit_labels',
    status,
    laterAppliedSamples: eligible.length,
    laterIndependentDays: days,
    rawBrierScore: round(rawBrier),
    calibratedBrierScore: round(calibratedBrier),
    brierImprovement: round(brierImprovement),
    rawLogLoss: round(rawLogLoss),
    calibratedLogLoss: round(calibratedLogLoss),
    logLossImprovement: round(logLossImprovement),
    meanShiftOutcomeAlignment: round(alignment),
    directionChangedCount: eligible.filter((row) => row.rawDirection !== row.calibratedDirection).length,
    movedTowardExecuted: aggregateOutcomes(supported),
    movedAwayFromExecuted: aggregateOutcomes(opposed),
    unchanged: aggregateOutcomes(neutral),
    recordedPriorEvidence: eligible.length ? {
      minimumSamples: Math.min(...eligible.map((row) => row.evidenceSamples)),
      maximumSamples: Math.max(...eligible.map((row) => row.evidenceSamples)),
      minimumIndependentDays: Math.min(...eligible.map((row) => row.evidenceDays)),
      maximumIndependentDays: Math.max(...eligible.map((row) => row.evidenceDays))
    } : null,
    targetDefinition: 'executed_trade_profit_not_counterfactual_opposite_direction',
    warning: 'observational_association_not_causal_and_no_unexecuted_trade_outcome_is_invented'
  };
}

/**
 * Analyse persisted point-in-time Unified feature vectors against realized
 * demo/paper outcomes. This report is deliberately bounded and exploratory:
 * it neither mutates model weights nor claims SHAP values or causal effects.
 */
export function buildRawFeatureLearningReport(
  input: readonly RawFeatureTradeRecord[],
  options: RawFeatureLearningOptions = {}
): Record<string, unknown> {
  const expectedFeatureCount = Math.max(1, options.expectedFeatureCount ?? 232);
  const maximumRecords = Math.max(100, Math.min(10_000, options.maximumRecords ?? 5_000));
  const minimumSamples = Math.max(10, options.minimumSamplesPerWindow ?? 30);
  const minimumDays = Math.max(2, options.minimumIndependentDays ?? 5);
  const discoveryFraction = clip(options.discoveryFraction ?? .6, .5, .8);
  const screenedFeatureLimit = Math.max(4, Math.min(48, options.screenedFeatureLimit ?? 32));
  const topFeatureLimit = Math.max(1, Math.min(50, options.topFeatureLimit ?? 24));
  const topInteractionLimit = Math.max(1, Math.min(30, options.topInteractionLimit ?? 20));
  const capped = [...input]
    .sort((left, right) => (date(right.closedAt)?.getTime() ?? 0) - (date(left.closedAt)?.getTime() ?? 0))
    .slice(0, maximumRecords);
  const exclusions: Record<string, number> = {};
  const validRows: LearningRow[] = [];
  for (const item of capped) {
    const parsed = parseRow(item, expectedFeatureCount);
    if (parsed.row) validRows.push(parsed.row);
    else if (parsed.exclusion) exclusions[parsed.exclusion] = (exclusions[parsed.exclusion] ?? 0) + 1;
  }
  const groups = new Map<string, LearningRow[]>();
  for (const row of validRows) {
    const existing = groups.get(row.contractSignature) ?? [];
    existing.push(row);
    groups.set(row.contractSignature, existing);
  }
  const selected = [...groups.values()].sort((left, right) => {
    if (right.length !== left.length) return right.length - left.length;
    return Math.max(...right.map((row) => row.closedAt.getTime()))
      - Math.max(...left.map((row) => row.closedAt.getTime()));
  })[0] ?? [];
  if (validRows.length > selected.length) {
    exclusions.feature_contract_mismatch = validRows.length - selected.length;
  }
  const rows = [...selected].sort((left, right) => left.closedAt.getTime() - right.closedAt.getTime());
  const enoughForSplit = rows.length >= minimumSamples * 2;
  const splitIndex = enoughForSplit
    ? Math.max(minimumSamples, Math.min(rows.length - minimumSamples, Math.floor(rows.length * discoveryFraction)))
    : 0;
  const cutoff = splitIndex > 0 ? rows[splitIndex - 1].closedAt : null;
  const discovery = cutoff
    ? rows.filter((row) => row.closedAt.getTime() <= cutoff.getTime())
    : [];
  // A later trade is eligible only if its decision was made after all discovery
  // outcomes used by this fixed split were already available.
  const evaluation = cutoff
    ? rows.filter((row) => row.decisionAt.getTime() > cutoff.getTime())
    : [];
  const embargoed = rows.length - discovery.length - evaluation.length;
  const selectedContract = rows[0] ?? null;
  const base = {
    schemaVersion: 'raw-feature-learning-report-v1',
    generatedAt: new Date().toISOString(),
    evidenceScope: 'persisted_point_in_time_unified_vectors_joined_to_closed_demo_and_paper_trades',
    expectedFeatureCount,
    selectedContract: selectedContract ? {
      signature: selectedContract.contractSignature,
      stateVersion: selectedContract.stateVersion,
      featureSetVersion: selectedContract.featureSetVersion,
      featureCount: selectedContract.featureNames.length
    } : null,
    coverage: {
      inputRecords: input.length,
      boundedRecordsConsidered: capped.length,
      maximumRecords,
      validExpectedContractRecords: rows.length,
      excludedRecords: exclusions,
      contractCohortCount: groups.size
    },
    timeSplit: {
      method: 'fixed_prequential_split_with_outcome_availability_embargo',
      discoverySamples: discovery.length,
      laterEvaluationSamples: evaluation.length,
      embargoedOverlappingTrades: embargoed,
      cutoffAt: iso(cutoff),
      discoveryIndependentDays: independentDays(discovery),
      laterIndependentDays: independentDays(evaluation),
      laterDecisionsOccurAfterDiscoveryOutcomes: true
    },
    outcomeTarget: {
      field: 'realized_r_multiple',
      robustAssociationRange: [-2, 4],
      rawOutcomesRemainAvailableForMedians: true,
      missingOutcomePolicy: 'exclude_never_replace_with_zero'
    }
  };
  if (
    !selectedContract
    || discovery.length < minimumSamples
    || evaluation.length < minimumSamples
    || independentDays(discovery) < minimumDays
    || independentDays(evaluation) < minimumDays
  ) {
    return {
      ...base,
      status: 'insufficient_prequential_evidence',
      individualFeatures: {
        method: 'robust_scaled_pearson_association_with_sign_check_on_later_trades',
        topFeatures: []
      },
      pairInteractions: {
        method: 'not_run_until_prequential_minimums_pass',
        topInteractions: []
      },
      prequentialFeatureBasket: {
        status: 'insufficient_evidence',
        selectedFeatures: []
      },
      priorCalibrationEvaluation: calibrationReport(evaluation),
      safeguards: {
        associationIsNotCausation: true,
        shapValuesComputed: false,
        automaticWeightOrExecutionMutation: false,
        missingValuesReplacedWithZero: false
      }
    };
  }
  const features = buildFeatureWork(discovery, evaluation, minimumSamples, minimumDays);
  const topFeatures = [...features]
    .filter((item) =>
      item.status !== 'constant'
      && item.discoveryAssociation !== null
      && item.evaluationAssociation !== null)
    .sort((left, right) => {
      const leftScore = Math.abs(left.shrunkenStableAssociation ?? 0);
      const rightScore = Math.abs(right.shrunkenStableAssociation ?? 0);
      if (rightScore !== leftScore) return rightScore - leftScore;
      return Math.abs(right.discoveryAssociation as number) - Math.abs(left.discoveryAssociation as number);
    })
    .slice(0, topFeatureLimit)
    .map(publicFeature);
  return {
    ...base,
    status: 'evaluated',
    individualFeatures: {
      method: 'earlier_robust_scaled_pearson_association_then_later_sign_and_magnitude_check',
      featureCountEvaluated: features.length,
      reviewableCount: features.filter((item) => item.status === 'reviewable').length,
      unstableCount: features.filter((item) => item.status === 'unstable').length,
      weakCount: features.filter((item) => item.status === 'weak').length,
      undefinedAssociationCount: features.filter((item) => item.status === 'undefined_association').length,
      constantCount: features.filter((item) => item.status === 'constant').length,
      topFeatures
    },
    pairInteractions: interactionReport(
      discovery,
      evaluation,
      features,
      screenedFeatureLimit,
      topInteractionLimit,
      minimumSamples,
      minimumDays
    ),
    prequentialFeatureBasket: featureBasketReport(evaluation, features),
    priorCalibrationEvaluation: calibrationReport(evaluation),
    safeguards: {
      associationIsNotCausation: true,
      shapValuesComputed: false,
      pairScreeningUsesDiscoveryWindowOnly: true,
      automaticWeightOrExecutionMutation: false,
      missingValuesReplacedWithZero: false,
      currentExecutionPolicyChangedByThisReport: false
    }
  };
}

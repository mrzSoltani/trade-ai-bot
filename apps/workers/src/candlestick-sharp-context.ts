import { createHash } from 'node:crypto';

export const CANDLESTICK_SHARP_CONTEXT_CONTRACT_VERSION =
  'candlestick-vision-sharp-context-v1' as const;
export const CANDLESTICK_SHARP_CHECKSUM_CONTRACT_VERSION =
  'vision-sharp-context-sha256-f64be-v1' as const;
export const CANDLESTICK_SHARP_DEFINITION_VERSION =
  'causal-atr20-sharp-sequence-outcome-5m-v1' as const;
export const CANDLESTICK_SHARP_FEATURE_CONTRACT_VERSION =
  'causal-sharp-event-features-at-decision-v1' as const;
export const HISTORICAL_PREQUENTIAL_OPINIONS_CONTRACT_VERSION =
  'historical-prequential-shadow-opinions-v1' as const;

export type SharpCandleWindow = {
  symbol: string;
  sourceStartPosition?: number;
  timestamps: string[];
  opens: number[];
  highs: number[];
  lows: number[];
  closes: number[];
  tickVolumes: number[];
};

export type SharpUnifiedSupervisionRow = {
  sourceWindowId: string;
  unifiedSourceWindowId: string;
  sourceWindowTemporalRole: 'recent_regime' | 'historical_replay' | null;
  decisionTimestamp: string;
  labelMaturityAt: string;
  labelDirection: -1 | 0 | 1;
  longReturn: number;
  shortReturn: number;
  transactionCost: number;
  riskDistance: number;
  targetDistance: number;
  minimumRiskReward: number;
  price: number;
  features: number[];
};

export type SharpUnifiedSupervision = {
  trainingSymbol: string;
  stateVersion: string;
  featureSetVersion: string;
  featureCount: number;
  featureNames: string[];
  datasetVersion: string;
  manifestId: string;
  labelContractVersion: string;
  fillPolicy: string;
  costModelVersion: string;
  horizonMinutes: number;
  rows: SharpUnifiedSupervisionRow[];
};

export type HistoricalPrequentialOpinion = {
  availableAt: string;
  processingDelayMs: number;
  sourceRole: 'research_shadow' | 'coordinator_reference';
  modelVersion: string;
  modelType: string;
  algorithm: string;
  architecture: string | null;
  horizon: '5m' | '15m' | '30m';
  prediction: -1 | 0 | 1;
  confidence: number;
  probabilities: Record<'-1' | '0' | '1', number>;
  lineage: {
    stateVersion: string;
    featureSetVersion: string;
    labelContractVersion: string;
    fillPolicy: string;
    costModelVersion: string;
    bundleId: string | null;
    source: string | null;
    modelStatus: string | null;
  };
  researchOnly: boolean;
  feedbackEligible: true;
  executionEligible: boolean;
  decisionAvailable: boolean;
  associationOnly: boolean;
};

export type HistoricalOpinionEnvelope = {
  contractVersion: typeof HISTORICAL_PREQUENTIAL_OPINIONS_CONTRACT_VERSION;
  pointInTimeSafe: true;
  complete: true;
  executionAuthority: false;
  query: { symbol: string; timeframe: 'M1'; timestamps: string[] };
  events: Array<{
    decisionTimestamp: string;
    status: 'available' | 'missing';
    opinions: HistoricalPrequentialOpinion[];
  }>;
  coverage: {
    requestedEvents: number;
    availableEvents: number;
    missingEvents: number;
    opinions: number;
    researchShadow: number;
    coordinatorReference: number;
    decisionAvailable: number;
    joinedAfterDecisionWithin60s: number;
  };
};

export type CandlestickSharpContextRow = {
  sourceWindowId: string;
  eventStartTimestamp: string;
  eventEndTimestamp: string;
  decisionTimestamp: string;
  availableAt: string;
  direction: 'up' | 'down';
  consecutiveBars: number;
  referenceAtr: number;
  referenceVolumeMedian: number;
  aggregateBodyAtr: number;
  aggregateRangeAtr: number;
  aggregateVolumeRatio: number;
  displacementAtr: number;
  efficiency: number;
  breakoutPrior20: boolean;
  preTrendAtr: number;
  preCompressionRatio: number;
  outcomeMaturityAt: string;
  outcome: 'continuation' | 'reversal' | 'trap' | 'stalled';
  favorableExcursionAtr: number;
  adverseExcursionAtr: number;
  closeDisplacementAtr: number;
  firstPassage: 'continuation' | 'reversal' | 'ambiguous' | 'neither';
  unifiedContext: {
    contractVersion: 'exact-unified-context-at-sharp-decision-v1';
    datasetVersion: string;
    manifestId: string;
    sourceWindowId: string;
    sourceWindowTemporalRole: 'recent_regime' | 'historical_replay' | null;
    stateVersion: string;
    featureSetVersion: string;
    featureCount: number;
    labelContractVersion: string;
    fillPolicy: string;
    costModelVersion: string;
    horizonMinutes: number;
    labelMaturityAt: string;
    labelDirection: -1 | 0 | 1;
    longReturn: number;
    shortReturn: number;
    transactionCost: number;
    decisionPrice: number;
    riskDistance: number;
    targetDistance: number;
    minimumRiskReward: number;
    features: number[];
  };
  sameTimeOpinions: HistoricalPrequentialOpinion[];
};

export type CandlestickSharpContext = {
  contractVersion: typeof CANDLESTICK_SHARP_CONTEXT_CONTRACT_VERSION;
  contextChecksumContractVersion: typeof CANDLESTICK_SHARP_CHECKSUM_CONTRACT_VERSION;
  definitionVersion: typeof CANDLESTICK_SHARP_DEFINITION_VERSION;
  featureContractVersion: typeof CANDLESTICK_SHARP_FEATURE_CONTRACT_VERSION;
  opinionAssociationContractVersion: typeof HISTORICAL_PREQUENTIAL_OPINIONS_CONTRACT_VERSION;
  symbol: string;
  timeframe: 'M1';
  pointInTimeSafe: true;
  maturedRowsOnly: true;
  researchOnly: true;
  executionAuthority: false;
  unifiedFeatureNames: string[];
  opinionCoverage: HistoricalOpinionEnvelope['coverage'] & {
    status: 'available' | 'partial' | 'unavailable' | 'not_queried';
    eligibleSharpEvents: number;
    queriedSharpEvents: number;
  };
  researchAssociations: CandlestickSharpResearchAssociations;
  rows: CandlestickSharpContextRow[];
  contextChecksum: string;
};

export type CandlestickSharpResearchAssociations = {
  contractVersion: 'candlestick-sharp-context-association-v1';
  observationalOnly: true;
  causalEffectClaimed: false;
  automaticFeatureOrExecutionMutation: false;
  executionAuthority: false;
  status: 'insufficient_evidence' | 'evaluated';
  rows: number;
  distinctDays: number;
  earlierRows: number;
  recentRows: number;
  target: 'continuation_vs_reversal_or_trap';
  topStableFeatures: Array<{
    feature: string;
    earlierStandardizedDifference: number;
    recentStandardizedDifference: number;
    minimumAbsoluteEffect: number;
    association: 'higher_with_continuation' | 'higher_with_reversal_or_trap';
  }>;
  modelOpinionAssociations: Array<{
    algorithm: string;
    observations: number;
    matchedOutcomeDirection: number;
    matchRate: number;
    sufficientEvidence: boolean;
    availability: 'processing_window_association_only';
  }>;
};

type SharpDescriptor = {
  direction: 'up' | 'down';
  consecutiveBars: number;
  referenceAtr: number;
  referenceVolumeMedian: number;
  aggregateBodyAtr: number;
  aggregateRangeAtr: number;
  aggregateVolumeRatio: number;
  displacementAtr: number;
  efficiency: number;
  breakoutPrior20: boolean;
  preTrendAtr: number;
  preCompressionRatio: number;
  eventStartIndex: number;
  eventEndIndex: number;
};

const finite = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value);

const median = (values: readonly number[]): number => {
  const sorted = [...values].sort((left, right) => left - right);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2
    ? sorted[middle]!
    : (sorted[middle - 1]! + sorted[middle]!) / 2;
};

const mean = (values: readonly number[]): number =>
  values.reduce((total, value) => total + value, 0) / Math.max(values.length, 1);

const trueRanges = (
  highs: readonly number[],
  lows: readonly number[],
  closes: readonly number[]
): number[] => highs.map((high, index) => {
  const previous = index > 0 ? closes[index - 1]! : closes[0]!;
  return Math.max(high - lows[index]!, Math.abs(high - previous), Math.abs(lows[index]! - previous));
});

export function detectCandlestickSharpTail(
  opens: readonly number[],
  highs: readonly number[],
  lows: readonly number[],
  closes: readonly number[],
  volumes: readonly number[],
  requireFirstCrossing = true
): SharpDescriptor | null {
  const length = closes.length;
  if (
    new Set([opens.length, highs.length, lows.length, volumes.length, length]).size !== 1
    || length < 23
    || ![...opens, ...highs, ...lows, ...closes, ...volumes].every(finite)
  ) return null;
  const ranges = trueRanges(highs, lows, closes);
  let candidate: SharpDescriptor | null = null;
  for (let count = Math.min(5, length - 21); count >= 2; count -= 1) {
    const start = length - count;
    if (start < 21) continue;
    const bodies = closes.slice(start).map((close, index) => close - opens[start + index]!);
    const up = bodies.every((body) => body > 0);
    const down = bodies.every((body) => body < 0);
    if (!up && !down) continue;
    const referenceRanges = ranges.slice(start - 20, start);
    const referenceVolumes = volumes.slice(start - 20, start);
    const referenceAtr = mean(referenceRanges);
    const referenceVolumeMedian = median(referenceVolumes);
    if (!(referenceAtr > 1e-12) || referenceVolumeMedian < 0) continue;
    const aggregateBodyAtr = bodies.reduce((total, body) => total + Math.abs(body), 0) / referenceAtr;
    const aggregateRangeAtr = highs.slice(start).reduce(
      (total, high, index) => total + high - lows[start + index]!, 0
    ) / referenceAtr;
    const displacementAtr = Math.abs(closes[length - 1]! - opens[start]!) / referenceAtr;
    const efficiency = displacementAtr / Math.max(aggregateRangeAtr, 1e-12);
    if (
      bodies.some((body) => Math.abs(body) / referenceAtr < .35)
      || aggregateBodyAtr < 1.5
      || displacementAtr < 1.25
      || efficiency < .55
    ) continue;
    const referenceHighs = highs.slice(start - 20, start);
    const referenceLows = lows.slice(start - 20, start);
    const direction = up ? 'up' : 'down';
    candidate = {
      direction,
      consecutiveBars: count,
      referenceAtr,
      referenceVolumeMedian,
      aggregateBodyAtr,
      aggregateRangeAtr,
      aggregateVolumeRatio: mean(volumes.slice(start)) / Math.max(referenceVolumeMedian, 1e-12),
      displacementAtr,
      efficiency,
      breakoutPrior20: direction === 'up'
        ? closes[length - 1]! > Math.max(...referenceHighs)
        : closes[length - 1]! < Math.min(...referenceLows),
      preTrendAtr: (closes[start - 1]! - opens[start - 20]!) / referenceAtr,
      preCompressionRatio: mean(ranges.slice(Math.max(start - 5, 0), start)) / referenceAtr,
      eventStartIndex: start,
      eventEndIndex: length - 1
    };
    break;
  }
  if (!candidate) return null;
  if (requireFirstCrossing && length > 23 && detectCandlestickSharpTail(
    opens.slice(0, -1), highs.slice(0, -1), lows.slice(0, -1),
    closes.slice(0, -1), volumes.slice(0, -1), false
  )) return null;
  return candidate;
}

const sharpOutcome = (
  descriptor: SharpDescriptor,
  eventClose: number,
  futureHighs: readonly number[],
  futureLows: readonly number[],
  futureCloses: readonly number[]
): Pick<CandlestickSharpContextRow,
  'outcome' | 'favorableExcursionAtr' | 'adverseExcursionAtr'
  | 'closeDisplacementAtr' | 'firstPassage'> => {
  if (futureHighs.length !== 5 || futureLows.length !== 5 || futureCloses.length !== 5) {
    throw new Error('CANDLESTICK_SHARP_OUTCOME_HORIZON_INVALID');
  }
  const direction = descriptor.direction === 'up' ? 1 : -1;
  const favorable = futureHighs.map((high, index) => direction > 0
    ? (high - eventClose) / descriptor.referenceAtr
    : (eventClose - futureLows[index]!) / descriptor.referenceAtr);
  const adverse = futureHighs.map((high, index) => direction > 0
    ? (eventClose - futureLows[index]!) / descriptor.referenceAtr
    : (high - eventClose) / descriptor.referenceAtr);
  let firstPassage: CandlestickSharpContextRow['firstPassage'] = 'neither';
  for (let index = 0; index < 5; index += 1) {
    const continuation = favorable[index]! >= .75;
    const reversal = adverse[index]! >= .75;
    if (continuation && reversal) { firstPassage = 'ambiguous'; break; }
    if (continuation) { firstPassage = 'continuation'; break; }
    if (reversal) { firstPassage = 'reversal'; break; }
  }
  const outcome: CandlestickSharpContextRow['outcome'] =
    firstPassage === 'reversal' && descriptor.breakoutPrior20
      ? 'trap'
      : firstPassage === 'continuation'
        ? 'continuation'
        : firstPassage === 'reversal'
          ? 'reversal'
          : 'stalled';
  return {
    outcome,
    favorableExcursionAtr: Math.max(0, ...favorable),
    adverseExcursionAtr: Math.max(0, ...adverse),
    closeDisplacementAtr: direction
      * (futureCloses[4]! - eventClose) / descriptor.referenceAtr,
    firstPassage
  };
};

const checksumValue = (value: unknown): unknown => {
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) throw new Error('CANDLESTICK_SHARP_CHECKSUM_NONFINITE');
    const buffer = Buffer.allocUnsafe(8);
    buffer.writeDoubleBE(Object.is(value, -0) ? 0 : value);
    return `f64be:${buffer.toString('hex')}`;
  }
  if (Array.isArray(value)) return value.map(checksumValue);
  if (!value || typeof value !== 'object') return value;
  return Object.fromEntries(Object.entries(value as Record<string, unknown>)
    // Match Python json.dumps(sort_keys=True): Unicode code-point ordering,
    // not locale collation (notably for probability keys "-1", "0", "1").
    .sort(([left], [right]) => left < right ? -1 : left > right ? 1 : 0)
    .map(([key, item]) => [key, checksumValue(item)]));
};

export const candlestickSharpChecksum = (value: unknown): string => createHash('sha256')
  .update(stableChecksumJson(checksumValue(value)))
  .digest('hex');

const stableChecksumJson = (value: unknown): string => {
  if (value === null || typeof value !== 'object') return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(stableChecksumJson).join(',')}]`;
  const entries = Object.entries(value as Record<string, unknown>)
    .sort(([left], [right]) => left < right ? -1 : left > right ? 1 : 0);
  return `{${entries.map(([key, item]) =>
    `${JSON.stringify(key)}:${stableChecksumJson(item)}`).join(',')}}`;
};

const emptyCoverage = (eligibleSharpEvents: number): CandlestickSharpContext['opinionCoverage'] => ({
  status: 'not_queried',
  eligibleSharpEvents,
  queriedSharpEvents: 0,
  requestedEvents: 0,
  availableEvents: 0,
  missingEvents: 0,
  opinions: 0,
  researchShadow: 0,
  coordinatorReference: 0,
  decisionAvailable: 0,
  joinedAfterDecisionWithin60s: 0
});

const sampleStandardDeviation = (values: readonly number[]): number => {
  if (values.length < 2) return 0;
  const center = mean(values);
  return Math.sqrt(values.reduce((total, value) => total + (value - center) ** 2, 0)
    / (values.length - 1));
};

export function analyzeCandlestickSharpContext(
  rows: readonly CandlestickSharpContextRow[],
  featureNames: readonly string[]
): CandlestickSharpResearchAssociations {
  const ordered = [...rows].sort((left, right) =>
    Date.parse(left.decisionTimestamp) - Date.parse(right.decisionTimestamp));
  const days = new Set(ordered.map((row) => row.decisionTimestamp.slice(0, 10))).size;
  const split = Math.floor(ordered.length * .6);
  const earlier = ordered.slice(0, split);
  const recent = ordered.slice(split);
  const eligible = ordered.length >= 30 && days >= 3 && earlier.length >= 12 && recent.length >= 8;
  const effect = (
    cohort: readonly CandlestickSharpContextRow[],
    featureIndex: number
  ): number | null => {
    const continuation = cohort.filter((row) => row.outcome === 'continuation')
      .map((row) => row.unifiedContext.features[featureIndex]!)
      .filter(finite);
    const adverse = cohort.filter((row) => row.outcome === 'reversal' || row.outcome === 'trap')
      .map((row) => row.unifiedContext.features[featureIndex]!)
      .filter(finite);
    if (continuation.length < 4 || adverse.length < 4) return null;
    const scale = sampleStandardDeviation([...continuation, ...adverse]);
    if (!(scale > 1e-9)) return null;
    return (mean(continuation) - mean(adverse)) / scale;
  };
  const topStableFeatures = eligible
    ? featureNames.flatMap((feature, index) => {
      const earlierEffect = effect(earlier, index);
      const recentEffect = effect(recent, index);
      if (
        earlierEffect === null || recentEffect === null
        || Math.sign(earlierEffect) !== Math.sign(recentEffect)
        || Math.min(Math.abs(earlierEffect), Math.abs(recentEffect)) < .1
      ) return [];
      return [{
        feature,
        earlierStandardizedDifference: earlierEffect,
        recentStandardizedDifference: recentEffect,
        minimumAbsoluteEffect: Math.min(Math.abs(earlierEffect), Math.abs(recentEffect)),
        association: (recentEffect > 0
          ? 'higher_with_continuation'
          : 'higher_with_reversal_or_trap') as
            'higher_with_continuation' | 'higher_with_reversal_or_trap'
      }];
    }).sort((left, right) => right.minimumAbsoluteEffect - left.minimumAbsoluteEffect)
      .slice(0, 16)
    : [];
  const byAlgorithm = new Map<string, { observations: number; matched: number }>();
  for (const row of ordered) {
    if (row.outcome === 'stalled') continue;
    const eventDirection = row.direction === 'up' ? 1 : -1;
    const target = row.outcome === 'continuation' ? eventDirection : -eventDirection;
    for (const opinion of row.sameTimeOpinions) {
      if (opinion.prediction === 0) continue;
      const current = byAlgorithm.get(opinion.algorithm) ?? { observations: 0, matched: 0 };
      current.observations += 1;
      if (opinion.prediction === target) current.matched += 1;
      byAlgorithm.set(opinion.algorithm, current);
    }
  }
  const modelOpinionAssociations = [...byAlgorithm.entries()]
    .map(([algorithm, value]) => ({
      algorithm,
      observations: value.observations,
      matchedOutcomeDirection: value.matched,
      matchRate: value.matched / Math.max(value.observations, 1),
      sufficientEvidence: value.observations >= 12,
      availability: 'processing_window_association_only' as const
    }))
    .sort((left, right) => right.observations - left.observations || left.algorithm.localeCompare(right.algorithm))
    .slice(0, 16);
  return {
    contractVersion: 'candlestick-sharp-context-association-v1',
    observationalOnly: true,
    causalEffectClaimed: false,
    automaticFeatureOrExecutionMutation: false,
    executionAuthority: false,
    status: eligible ? 'evaluated' : 'insufficient_evidence',
    rows: ordered.length,
    distinctDays: days,
    earlierRows: earlier.length,
    recentRows: recent.length,
    target: 'continuation_vs_reversal_or_trap',
    topStableFeatures,
    modelOpinionAssociations
  };
}

export function mineCandlestickSharpContext(
  rawSymbol: string,
  windows: readonly SharpCandleWindow[],
  supervision: SharpUnifiedSupervision
): CandlestickSharpContext {
  const symbol = rawSymbol.trim().toUpperCase();
  if (
    !symbol || supervision.trainingSymbol.trim().toUpperCase() !== symbol
    || supervision.horizonMinutes !== 5 || supervision.featureCount !== 242
    || supervision.featureNames.length !== supervision.featureCount
  ) throw new Error('CANDLESTICK_SHARP_SUPERVISION_CONTRACT_INVALID');
  const supervisionByKey = new Map(supervision.rows.map((row) => [
    `${row.sourceWindowId}:${row.decisionTimestamp}`, row
  ]));
  const seen = new Set<string>();
  const rows: CandlestickSharpContextRow[] = [];
  for (const window of windows) {
    if (window.symbol.trim().toUpperCase() !== symbol) continue;
    const length = window.timestamps.length;
    if (
      new Set([
        length, window.opens.length, window.highs.length, window.lows.length,
        window.closes.length, window.tickVolumes.length
      ]).size !== 1
    ) continue;
    const clocks = window.timestamps.map((value) => Date.parse(value));
    if (clocks.some((value) => !Number.isFinite(value))) continue;
    const sourceWindowId = `${symbol}:m1:start_pos:${window.sourceStartPosition ?? 0}`;
    for (let end = 63; end + 5 < length; end += 1) {
      const contextStart = end - 63;
      let contiguous = true;
      for (let index = contextStart + 1; index <= end + 5; index += 1) {
        if (clocks[index]! - clocks[index - 1]! !== 60_000) { contiguous = false; break; }
      }
      if (!contiguous) continue;
      const descriptor = detectCandlestickSharpTail(
        window.opens.slice(contextStart, end + 1),
        window.highs.slice(contextStart, end + 1),
        window.lows.slice(contextStart, end + 1),
        window.closes.slice(contextStart, end + 1),
        window.tickVolumes.slice(contextStart, end + 1)
      );
      if (!descriptor) continue;
      const decisionTimestamp = new Date(clocks[end]! + 60_000).toISOString();
      const key = `${sourceWindowId}:${decisionTimestamp}`;
      const unified = supervisionByKey.get(key);
      if (!unified || seen.has(key) || unified.features.length !== supervision.featureCount
        || !unified.features.every(finite)) continue;
      const absoluteEventStart = contextStart + descriptor.eventStartIndex;
      const outcome = sharpOutcome(
        descriptor,
        window.closes[end]!,
        window.highs.slice(end + 1, end + 6),
        window.lows.slice(end + 1, end + 6),
        window.closes.slice(end + 1, end + 6)
      );
      seen.add(key);
      rows.push({
        sourceWindowId,
        eventStartTimestamp: new Date(clocks[absoluteEventStart]!).toISOString(),
        eventEndTimestamp: new Date(clocks[end]!).toISOString(),
        decisionTimestamp,
        availableAt: decisionTimestamp,
        direction: descriptor.direction,
        consecutiveBars: descriptor.consecutiveBars,
        referenceAtr: descriptor.referenceAtr,
        referenceVolumeMedian: descriptor.referenceVolumeMedian,
        aggregateBodyAtr: descriptor.aggregateBodyAtr,
        aggregateRangeAtr: descriptor.aggregateRangeAtr,
        aggregateVolumeRatio: descriptor.aggregateVolumeRatio,
        displacementAtr: descriptor.displacementAtr,
        efficiency: descriptor.efficiency,
        breakoutPrior20: descriptor.breakoutPrior20,
        preTrendAtr: descriptor.preTrendAtr,
        preCompressionRatio: descriptor.preCompressionRatio,
        outcomeMaturityAt: new Date(clocks[end]! + 6 * 60_000).toISOString(),
        ...outcome,
        unifiedContext: {
          contractVersion: 'exact-unified-context-at-sharp-decision-v1',
          datasetVersion: supervision.datasetVersion,
          manifestId: supervision.manifestId,
          sourceWindowId: unified.unifiedSourceWindowId,
          sourceWindowTemporalRole: unified.sourceWindowTemporalRole,
          stateVersion: supervision.stateVersion,
          featureSetVersion: supervision.featureSetVersion,
          featureCount: supervision.featureCount,
          labelContractVersion: supervision.labelContractVersion,
          fillPolicy: supervision.fillPolicy,
          costModelVersion: supervision.costModelVersion,
          horizonMinutes: supervision.horizonMinutes,
          labelMaturityAt: unified.labelMaturityAt,
          labelDirection: unified.labelDirection,
          longReturn: unified.longReturn,
          shortReturn: unified.shortReturn,
          transactionCost: unified.transactionCost,
          decisionPrice: unified.price,
          riskDistance: unified.riskDistance,
          targetDistance: unified.targetDistance,
          minimumRiskReward: unified.minimumRiskReward,
          features: [...unified.features]
        },
        sameTimeOpinions: []
      });
    }
  }
  rows.sort((left, right) => Date.parse(left.decisionTimestamp) - Date.parse(right.decisionTimestamp)
    || left.sourceWindowId.localeCompare(right.sourceWindowId));
  const withoutChecksum: Omit<CandlestickSharpContext, 'contextChecksum'> = {
    contractVersion: CANDLESTICK_SHARP_CONTEXT_CONTRACT_VERSION,
    contextChecksumContractVersion: CANDLESTICK_SHARP_CHECKSUM_CONTRACT_VERSION,
    definitionVersion: CANDLESTICK_SHARP_DEFINITION_VERSION,
    featureContractVersion: CANDLESTICK_SHARP_FEATURE_CONTRACT_VERSION,
    opinionAssociationContractVersion: HISTORICAL_PREQUENTIAL_OPINIONS_CONTRACT_VERSION,
    symbol,
    timeframe: 'M1',
    pointInTimeSafe: true,
    maturedRowsOnly: true,
    researchOnly: true,
    executionAuthority: false,
    unifiedFeatureNames: [...supervision.featureNames],
    opinionCoverage: emptyCoverage(rows.length),
    researchAssociations: analyzeCandlestickSharpContext(rows, supervision.featureNames),
    rows
  };
  return { ...withoutChecksum, contextChecksum: candlestickSharpChecksum(withoutChecksum) };
}

const boundedString = (value: unknown, maximum = 240): string | null => {
  const result = typeof value === 'string' ? value.trim() : '';
  return result && result.length <= maximum ? result : null;
};

const normalizedOpinion = (
  raw: unknown,
  decisionTimestamp: string
): HistoricalPrequentialOpinion | null => {
  if (!raw || typeof raw !== 'object') return null;
  const value = raw as Record<string, unknown>;
  const availableAt = boundedString(value.availableAt);
  const availableMs = Date.parse(availableAt ?? '');
  const decisionMs = Date.parse(decisionTimestamp);
  const delay = finite(value.processingDelayMs) ? value.processingDelayMs : Number.NaN;
  const probabilities = value.probabilities && typeof value.probabilities === 'object'
    ? value.probabilities as Record<string, unknown> : {};
  const down = probabilities['-1'];
  const flat = probabilities['0'];
  const up = probabilities['1'];
  const lineageValue = value.lineage && typeof value.lineage === 'object'
    ? value.lineage as Record<string, unknown> : {};
  const sourceRole = value.sourceRole;
  const prediction = value.prediction;
  const confidence = value.confidence;
  if (
    !availableAt || availableMs < decisionMs || availableMs > decisionMs + 60_000
    || delay !== availableMs - decisionMs
    || !['research_shadow', 'coordinator_reference'].includes(String(sourceRole))
    || ![-1, 0, 1].includes(Number(prediction))
    || !finite(confidence) || confidence < 0 || confidence > 1
    || !finite(down) || !finite(flat) || !finite(up)
    || down < 0 || flat < 0 || up < 0 || Math.abs(down + flat + up - 1) > 1e-6
    || value.feedbackEligible !== true
  ) return null;
  const requiredLineage = [
    'stateVersion', 'featureSetVersion', 'labelContractVersion', 'fillPolicy', 'costModelVersion'
  ].map((key) => boundedString(lineageValue[key]));
  const modelVersion = boundedString(value.modelVersion);
  const modelType = boundedString(value.modelType);
  const algorithm = boundedString(value.algorithm);
  const horizon = boundedString(value.horizon);
  if (!modelVersion || !modelType || !algorithm || !requiredLineage.every(Boolean)
    || !['5m', '15m', '30m'].includes(horizon ?? '')) return null;
  return {
    availableAt,
    processingDelayMs: delay,
    sourceRole: sourceRole as HistoricalPrequentialOpinion['sourceRole'],
    modelVersion,
    modelType,
    algorithm,
    architecture: boundedString(value.architecture),
    horizon: horizon as HistoricalPrequentialOpinion['horizon'],
    prediction: Number(prediction) as -1 | 0 | 1,
    confidence,
    probabilities: { '-1': down, '0': flat, '1': up },
    lineage: {
      stateVersion: requiredLineage[0]!,
      featureSetVersion: requiredLineage[1]!,
      labelContractVersion: requiredLineage[2]!,
      fillPolicy: requiredLineage[3]!,
      costModelVersion: requiredLineage[4]!,
      bundleId: boundedString(lineageValue.bundleId),
      source: boundedString(lineageValue.source),
      modelStatus: boundedString(lineageValue.modelStatus)
    },
    researchOnly: value.researchOnly === true,
    feedbackEligible: true,
    executionEligible: value.executionEligible === true,
    decisionAvailable: delay <= 0,
    associationOnly: delay > 0
  };
};

export function parseHistoricalOpinionEnvelope(
  raw: unknown,
  expectedSymbol: string,
  expectedTimestamps: readonly string[]
): HistoricalOpinionEnvelope {
  if (!raw || typeof raw !== 'object') throw new Error('HISTORICAL_OPINIONS_ENVELOPE_INVALID');
  const value = raw as Record<string, unknown>;
  const query = value.query && typeof value.query === 'object'
    ? value.query as Record<string, unknown> : {};
  const expected = [...expectedTimestamps].sort();
  const observed = Array.isArray(query.timestamps)
    ? query.timestamps.filter((item): item is string => typeof item === 'string').sort() : [];
  if (
    value.contractVersion !== HISTORICAL_PREQUENTIAL_OPINIONS_CONTRACT_VERSION
    || value.pointInTimeSafe !== true || value.complete !== true
    || value.executionAuthority !== false
    || String(query.symbol ?? '').toUpperCase() !== expectedSymbol.toUpperCase()
    || query.timeframe !== 'M1'
    || JSON.stringify(observed) !== JSON.stringify(expected)
    || !Array.isArray(value.events)
  ) throw new Error('HISTORICAL_OPINIONS_CONTRACT_MISMATCH');
  const eventMap = new Map<string, HistoricalOpinionEnvelope['events'][number]>();
  for (const rawEvent of value.events) {
    if (!rawEvent || typeof rawEvent !== 'object') continue;
    const event = rawEvent as Record<string, unknown>;
    const decisionTimestamp = boundedString(event.decisionTimestamp);
    if (!decisionTimestamp || !expected.includes(decisionTimestamp) || eventMap.has(decisionTimestamp)) continue;
    const opinions = Array.isArray(event.opinions)
      ? event.opinions.map((item) => normalizedOpinion(item, decisionTimestamp))
        .filter((item): item is HistoricalPrequentialOpinion => item !== null).slice(0, 32)
      : [];
    eventMap.set(decisionTimestamp, {
      decisionTimestamp,
      status: opinions.length ? 'available' : 'missing',
      opinions
    });
  }
  const events = expected.map((decisionTimestamp) => eventMap.get(decisionTimestamp) ?? ({
    decisionTimestamp, status: 'missing' as const, opinions: []
  }));
  const opinions = events.flatMap((event) => event.opinions);
  return {
    contractVersion: HISTORICAL_PREQUENTIAL_OPINIONS_CONTRACT_VERSION,
    pointInTimeSafe: true,
    complete: true,
    executionAuthority: false,
    query: { symbol: expectedSymbol.toUpperCase(), timeframe: 'M1', timestamps: expected },
    events,
    coverage: {
      requestedEvents: expected.length,
      availableEvents: events.filter((event) => event.opinions.length > 0).length,
      missingEvents: events.filter((event) => event.opinions.length === 0).length,
      opinions: opinions.length,
      researchShadow: opinions.filter((item) => item.sourceRole === 'research_shadow').length,
      coordinatorReference: opinions.filter((item) => item.sourceRole === 'coordinator_reference').length,
      decisionAvailable: opinions.filter((item) => item.decisionAvailable).length,
      joinedAfterDecisionWithin60s: opinions.filter((item) => item.associationOnly).length
    }
  };
}

export function attachHistoricalOpinions(
  context: CandlestickSharpContext,
  envelopes: readonly HistoricalOpinionEnvelope[],
  queriedSharpEvents: number
): CandlestickSharpContext {
  const opinions = new Map(envelopes.flatMap((envelope) => envelope.events)
    .map((event) => [event.decisionTimestamp, event.opinions] as const));
  const coverage = envelopes.reduce<HistoricalOpinionEnvelope['coverage']>((total, envelope) => ({
    requestedEvents: total.requestedEvents + envelope.coverage.requestedEvents,
    availableEvents: total.availableEvents + envelope.coverage.availableEvents,
    missingEvents: total.missingEvents + envelope.coverage.missingEvents,
    opinions: total.opinions + envelope.coverage.opinions,
    researchShadow: total.researchShadow + envelope.coverage.researchShadow,
    coordinatorReference: total.coordinatorReference + envelope.coverage.coordinatorReference,
    decisionAvailable: total.decisionAvailable + envelope.coverage.decisionAvailable,
    joinedAfterDecisionWithin60s: total.joinedAfterDecisionWithin60s
      + envelope.coverage.joinedAfterDecisionWithin60s
  }), {
    requestedEvents: 0, availableEvents: 0, missingEvents: 0, opinions: 0,
    researchShadow: 0, coordinatorReference: 0, decisionAvailable: 0,
    joinedAfterDecisionWithin60s: 0
  });
  const withoutChecksum: Omit<CandlestickSharpContext, 'contextChecksum'> = {
    ...context,
    rows: context.rows.map((row) => ({
      ...row,
      sameTimeOpinions: opinions.get(row.decisionTimestamp) ?? []
    })),
    opinionCoverage: {
      ...coverage,
      status: queriedSharpEvents <= 0
        ? 'not_queried'
        : coverage.requestedEvents < queriedSharpEvents
          ? 'partial'
          : coverage.availableEvents > 0
            ? 'available'
            : 'unavailable',
      eligibleSharpEvents: context.rows.length,
      queriedSharpEvents
    },
    researchAssociations: analyzeCandlestickSharpContext(
      context.rows.map((row) => ({
        ...row,
        sameTimeOpinions: opinions.get(row.decisionTimestamp) ?? []
      })),
      context.unifiedFeatureNames
    )
  };
  delete (withoutChecksum as Partial<CandlestickSharpContext>).contextChecksum;
  return { ...withoutChecksum, contextChecksum: candlestickSharpChecksum(withoutChecksum) };
}

export function summarizeCandlestickSharpContext(context: CandlestickSharpContext): Record<string, unknown> {
  const byOutcome = Object.fromEntries(
    ['continuation', 'reversal', 'trap', 'stalled'].map((outcome) => [
      outcome, context.rows.filter((row) => row.outcome === outcome).length
    ])
  );
  return {
    symbol: context.symbol,
    rows: context.rows.length,
    periodStart: context.rows[0]?.decisionTimestamp ?? null,
    periodEnd: context.rows.at(-1)?.decisionTimestamp ?? null,
    up: context.rows.filter((row) => row.direction === 'up').length,
    down: context.rows.filter((row) => row.direction === 'down').length,
    outcomes: byOutcome,
    opinionCoverage: context.opinionCoverage,
    researchAssociations: context.researchAssociations,
    contextChecksum: context.contextChecksum,
    pointInTimeSafe: true,
    researchOnly: true,
    executionAuthority: false
  };
}

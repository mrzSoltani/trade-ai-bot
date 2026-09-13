type UnknownRecord = Record<string, any>;

export type ExpertCapabilityStatus =
  | 'ready'
  | 'research'
  | 'blocked_by_data'
  | 'blocked_by_dependency';

export type ExpertPortfolioInput = {
  predictions?: UnknownRecord[];
  artifacts?: UnknownRecord[];
  policies?: UnknownRecord[];
  decisions?: UnknownRecord[];
  specialistSnapshot?: UnknownRecord | null;
  foundationHistoricalSnapshot?: UnknownRecord | null;
  now?: Date;
  runtime?: {
    coordinatorExecutionConfigured?: boolean;
    configuredMode?: string;
    liveTradingEnabled?: boolean;
    currentBundleStatusObserved?: boolean;
    currentApprovedBundleAvailable?: boolean;
    currentExecutionEligible?: boolean;
    currentInferenceMode?: string | null;
    currentBundleBlockReasons?: string[];
  };
};

type ExpertId =
  | 'lightgbm_coordinator'
  | 'tabm'
  | 'causal_tcn'
  | 'causal_ssm'
  | 'patchtst'
  | 'chronos_foundation'
  | 'kronos_financial_foundation'
  | 'timesfm_foundation'
  | 'diffusion_scenarios'
  | 'cross_asset_gnn'
  | 'candlestick_vision'
  | 'offline_cql';

type NormalizedPrediction = {
  expertId: ExpertId;
  expertLineageKey: string;
  algorithm: string;
  modelVersion: string;
  symbol: string;
  horizon: string;
  regime: string;
  task: 'directional_entry';
  outcomeContract: string;
  feedbackContractVersion: string;
  labelContractVersion: string;
  stateVersion: string;
  featureSetVersion: string;
  fillPolicy: string;
  costModelVersion: string;
  timestamp: Date;
  maturedAt: Date;
  decisionKey: string;
  prediction: -1 | 0 | 1;
  actual: -1 | 0 | 1;
  probabilities: Record<'-1' | '0' | '1', number>;
  directionalReturn: number;
};

type EvidenceMetrics = {
  maturePredictions: number;
  activePredictions: number;
  independentDecisions: number;
  independentDays: number;
  activeHitRate: number | null;
  netDirectionalReturn: number | null;
  averageDirectionalReturn: number | null;
  brierScore: number | null;
  lastEvidenceAt: string | null;
};

type RouterCandidate = {
  expertId: ExpertId;
  expertLineageKey: string;
  rows: NormalizedPrediction[];
  evidence: EvidenceMetrics;
  eligible: boolean;
  demoColdStartEligible: boolean;
  score: number | null;
  demoColdStartScore: number | null;
  reasons: string[];
  demoColdStartReasons: string[];
  drift: ReturnType<typeof performanceDrift>;
};

const EXPERT_PORTFOLIO_CONTRACT = 'algorithm-expert-portfolio-v2' as const;
const ROUTER_CONTRACT = 'bounded-demo-advisory-algorithm-moe-v2' as const;
const CONFORMAL_CONTRACT = 'adaptive-prequential-conformal-shadow-v1' as const;
export const COORDINATOR_EXPERT_ROUTER_MATERIALIZATION_CONTRACT =
  'coordinator-expert-router-materialization-v1' as const;

const TARGET_COVERAGE = .90;
const ROUTER_MIN_LABELED = 48;
const ROUTER_MIN_ACTIVE = 24;
const ROUTER_MIN_DAYS = 3;
const ROUTER_FRESHNESS_DAYS = 14;
const ROUTER_MONTH_DAYS = 30;
const ROUTER_FIXED_SHARE = .10;
const ROUTER_FLOOR_WEIGHT = .05;
const ROUTER_MAX_WEIGHT = .60;
const DEMO_COLD_START_MIN_LABELED = 12;
const DEMO_COLD_START_MIN_ACTIVE = 6;
const DEMO_COLD_START_MIN_DAYS = 2;
const DEMO_COLD_START_MAX_EXPERT_WEIGHT = .03;
const DEMO_FULL_MAX_EXPERT_WEIGHT = .10;
const DEMO_MAX_TOTAL_EXPERT_WEIGHT = .15;
const ROUTER_HISTORY_MAX_POINTS = 14;
const CONFORMAL_MIN_CALIBRATION = 30;
const CONFORMAL_MIN_EVALUATION = 20;
const CONFORMAL_WINDOW = 250;
const CONFORMAL_GAMMA = .01;

const finite = (value: unknown): number | null => {
  const numeric = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(numeric) ? numeric : null;
};

const boundedProbability = (value: unknown): number | null => {
  const numeric = finite(value);
  return numeric !== null && numeric >= 0 && numeric <= 1 ? numeric : null;
};

const record = (value: unknown): UnknownRecord =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as UnknownRecord
    : {};

const normalizedText = (value: unknown): string =>
  String(value ?? '').trim().toLowerCase();

const iso = (value: unknown): string | null => {
  const parsed = new Date(String(value ?? ''));
  return Number.isFinite(parsed.getTime()) ? parsed.toISOString() : null;
};

const newestIso = (values: Array<string | null>): string | null => {
  const timestamps = values
    .flatMap((value) => value ? [new Date(value).getTime()] : [])
    .filter(Number.isFinite);
  return timestamps.length ? new Date(Math.max(...timestamps)).toISOString() : null;
};

export function marketSessionAt(value: Date): string {
  const hour = value.getUTCHours();
  if (hour >= 12 && hour < 16) return 'london_new_york_overlap';
  if (hour >= 7 && hour < 12) return 'london';
  if (hour >= 16 && hour < 21) return 'new_york';
  if (hour < 7) return 'asia';
  return 'off_session';
}

const canonicalExpert = (value: unknown): ExpertId | null => {
  const algorithm = normalizedText(value).replace(/[\s-]+/g, '_');
  if (!algorithm) return null;
  if (algorithm.includes('patchtst')) return 'patchtst';
  if (algorithm.includes('causal_ssm') || algorithm === 'ssm') return 'causal_ssm';
  if (
    algorithm.includes('temporal_cnn')
    || algorithm.includes('causal_tcn')
    || algorithm === 'tcn'
  ) return 'causal_tcn';
  if (algorithm.includes('tabm')) return 'tabm';
  if (
    algorithm.includes('diffusion')
    || algorithm.includes('ridge_denoiser_ddpm')
  ) return 'diffusion_scenarios';
  if (
    algorithm.includes('cross_asset_gnn')
    || algorithm.includes('cross_asset_sgc')
  ) return 'cross_asset_gnn';
  if (
    algorithm.includes('candlestick_vision')
    || algorithm.includes('candle_patch_attention')
  ) return 'candlestick_vision';
  if (
    algorithm.includes('offline_cql')
    || algorithm.includes('discrete_cql')
    || algorithm.includes('terminal_contextual_cql')
  ) return 'offline_cql';
  if (algorithm.includes('timesfm')) return 'timesfm_foundation';
  // Kronos is a financial K-line foundation model and is not an alias for
  // Amazon Chronos. Keep this branch explicit and before the Chronos branch so
  // provider/model-family strings can never merge their evidence.
  if (algorithm.includes('kronos')) return 'kronos_financial_foundation';
  if (algorithm.includes('chronos')) return 'chronos_foundation';
  if (algorithm.includes('lightgbm')) return 'lightgbm_coordinator';
  return null;
};

const artifactExpert = (artifact: UnknownRecord): ExpertId | null => {
  const architecture = record(artifact.architecture);
  return canonicalExpert(
    artifact.algorithm
    ?? architecture.id
    ?? architecture.name
    ?? architecture.type
    ?? architecture.architecture
  );
};

const predictionExpert = (
  prediction: UnknownRecord,
  artifactByVersion: Map<string, UnknownRecord>
): ExpertId | null => {
  const metadata = record(prediction.metadata);
  const artifact = artifactByVersion.get(String(prediction.modelVersion ?? ''));
  return canonicalExpert(
    metadata.algorithm
    ?? metadata.source
    ?? artifact?.algorithm
    ?? record(artifact?.architecture).id
  );
};

const contractText = (value: unknown, maximum = 200): string | null => {
  const text = String(value ?? '').trim();
  return text
    && text.length <= maximum
    && /^[A-Za-z0-9_.:+/-]+$/.test(text)
    ? text
    : null;
};

const horizonMilliseconds = (horizon: string): number | null => {
  const match = horizon.match(/^(\d+)([mhd])$/);
  if (!match) return null;
  const count = Number.parseInt(match[1]!, 10);
  const unit = match[2] === 'm'
    ? 60_000
    : match[2] === 'h'
      ? 3_600_000
      : 86_400_000;
  const value = count * unit;
  return Number.isSafeInteger(value) && value > 0 ? value : null;
};

const normalizedDirection = (value: unknown): -1 | 0 | 1 | null => {
  const numeric = finite(value);
  return numeric === -1 || numeric === 0 || numeric === 1 ? numeric : null;
};

const predictionHorizon = (prediction: UnknownRecord): string | null => {
  const explicit = normalizedText(prediction.horizon);
  if (/^\d+[mhd]$/.test(explicit)) return explicit;
  const modelType = normalizedText(prediction.modelType);
  const match = modelType.match(/_(\d+)([mhd])$/);
  return match ? `${match[1]}${match[2]}` : null;
};

const predictionProbabilities = (
  prediction: UnknownRecord
): Record<'-1' | '0' | '1', number> | null => {
  const probabilities = record(prediction.probabilities);
  const down = boundedProbability(
    prediction.probabilityDown ?? probabilities['-1']
  );
  const flat = boundedProbability(
    prediction.probabilityNoTrade ?? probabilities['0']
  );
  const up = boundedProbability(
    prediction.probabilityUp ?? probabilities['1']
  );
  if (down === null || flat === null || up === null) return null;
  const total = down + flat + up;
  if (!(total > 0) || Math.abs(total - 1) > .08) return null;
  return {
    '-1': down / total,
    '0': flat / total,
    '1': up / total
  };
};

const normalizePredictions = (
  predictions: UnknownRecord[],
  artifacts: UnknownRecord[]
): NormalizedPrediction[] => {
  const artifactByVersion = new Map(
    artifacts.map((item) => [String(item.modelVersion ?? ''), item])
  );
  const normalized: NormalizedPrediction[] = [];
  for (const prediction of predictions) {
    const outcome = record(prediction.realizedOutcome);
    const metadata = record(prediction.metadata);
    if (normalizedText(outcome.status) !== 'labeled') continue;
    // Fail closed: a producer must explicitly opt this forecast into shared
    // feedback. Legacy rows with an omitted flag remain visible elsewhere but
    // can never acquire Router weight.
    if (metadata.feedbackEligible !== true) continue;
    const artifact = artifactByVersion.get(String(prediction.modelVersion ?? ''));
    const expertId = predictionExpert(prediction, artifactByVersion);
    const timestamp = new Date(String(prediction.timestamp ?? ''));
    const maturedAt = new Date(String(outcome.maturedAt ?? ''));
    const horizon = predictionHorizon(prediction);
    const predicted = normalizedDirection(
      outcome.predictedDirection ?? prediction.prediction
    );
    const actual = normalizedDirection(outcome.actualDirection);
    const probabilities = predictionProbabilities(prediction);
    const directionalReturn = finite(outcome.directionalReturn);
    const feedbackContractVersion = contractText(outcome.feedbackContractVersion);
    const metadataLabelContract = contractText(metadata.labelContractVersion);
    const outcomeLabelContract = contractText(outcome.labelContractVersion);
    if (
      expertId === null
      || !Number.isFinite(timestamp.getTime())
      || !Number.isFinite(maturedAt.getTime())
      || maturedAt.getTime() < timestamp.getTime()
      || horizon === null
      || horizonMilliseconds(horizon) === null
      || predicted === null
      || actual === null
      || probabilities === null
      || directionalReturn === null
      || feedbackContractVersion === null
      || metadataLabelContract === null
      || outcomeLabelContract === null
      || metadataLabelContract !== outcomeLabelContract
    ) continue;
    const symbol = String(prediction.symbol ?? '').trim().toUpperCase();
    if (!symbol) continue;
    const modelVersion = contractText(prediction.modelVersion, 240);
    if (modelVersion === null) continue;
    const algorithm = contractText(
      metadata.algorithm
      ?? metadata.source
      ?? artifact?.algorithm
      ?? record(artifact?.architecture).id
    )?.toLowerCase() ?? null;
    if (algorithm === null) continue;
    const firstPassage = feedbackContractVersion.includes('first_passage');
    const fillPolicy = contractText(metadata.fillPolicy)
      ?? (!firstPassage ? 'completed_candle_close_to_horizon_close_v1' : null);
    const explicitCost = finite(metadata.transactionCostReturn ?? metadata.edgeReturn);
    const costModelVersion = contractText(metadata.costModelVersion)
      ?? (!firstPassage && explicitCost !== null && explicitCost >= 0
        ? 'explicit_per_prediction_transaction_cost_v1'
        : null);
    if (fillPolicy === null || costModelVersion === null) continue;
    const stateVersion = contractText(metadata.stateVersion ?? artifact?.stateVersion)
      ?? `artifact_${modelVersion}`;
    const featureSetVersion = contractText(
      metadata.featureSetVersion
      ?? artifact?.featureSetVersion
      ?? metadata.inputContractVersion
      ?? metadata.contractVersion
      ?? record(artifact?.architecture).id
    ) ?? `artifact_${modelVersion}`;
    const task = normalizedText(metadata.task || 'directional_entry');
    if (task !== 'directional_entry') continue;
    const outcomeContract = [
      feedbackContractVersion,
      metadataLabelContract,
      fillPolicy,
      costModelVersion
    ].join(':');
    const expertLineageKey = [
      expertId,
      algorithm,
      stateVersion,
      featureSetVersion,
      metadataLabelContract,
      fillPolicy,
      costModelVersion,
      feedbackContractVersion
    ].map(encodeURIComponent).join(':');
    // Consecutive one-minute forecasts for a five-minute target overlap and
    // are not independent. Bucket them by their exact horizon contract.
    const horizonMs = horizonMilliseconds(horizon)!;
    const independentAt = Math.floor(timestamp.getTime() / horizonMs) * horizonMs;
    const decisionKey = `${symbol}:${new Date(independentAt).toISOString()}:${horizon}`;
    normalized.push({
      expertId,
      expertLineageKey,
      algorithm,
      modelVersion,
      symbol,
      horizon,
      regime: marketSessionAt(timestamp),
      task: 'directional_entry',
      outcomeContract,
      feedbackContractVersion,
      labelContractVersion: metadataLabelContract,
      stateVersion,
      featureSetVersion,
      fillPolicy,
      costModelVersion,
      timestamp,
      maturedAt,
      decisionKey,
      prediction: predicted,
      actual,
      probabilities,
      directionalReturn
    });
  }
  // Compatible retrains of one algorithm can emit the same decision. Treat
  // that as one prequential observation, never as independent evidence.
  const unique = new Map<string, NormalizedPrediction>();
  for (const row of normalized.sort(
    (left, right) => left.timestamp.getTime() - right.timestamp.getTime()
  )) {
    const key = [
      row.expertLineageKey,
      row.outcomeContract,
      row.decisionKey
    ].join(':');
    if (!unique.has(key)) unique.set(key, row);
  }
  return [...unique.values()];
};

const evidenceMetrics = (rows: NormalizedPrediction[]): EvidenceMetrics => {
  const active = rows.filter((row) => row.prediction !== 0);
  const correct = active.filter((row) => row.prediction === row.actual).length;
  const netDirectionalReturn = active.length
    ? active.reduce((sum, row) => sum + row.directionalReturn, 0)
    : null;
  const brier = rows.length
    ? rows.reduce((sum, row) => {
        const labels: Array<-1 | 0 | 1> = [-1, 0, 1];
        return sum + labels.reduce<number>(
          (inner, label) => inner
            + ((row.probabilities[String(label) as '-1' | '0' | '1']
              - (row.actual === label ? 1 : 0)) ** 2),
          0
        ) / labels.length;
      }, 0) / rows.length
    : null;
  return {
    maturePredictions: rows.length,
    activePredictions: active.length,
    independentDecisions: new Set(rows.map((row) => row.decisionKey)).size,
    independentDays: new Set(rows.map(
      (row) => row.timestamp.toISOString().slice(0, 10)
    )).size,
    activeHitRate: active.length ? correct / active.length : null,
    netDirectionalReturn,
    averageDirectionalReturn:
      active.length && netDirectionalReturn !== null
        ? netDirectionalReturn / active.length
        : null,
    brierScore: brier,
    lastEvidenceAt: rows.length
      ? new Date(Math.max(...rows.map((row) => row.maturedAt.getTime()))).toISOString()
      : null
  };
};

const evidenceWindows = (
  rows: NormalizedPrediction[],
  now: Date,
  expertId?: ExpertId
) => {
  const resolvedExpert = expertId ?? rows[0]?.expertId;
  const window = (days: number) => {
    const selected = rows.filter(
    (row) => now.getTime() - row.timestamp.getTime() <= days * 86_400_000
      && row.timestamp.getTime() <= now.getTime()
      && row.maturedAt.getTime() <= now.getTime()
    );
    const metrics = evidenceMetrics(selected);
    if (!resolvedExpert) return { ...metrics, eligible: false, score: null, reasons: ['NO_EXPERT_EVIDENCE'] };
    const diagnostic = routerCandidate(resolvedExpert, selected, now);
    return {
      ...metrics,
      eligible: diagnostic.eligible,
      score: diagnostic.score,
      reasons: diagnostic.reasons
    };
  };
  return { day: window(1), week: window(7), month: window(30) };
};

const wilsonLowerBound = (successes: number, count: number): number => {
  if (!(count > 0)) return 0;
  const z = 1.96;
  const rate = successes / count;
  const denominator = 1 + (z * z / count);
  const centre = rate + (z * z / (2 * count));
  const margin = z * Math.sqrt(
    (rate * (1 - rate) / count) + (z * z / (4 * count * count))
  );
  return Math.max(0, (centre - margin) / denominator);
};

function performanceDrift(rows: NormalizedPrediction[], now: Date) {
  const ageDays = (row: NormalizedPrediction) =>
    (now.getTime() - row.timestamp.getTime()) / 86_400_000;
  const recent = evidenceMetrics(rows.filter((row) => {
    const age = ageDays(row);
    return age >= 0 && age <= 7;
  }));
  const previous = evidenceMetrics(rows.filter((row) => {
    const age = ageDays(row);
    return age > 7 && age <= 14;
  }));
  if (
    recent.activePredictions < 8
    || previous.activePredictions < 8
    || recent.activeHitRate === null
    || previous.activeHitRate === null
  ) return {
    status: 'insufficient_evidence' as const,
    activeHitRateDelta: null,
    averageDirectionalReturnDelta: null,
    scoreMultiplier: 1
  };
  const hitDelta = recent.activeHitRate - previous.activeHitRate;
  const returnDelta = recent.averageDirectionalReturn !== null
    && previous.averageDirectionalReturn !== null
      ? recent.averageDirectionalReturn - previous.averageDirectionalReturn
      : null;
  // Drift can only shrink a score gradually. It never deletes accumulated
  // evidence or creates a positive bonus from one recent lucky batch.
  const hitPenalty = Math.min(.35, Math.max(0, -hitDelta));
  const returnPenalty = returnDelta !== null && returnDelta < 0 ? .10 : 0;
  return {
    status: 'available' as const,
    activeHitRateDelta: hitDelta,
    averageDirectionalReturnDelta: returnDelta,
    scoreMultiplier: Math.max(.50, 1 - hitPenalty - returnPenalty)
  };
}

const routerCandidate = (
  expertId: ExpertId,
  rows: NormalizedPrediction[],
  now: Date
): RouterCandidate => {
  const evidence = evidenceMetrics(rows);
  const drift = performanceDrift(rows, now);
  const reasons: string[] = [];
  const demoColdStartReasons: string[] = [];
  const expertLineageKey = rows[0]?.expertLineageKey ?? `${expertId}:missing_lineage`;
  if (evidence.maturePredictions < ROUTER_MIN_LABELED) {
    reasons.push('MATURE_PREQUENTIAL_PREDICTIONS_BELOW_MINIMUM');
  }
  if (evidence.activePredictions < ROUTER_MIN_ACTIVE) {
    reasons.push('ACTIVE_PREQUENTIAL_PREDICTIONS_BELOW_MINIMUM');
  }
  if (evidence.independentDays < ROUTER_MIN_DAYS) {
    reasons.push('INDEPENDENT_EVIDENCE_DAYS_BELOW_MINIMUM');
  }
  const evidenceAgeDays = evidence.lastEvidenceAt
    ? (now.getTime() - new Date(evidence.lastEvidenceAt).getTime()) / 86_400_000
    : Number.POSITIVE_INFINITY;
  if (evidenceAgeDays > ROUTER_FRESHNESS_DAYS) {
    reasons.push('PREQUENTIAL_EVIDENCE_STALE');
  }
  if (
    evidence.netDirectionalReturn === null
    || evidence.netDirectionalReturn <= 0
  ) reasons.push('NET_DIRECTIONAL_RETURN_NOT_POSITIVE');
  if (
    evidence.averageDirectionalReturn === null
    || evidence.averageDirectionalReturn <= 0
  ) reasons.push('AVERAGE_DIRECTIONAL_RETURN_NOT_POSITIVE');
  const successes = evidence.activeHitRate === null
    ? 0
    : evidence.activeHitRate * evidence.activePredictions;
  const lowerHit = wilsonLowerBound(successes, evidence.activePredictions);
  if (lowerHit <= 1 / 3) reasons.push('DIRECTIONAL_HIT_LOWER_BOUND_NOT_ABOVE_CHANCE');
  if (evidence.maturePredictions < DEMO_COLD_START_MIN_LABELED) {
    demoColdStartReasons.push('DEMO_MATURE_PREDICTIONS_BELOW_COLD_START_MINIMUM');
  }
  if (evidence.activePredictions < DEMO_COLD_START_MIN_ACTIVE) {
    demoColdStartReasons.push('DEMO_ACTIVE_PREDICTIONS_BELOW_COLD_START_MINIMUM');
  }
  if (evidence.independentDays < DEMO_COLD_START_MIN_DAYS) {
    demoColdStartReasons.push('DEMO_INDEPENDENT_DAYS_BELOW_COLD_START_MINIMUM');
  }
  if (evidenceAgeDays > ROUTER_FRESHNESS_DAYS) {
    demoColdStartReasons.push('DEMO_PREQUENTIAL_EVIDENCE_STALE');
  }
  if (
    evidence.netDirectionalReturn === null
    || evidence.netDirectionalReturn <= 0
  ) demoColdStartReasons.push('DEMO_NET_DIRECTIONAL_RETURN_NOT_POSITIVE');
  if (
    evidence.averageDirectionalReturn === null
    || evidence.averageDirectionalReturn <= 0
  ) demoColdStartReasons.push('DEMO_AVERAGE_DIRECTIONAL_RETURN_NOT_POSITIVE');
  if (evidence.activeHitRate === null || evidence.activeHitRate <= .50) {
    demoColdStartReasons.push('DEMO_ACTIVE_HIT_RATE_NOT_ABOVE_HALF');
  }
  const demoColdStartEligible = demoColdStartReasons.length === 0;
  const demoReliability = Math.min(1, evidence.activePredictions / ROUTER_MIN_ACTIVE)
    * Math.min(1, evidence.independentDays / ROUTER_MIN_DAYS);
  const demoColdStartScore = demoColdStartEligible
    ? demoReliability * Math.max(.01, (evidence.activeHitRate ?? .50) - .50)
      * drift.scoreMultiplier
    : null;
  const eligible = reasons.length === 0;
  if (!eligible) return {
    expertId,
    expertLineageKey,
    rows,
    evidence,
    eligible,
    demoColdStartEligible,
    score: null,
    demoColdStartScore,
    reasons,
    demoColdStartReasons,
    drift
  };
  const reliability = Math.min(1, evidence.activePredictions / 120)
    * Math.min(1, evidence.independentDays / 10);
  const hitComponent = Math.max(0, lowerHit - (1 / 3)) / (2 / 3);
  const returnComponent = Math.tanh(
    Math.max(0, evidence.averageDirectionalReturn ?? 0) * 1_000
  );
  const brierComponent = Math.max(
    0,
    (.75 - (evidence.brierScore ?? .75)) / .75
  );
  if (drift.status === 'available' && drift.scoreMultiplier < 1) {
    reasons.push('RECENT_PERFORMANCE_DRIFT_SHRINKAGE_APPLIED');
  }
  return {
    expertId,
    expertLineageKey,
    rows,
    evidence,
    eligible,
    demoColdStartEligible,
    score: reliability
      * ((.50 * hitComponent) + (.30 * returnComponent) + (.20 * brierComponent))
      * drift.scoreMultiplier,
    demoColdStartScore,
    reasons: ['MATURE_PREQUENTIAL_EVIDENCE_PASSED', ...reasons],
    demoColdStartReasons: demoColdStartEligible
      ? ['BOUNDED_DEMO_COLD_START_EVIDENCE_PASSED']
      : demoColdStartReasons,
    drift
  };
};

const boundedWeights = (
  candidates: RouterCandidate[]
): Map<ExpertId, number> => {
  const result = new Map<ExpertId, number>(
    candidates.map((candidate) => [candidate.expertId, 0])
  );
  const eligible = candidates.filter(
    (candidate) => candidate.eligible && (candidate.score ?? 0) > 0
  );
  // A router cannot provide diversification or a bounded mixture with a lone
  // expert. Existing coordinator execution remains outside this Shadow lane.
  if (eligible.length < 2) return result;
  const scoreSum = eligible.reduce((sum, candidate) => sum + candidate.score!, 0);
  const floor = Math.min(ROUTER_FLOOR_WEIGHT, 1 / eligible.length);
  const base = eligible.map((candidate) => {
    const normalized = candidate.score! / scoreSum;
    const fixedShare = ((1 - ROUTER_FIXED_SHARE) * normalized)
      + (ROUTER_FIXED_SHARE / eligible.length);
    return floor + ((1 - (floor * eligible.length)) * fixedShare);
  });
  const values = [...base];
  const capped = new Set<number>();
  while (true) {
    const newlyCapped = values
      .map((value, index) => ({ value, index }))
      .filter(({ value, index }) => !capped.has(index) && value > ROUTER_MAX_WEIGHT + 1e-12);
    if (!newlyCapped.length) break;
    for (const { index } of newlyCapped) {
      values[index] = ROUTER_MAX_WEIGHT;
      capped.add(index);
    }
    const fixed = [...capped].reduce((sum, index) => sum + values[index]!, 0);
    const open = values.map((_, index) => index).filter((index) => !capped.has(index));
    if (!open.length) break;
    const openTotal = open.reduce((sum, index) => sum + values[index]!, 0);
    const remaining = 1 - fixed;
    for (const index of open) {
      values[index] = openTotal > 0
        ? remaining * values[index]! / openTotal
        : remaining / open.length;
    }
  }
  eligible.forEach((candidate, index) => result.set(candidate.expertId, values[index]!));
  return result;
};

const demoAdvisoryWeights = (
  candidates: RouterCandidate[],
  fullWeights: Map<ExpertId, number>,
  enabled: boolean
): Map<ExpertId, number> => {
  const result = new Map<ExpertId, number>(
    candidates.map((candidate) => [candidate.expertId, 0])
  );
  if (!enabled) return result;
  const fullEligible = candidates.filter(
    (candidate) => candidate.expertId !== 'lightgbm_coordinator'
      && candidate.eligible
      && (fullWeights.get(candidate.expertId) ?? 0) > 0
  );
  if (fullEligible.length) {
    const fullTotal = fullEligible.reduce(
      (sum, candidate) => sum + (fullWeights.get(candidate.expertId) ?? 0),
      0
    );
    const evidenceFactor = Math.min(1, Math.max(...fullEligible.map((candidate) =>
      Math.min(1, candidate.evidence.activePredictions / 120)
      * Math.min(1, candidate.evidence.independentDays / 10)
    )));
    const totalBudget = Math.min(
      DEMO_MAX_TOTAL_EXPERT_WEIGHT,
      .10 + (.15 * evidenceFactor)
    );
    for (const candidate of fullEligible) {
      const share = fullTotal > 0
        ? (fullWeights.get(candidate.expertId) ?? 0) / fullTotal
        : 1 / fullEligible.length;
      result.set(
        candidate.expertId,
        Math.min(DEMO_FULL_MAX_EXPERT_WEIGHT, totalBudget * share)
      );
    }
    return result;
  }
  const cold = candidates.filter(
    (candidate) => candidate.expertId !== 'lightgbm_coordinator'
      && candidate.demoColdStartEligible
      && (candidate.demoColdStartScore ?? 0) > 0
  );
  if (!cold.length) return result;
  const totalBudget = Math.min(.10, cold.length * DEMO_COLD_START_MAX_EXPERT_WEIGHT);
  const scoreTotal = cold.reduce(
    (sum, candidate) => sum + (candidate.demoColdStartScore ?? 0),
    0
  );
  for (const candidate of cold) {
    const normalized = scoreTotal > 0
      ? (candidate.demoColdStartScore ?? 0) / scoreTotal
      : 1 / cold.length;
    const fixedShare = ((1 - ROUTER_FIXED_SHARE) * normalized)
      + (ROUTER_FIXED_SHARE / cold.length);
    result.set(
      candidate.expertId,
      Math.min(DEMO_COLD_START_MAX_EXPERT_WEIGHT, totalBudget * fixedShare)
    );
  }
  return result;
};

const buildRouting = (
  rows: NormalizedPrediction[],
  now: Date,
  demoAdvisoryEnabled = false
) => {
  const recent = rows.filter((row) =>
    now.getTime() - row.timestamp.getTime() <= ROUTER_MONTH_DAYS * 86_400_000
      && row.timestamp.getTime() <= now.getTime()
      && row.maturedAt.getTime() <= now.getTime()
  );
  const grouped = new Map<string, NormalizedPrediction[]>();
  for (const row of recent) {
    const key = [row.task, row.symbol, row.horizon, row.regime, row.outcomeContract].join('|');
    grouped.set(key, [...(grouped.get(key) ?? []), row]);
  }
  const scopes = [...grouped.entries()].map(([scopeKey, scopeRows]) => {
    const byExpertAndLineage = new Map<ExpertId, Map<string, NormalizedPrediction[]>>();
    for (const row of scopeRows) {
      const lineages = byExpertAndLineage.get(row.expertId) ?? new Map<string, NormalizedPrediction[]>();
      lineages.set(
        row.expertLineageKey,
        [...(lineages.get(row.expertLineageKey) ?? []), row]
      );
      byExpertAndLineage.set(row.expertId, lineages);
    }
    // When an expert changes state/feature/label/fill/cost contract, its newest
    // exact lineage cold-starts. Older incompatible evidence remains excluded
    // instead of being selected by whichever lineage happened to score best.
    const candidates = [...byExpertAndLineage.entries()].map(([expertId, lineages]) => {
      const selected = [...lineages.entries()].sort((left, right) => {
        const leftLatest = Math.max(...left[1].map((row) => row.timestamp.getTime()));
        const rightLatest = Math.max(...right[1].map((row) => row.timestamp.getTime()));
        return rightLatest - leftLatest || left[0].localeCompare(right[0]);
      })[0]!;
      return routerCandidate(expertId, selected[1], now);
    });
    const weights = boundedWeights(candidates);
    const demoWeights = demoAdvisoryWeights(candidates, weights, demoAdvisoryEnabled);
    const eligibleCount = candidates.filter((candidate) => candidate.eligible).length;
    const demoWeightTotal = [...demoWeights.values()].reduce((sum, value) => sum + value, 0);
    const [task, symbol, horizon, regime, outcomeContract] = scopeKey.split('|');
    const contractRow = scopeRows[0]!;
    return {
      scopeKey,
      task,
      symbol,
      horizon,
      regime,
      outcomeContract,
      feedbackContractVersion: contractRow.feedbackContractVersion,
      labelContractVersion: contractRow.labelContractVersion,
      fillPolicy: contractRow.fillPolicy,
      costModelVersion: contractRow.costModelVersion,
      status: eligibleCount >= 2
        ? 'weighted_shadow'
        : demoWeightTotal > 0
          ? 'bounded_demo_cold_start'
          : 'insufficient_competition',
      statusReason: eligibleCount >= 2
        ? 'AT_LEAST_TWO_EXPERTS_PASSED_MATURE_PREQUENTIAL_GATE'
        : demoWeightTotal > 0
          ? 'REAL_MATURE_EVIDENCE_PASSED_BOUNDED_DEMO_COLD_START_GATE'
        : 'AT_LEAST_TWO_COMPATIBLE_EXPERTS_REQUIRED',
      sampleCount: new Set(scopeRows.map((row) => row.decisionKey)).size,
      lastEvidenceAt: newestIso(scopeRows.map((row) => row.timestamp.toISOString())),
      compatibility: {
        exact: true,
        task,
        outcomeContract,
        feedbackContractVersion: contractRow.feedbackContractVersion,
        labelContractVersion: contractRow.labelContractVersion,
        fillPolicy: contractRow.fillPolicy,
        costModelVersion: contractRow.costModelVersion,
        dimensions: ['task', 'symbol', 'horizon', 'market_session', 'feedback_contract', 'label_contract', 'fill_policy', 'cost_model']
      },
      demoAdvisory: {
        configured: demoAdvisoryEnabled,
        executionAuthority: false,
        appliedByThisApi: false,
        totalExternalWeight: demoWeightTotal,
        coordinatorResidualWeight: 1 - demoWeightTotal,
        maximumTotalExternalWeight: DEMO_MAX_TOTAL_EXPERT_WEIGHT
      },
      weights: candidates.map((candidate) => ({
        expertId: candidate.expertId,
        expertLineageKey: candidate.expertLineageKey,
        sourceModelVersions: [...new Set(candidate.rows.map((row) => row.modelVersion))]
          .slice(-64),
        lineage: {
          algorithm: candidate.rows[0]?.algorithm ?? null,
          stateVersion: candidate.rows[0]?.stateVersion ?? null,
          featureSetVersion: candidate.rows[0]?.featureSetVersion ?? null,
          labelContractVersion: candidate.rows[0]?.labelContractVersion ?? null,
          fillPolicy: candidate.rows[0]?.fillPolicy ?? null,
          costModelVersion: candidate.rows[0]?.costModelVersion ?? null,
          feedbackContractVersion:
            candidate.rows[0]?.feedbackContractVersion ?? null
        },
        weight: weights.get(candidate.expertId) ?? 0,
        demoAdvisoryWeight: demoWeights.get(candidate.expertId) ?? 0,
        eligible: candidate.eligible,
        demoColdStartEligible: candidate.demoColdStartEligible,
        score: candidate.score,
        demoColdStartScore: candidate.demoColdStartScore,
        reasons: candidate.reasons,
        demoColdStartReasons: candidate.demoColdStartReasons,
        drift: candidate.drift,
        evidence: {
          ...candidate.evidence,
          windows: evidenceWindows(candidate.rows, now, candidate.expertId)
        }
      })).sort((left, right) => right.weight - left.weight || left.expertId.localeCompare(right.expertId))
    };
  }).sort((left, right) => left.scopeKey.localeCompare(right.scopeKey));
  return {
    contractVersion: ROUTER_CONTRACT,
    shadowOnly: true,
    executionAllowed: false,
    policy: {
      evidenceWindowDays: ROUTER_MONTH_DAYS,
      minimumMaturePredictions: ROUTER_MIN_LABELED,
      minimumActivePredictions: ROUTER_MIN_ACTIVE,
      minimumIndependentDays: ROUTER_MIN_DAYS,
      maximumEvidenceAgeDays: ROUTER_FRESHNESS_DAYS,
      coldStartWeight: 0,
      demoColdStart: {
        minimumMaturePredictions: DEMO_COLD_START_MIN_LABELED,
        minimumActivePredictions: DEMO_COLD_START_MIN_ACTIVE,
        minimumIndependentDays: DEMO_COLD_START_MIN_DAYS,
        maximumPerExpertWeight: DEMO_COLD_START_MAX_EXPERT_WEIGHT,
        noEvidenceWeight: 0
      },
      floorWeight: ROUTER_FLOOR_WEIGHT,
      fixedShare: ROUTER_FIXED_SHARE,
      maximumWeight: ROUTER_MAX_WEIGHT,
      minimumEligibleExperts: 2,
      evidencePolicy: 'mature_prequential_only_contract_isolated',
      demoAdvisoryPolicy: {
        mode: 'demo_only_bounded_external_opinion',
        maximumFullExpertWeight: DEMO_FULL_MAX_EXPERT_WEIGHT,
        maximumTotalExternalWeight: DEMO_MAX_TOTAL_EXPERT_WEIGHT,
        coordinatorRetainsResidualWeight: true,
        apiGrantsOrderAuthority: false
      },
      noiseControls: {
        shrinkage: 'wilson_95pct_lower_bound_toward_directional_chance',
        retrainContinuity: 'deduplicate_and_pool_compatible_versions_without_reset',
        recency: 'rolling_30_day_evidence_with_14_day_freshness_gate',
        dominanceControl: 'fixed_share_plus_floor_plus_maximum_weight',
        maximumStepPerRefresh: null,
        maximumStepStatusReason: 'WEIGHT_HISTORY_NOT_PERSISTED_FIXED_SHARE_USED_INSTEAD'
      }
    },
    scopes,
    history: { availability: 'pending_reconstruction', points: [] as unknown[] }
  };
};

const buildRoutingHistory = (
  rows: NormalizedPrediction[],
  now: Date,
  demoAdvisoryEnabled: boolean
) => {
  const eligibleRows = rows.filter((row) =>
    row.maturedAt.getTime() <= now.getTime()
      && now.getTime() - row.timestamp.getTime() <= ROUTER_MONTH_DAYS * 86_400_000
  );
  if (!eligibleRows.length) return {
    availability: 'unavailable',
    statusReason: 'NO_EXACT_CONTRACT_MATURE_PREQUENTIAL_EVIDENCE',
    pointContract: 'router-weight-point-v1',
    points: [] as unknown[]
  };
  const dayEnds = [...new Set(eligibleRows.map((row) =>
    row.maturedAt.toISOString().slice(0, 10)
  ))].sort().slice(-ROUTER_HISTORY_MAX_POINTS).map((day) => {
    const end = new Date(`${day}T23:59:59.999Z`);
    return end.getTime() > now.getTime() ? now : end;
  });
  if (!dayEnds.some((value) => value.getTime() === now.getTime())) dayEnds.push(now);
  const points = dayEnds.flatMap((asOf) => {
    const snapshot = buildRouting(rows, asOf, demoAdvisoryEnabled);
    return snapshot.scopes.flatMap((scope) => scope.weights.map((weight) => ({
      asOf: asOf.toISOString(),
      scopeKey: scope.scopeKey,
      task: scope.task,
      symbol: scope.symbol,
      horizon: scope.horizon,
      regime: scope.regime,
      outcomeContract: scope.outcomeContract,
      feedbackContractVersion: scope.feedbackContractVersion,
      labelContractVersion: scope.labelContractVersion,
      fillPolicy: scope.fillPolicy,
      costModelVersion: scope.costModelVersion,
      status: scope.status,
      expertId: weight.expertId,
      expertLineageKey: weight.expertLineageKey,
      sourceModelVersions: weight.sourceModelVersions,
      qualifiedShadowWeight: weight.weight,
      demoAdvisoryWeight: weight.demoAdvisoryWeight,
      eligible: weight.eligible,
      demoColdStartEligible: weight.demoColdStartEligible,
      score: weight.score,
      maturePredictions: weight.evidence.maturePredictions,
      activePredictions: weight.evidence.activePredictions,
      independentDays: weight.evidence.independentDays,
      activeHitRate: weight.evidence.activeHitRate,
      netDirectionalReturn: weight.evidence.netDirectionalReturn,
      driftMultiplier: weight.drift.scoreMultiplier,
      lastEvidenceAt: weight.evidence.lastEvidenceAt
    })));
  });
  return {
    availability: 'available',
    statusReason: 'CAUSAL_HISTORY_RECONSTRUCTED_FROM_EXACT_MATURED_EVIDENCE',
    pointContract: 'router-weight-point-v1',
    generatedAt: now.toISOString(),
    points
  };
};

const quantileHigher = (values: number[], probability: number): number => {
  const sorted = [...values].sort((left, right) => left - right);
  if (!sorted.length) return 1;
  const rank = Math.ceil((sorted.length + 1) * probability) - 1;
  return sorted[Math.max(0, Math.min(sorted.length - 1, rank))]!;
};

const conformalSummary = (
  scopeKey: string,
  rows: NormalizedPrediction[],
  now: Date
) => {
  const [expertId, symbol, horizon, regime, outcomeContract] = scopeKey.split('|') as [
    ExpertId,
    string,
    string,
    string,
    string
  ];
  const chronological = [...rows].sort(
    (left, right) => left.timestamp.getTime() - right.timestamp.getTime()
  );
  const required = CONFORMAL_MIN_CALIBRATION + CONFORMAL_MIN_EVALUATION;
  const common = {
    scopeKey: `probability_set:${scopeKey}`,
    expertId,
    symbol,
    horizon,
    regime,
    outcomeContract,
    targetCoverage: TARGET_COVERAGE,
    samples: chronological.length,
    lastEvidenceAt: chronological.length
      ? chronological.at(-1)!.timestamp.toISOString()
      : null,
    coverageGuarantee: 'diagnostic_prequential_only_no_iid_claim'
  };
  if (chronological.length < required) {
    return {
      ...common,
      status: 'insufficient_evidence',
      statusReason: 'MATURE_PREQUENTIAL_SAMPLES_BELOW_MINIMUM',
      calibrationSamples: Math.min(CONFORMAL_MIN_CALIBRATION, chronological.length),
      evaluationSamples: Math.max(0, chronological.length - CONFORMAL_MIN_CALIBRATION),
      empiricalCoverage: null,
      meanSetSize: null,
      abstainRate: null,
      coverageDrift: null,
      driftAlert: null,
      adaptiveAlphaFinal: null
    };
  }
  const scores = chronological.slice(0, CONFORMAL_MIN_CALIBRATION).map(
    (row) => 1 - row.probabilities[String(row.actual) as '-1' | '0' | '1']
  );
  let adaptiveAlpha = 1 - TARGET_COVERAGE;
  const observations: Array<{ covered: boolean; setSize: number }> = [];
  for (const row of chronological.slice(CONFORMAL_MIN_CALIBRATION)) {
    const calibration = scores.slice(-CONFORMAL_WINDOW);
    const threshold = quantileHigher(calibration, 1 - adaptiveAlpha);
    const predictionSet = ([-1, 0, 1] as const).filter(
      (label) => 1 - row.probabilities[String(label) as '-1' | '0' | '1'] <= threshold
    );
    const covered = predictionSet.includes(row.actual);
    observations.push({ covered, setSize: predictionSet.length });
    const error = covered ? 0 : 1;
    adaptiveAlpha = Math.max(.01, Math.min(
      .50,
      adaptiveAlpha + (CONFORMAL_GAMMA * ((1 - TARGET_COVERAGE) - error))
    ));
    scores.push(1 - row.probabilities[String(row.actual) as '-1' | '0' | '1']);
  }
  const empiricalCoverage = observations.filter((item) => item.covered).length
    / observations.length;
  const driftWindow = Math.min(20, Math.floor(observations.length / 2));
  const recent = observations.slice(-driftWindow);
  const previous = observations.slice(-(driftWindow * 2), -driftWindow);
  const recentCoverage = recent.filter((item) => item.covered).length / recent.length;
  const previousCoverage = previous.filter((item) => item.covered).length / previous.length;
  const coverageDrift = recentCoverage - previousCoverage;
  const meanSetSize = observations.reduce((sum, item) => sum + item.setSize, 0)
    / observations.length;
  return {
    ...common,
    status: 'available',
    statusReason: 'MATURE_PREQUENTIAL_CALIBRATION_AND_EVALUATION_AVAILABLE',
    calibrationSamples: CONFORMAL_MIN_CALIBRATION,
    evaluationSamples: observations.length,
    empiricalCoverage,
    meanSetSize,
    abstainRate: observations.filter((item) => item.setSize !== 1).length
      / observations.length,
    coverageDrift,
    driftAlert: empiricalCoverage < TARGET_COVERAGE - .08
      || Math.abs(coverageDrift) > .10,
    adaptiveAlphaFinal: adaptiveAlpha,
    evaluatedAt: now.toISOString()
  };
};

const buildConformal = (rows: NormalizedPrediction[], now: Date) => {
  const grouped = new Map<string, NormalizedPrediction[]>();
  for (const row of rows) {
    // Calibration scores from different outcome/label contracts are not
    // exchangeable. Keep the same compatibility boundary used by the router.
    const key = [
      row.expertId,
      row.symbol,
      row.horizon,
      row.regime,
      row.outcomeContract
    ].join('|');
    grouped.set(key, [...(grouped.get(key) ?? []), row]);
  }
  return {
    contractVersion: CONFORMAL_CONTRACT,
    shadowOnly: true,
    executionAllowed: false,
    targetCoverage: TARGET_COVERAGE,
    calibrationPolicy: {
      method: 'adaptive_classification_prediction_set',
      minimumCalibrationSamples: CONFORMAL_MIN_CALIBRATION,
      minimumEvaluationSamples: CONFORMAL_MIN_EVALUATION,
      rollingCalibrationWindow: CONFORMAL_WINDOW,
      adaptationGamma: CONFORMAL_GAMMA,
      evidencePolicy: 'mature_prequential_only'
    },
    summaries: [...grouped.entries()]
      .map(([key, value]) => conformalSummary(key, value, now))
      .sort((left, right) => left.scopeKey.localeCompare(right.scopeKey))
  };
};

const capabilityDefinitions = [
  {
    id: 'lightgbm_coordinator', displayName: 'LightGBM Unified Coordinator',
    family: 'gradient_boosted_trees', role: 'current_multi_horizon_execution_coordinator',
    current: true, expertId: 'lightgbm_coordinator' as ExpertId
  },
  {
    id: 'tabm', displayName: 'TabM Neural Challenger', family: 'tabular_neural_network',
    role: 'tabular_shadow_challenger', current: true, expertId: 'tabm' as ExpertId
  },
  {
    id: 'causal_tcn', displayName: 'Causal TCN', family: 'sequence_neural_network',
    role: 'causal_sequence_shadow_challenger', current: true, expertId: 'causal_tcn' as ExpertId
  },
  {
    id: 'causal_ssm', displayName: 'Causal State Space Model', family: 'state_space_sequence_model',
    role: 'causal_state_space_shadow_challenger', current: true, expertId: 'causal_ssm' as ExpertId
  },
  {
    id: 'patchtst', displayName: 'PatchTST', family: 'time_series_transformer',
    role: 'patched_sequence_shadow_challenger', current: true, expertId: 'patchtst' as ExpertId
  },
  {
    id: 'chronos_foundation', displayName: 'Chronos / Chronos-Bolt', family: 'time_series_foundation_model',
    role: 'probabilistic_forecast_shadow_expert', current: true, expertId: 'chronos_foundation' as ExpertId
  },
  {
    id: 'kronos_financial_foundation', displayName: 'Kronos Financial Foundation Model',
    family: 'financial_time_series_foundation_model',
    role: 'ohlcv_forecast_shadow_expert', current: true,
    expertId: 'kronos_financial_foundation' as ExpertId
  },
  {
    id: 'timesfm_foundation', displayName: 'TimesFM', family: 'time_series_foundation_model',
    role: 'probabilistic_forecast_shadow_expert', current: true, expertId: 'timesfm_foundation' as ExpertId
  },
  {
    id: 'diffusion_scenarios', displayName: 'Time-Series Diffusion Scenarios', family: 'diffusion_model',
    role: 'probabilistic_scenario_shadow_expert', current: true, expertId: 'diffusion_scenarios' as ExpertId
  },
  {
    id: 'cross_asset_gnn', displayName: 'Cross-Asset Graph Model', family: 'graph_neural_network',
    role: 'pit_cross_asset_relation_shadow_expert', current: true, expertId: 'cross_asset_gnn' as ExpertId
  },
  {
    id: 'candlestick_vision_transformer', displayName: 'Candlestick Tiny-ViT Vision', family: 'computer_vision',
    role: 'causal_candlestick_image_shadow_expert', current: true, expertId: 'candlestick_vision' as ExpertId
  },
  {
    id: 'cql_iql_offline_rl', displayName: 'Offline RL — Terminal CQL', family: 'offline_reinforcement_learning',
    role: 'terminal_contextual_offline_cql_shadow_critic', current: true, expertId: 'offline_cql' as ExpertId
  }
] as const;

const capabilityEvidence = (
  expertRows: NormalizedPrediction[],
  now: Date,
  expertId: ExpertId
) => ({
  ...evidenceMetrics(expertRows),
  windows: evidenceWindows(expertRows, now, expertId)
});

const specialistResearchEvidence = (
  snapshotValue: UnknownRecord | null | undefined,
  expertId: ExpertId
): Record<string, unknown> | null => {
  const snapshot = record(snapshotValue);
  if (snapshot.schemaVersion !== 'specialist-shadow-snapshot-v1') return null;
  const outputs = Array.isArray(snapshot.outputs) ? snapshot.outputs : [];
  const rows = outputs.flatMap((value) => {
    const output = record(value);
    if (canonicalExpert(output.algorithm) !== expertId) return [];
    const readiness = record(output.readiness);
    const training = record(output.trainingEvidence);
    const interpretation = record(output.interpretability);
    const diffusionMetrics = record(training.metrics);
    const blockers = Array.isArray(readiness.blockers)
      ? readiness.blockers.map((item) => String(item ?? '').trim()).filter(Boolean)
      : [];
    const researchFinite = (value: unknown): number | null => {
      if (value === null || value === undefined || value === '' || typeof value === 'boolean') {
        return null;
      }
      const parsed = typeof value === 'number' ? value : Number(value);
      return Number.isFinite(parsed) ? parsed : null;
    };
    const count = (value: unknown): number | null => {
      const parsed = researchFinite(value);
      return parsed !== null && parsed >= 0 ? Math.floor(parsed) : null;
    };
    return [{
      symbol: String(output.symbol ?? '').trim().toUpperCase() || null,
      status: String(output.status ?? '').trim() || 'unknown',
      modelType: String(output.modelType ?? '').trim() || null,
      architecture: String(output.architecture ?? '').trim() || null,
      blockers,
      samples: count(training.samples),
      sourceWindowCount: count(
        training.sourceWindowCount ?? training.historicalReplayWindows
      ),
      validationNetReturnDifference: researchFinite(training.validationNetReturnDifference),
      lockedOosNetReturnDifference: researchFinite(training.lockedOosNetReturnDifference),
      pairedBlockBootstrap90CiLower: researchFinite(training.pairedBlockBootstrap90CiLower),
      lockedOosCandidateNetReturn: researchFinite(training.lockedOosCandidateNetReturn),
      lockedOosBaselineNetReturn: researchFinite(training.lockedOosBaselineNetReturn),
      lockedOosCandidateActivePredictions: count(training.lockedOosCandidateActivePredictions),
      lockedOosCandidateDirectionalHitRate: (() => {
        const parsed = researchFinite(
          training.lockedOosCandidateDirectionalHitRate
          ?? diffusionMetrics.lockedOosDirectionalHitRate
        );
        return parsed !== null && parsed >= 0 && parsed <= 1 ? parsed : null;
      })(),
      lockedOosSamples: count(training.lockedOosSamples),
      lockedOosMedianPathMae: researchFinite(diffusionMetrics.lockedOosMedianPathMae),
      bootstrapMedianPathMae: researchFinite(diffusionMetrics.bootstrapMedianPathMae),
      incrementalMedianMaeVsBootstrap: researchFinite(
        diffusionMetrics.incrementalMedianMaeVsBootstrap
      ),
      lockedOosCrps: researchFinite(diffusionMetrics.lockedOosCrps),
      bootstrapCrps: researchFinite(diffusionMetrics.bootstrapCrps),
      incrementalCrpsVsBootstrap: researchFinite(
        diffusionMetrics.incrementalCrpsVsBootstrap
      ),
      lockedOos80IntervalCoverage: (() => {
        const parsed = researchFinite(diffusionMetrics.lockedOos80IntervalCoverage);
        return parsed !== null && parsed >= 0 && parsed <= 1 ? parsed : null;
      })(),
      incrementalValueProven: training.incrementalValueProven === true,
      trainablePatchProjection: training.trainablePatchProjection === true,
      trainableSelfAttention: training.trainableSelfAttention === true,
      lockedOosCandidateProfitFactor: researchFinite(
        training.lockedOosCandidateProfitFactor
      ),
      lockedOosStressNetReturnDifference: researchFinite(
        training.lockedOosStressNetReturnDifference
      ),
      interpretability: interpretation.contractVersion === 'candlestick-vision-explanation-v1'
        && interpretation.causalExplanationOnly === true
        && interpretation.promotionAuthority === false
        ? {
            contractVersion: 'candlestick-vision-explanation-v1',
            causalExplanationOnly: true,
            promotionAuthority: false,
            namedPatterns: Object.fromEntries(Object.entries(record(interpretation.namedPatterns))
              .flatMap(([key, value]) => {
                const parsed = researchFinite(value);
                return parsed !== null && parsed >= 0 && parsed <= 1
                  ? [[key, parsed]]
                  : [];
              })),
            timeBlockImportance: Array.isArray(interpretation.timeBlockImportance)
              ? interpretation.timeBlockImportance
                .slice(0, 8)
                .map(researchFinite)
              : [],
            mostAttendedTimeBlock: count(interpretation.mostAttendedTimeBlock)
          }
        : null,
      latestStateAt: iso(output.timestamp)
    }];
  });
  if (!rows.length) return null;
  return {
    contractVersion: 'specialist-research-evidence-v1',
    source: 'worker_atomic_snapshot',
    generatedAt: iso(snapshot.generatedAt),
    executionAllowed: false,
    rows
  };
};

const foundationHistoricalResearchEvidence = (
  snapshotValue: UnknownRecord | null | undefined,
  expertId: ExpertId
): Record<string, unknown> | null => {
  const snapshot = record(snapshotValue);
  if (
    snapshot.schemaVersion !== 'foundation-rolling-origin-evaluation-v1'
    || snapshot.researchOnly !== true
    || snapshot.shadowOnly !== true
    || snapshot.executionAllowed !== false
    || snapshot.promotionEvidence !== false
  ) return null;
  const providers = Array.isArray(snapshot.providers) ? snapshot.providers : [];
  const provider = providers
    .map(record)
    .find((item) => canonicalExpert([
      item.providerKey,
      item.provider,
      item.modelId,
      item.modelFamily
    ].join('_')) === expertId);
  if (!provider) return null;
  const metric = record(provider.metrics);
  const researchFinite = (value: unknown): number | null => {
    if (value === null || value === undefined || value === '' || typeof value === 'boolean') {
      return null;
    }
    const parsed = typeof value === 'number' ? value : Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  };
  const count = (value: unknown): number | null => {
    const parsed = researchFinite(value);
    return parsed !== null && parsed >= 0 ? Math.floor(parsed) : null;
  };
  const rate = (value: unknown): number | null => {
    const parsed = researchFinite(value);
    return parsed !== null && parsed >= 0 && parsed <= 1 ? parsed : null;
  };
  const providerStatus = ['evaluated', 'blocked', 'failed', 'skipped']
    .includes(String(provider.status ?? ''))
    ? String(provider.status)
    : 'unknown';
  return {
    contractVersion: 'foundation-rolling-origin-evaluation-v1',
    source: 'worker_atomic_snapshot',
    generatedAt: iso(snapshot.generatedAt),
    updatedAt: iso(snapshot.updatedAt),
    status: providerStatus,
    detail: String(provider.detail ?? '').trim() || null,
    providerKey: String(provider.providerKey ?? '').trim() || null,
    provider: String(provider.provider ?? '').trim() || null,
    modelId: String(provider.modelId ?? '').trim() || null,
    modelVersion: String(provider.modelVersion ?? '').trim() || null,
    modelFamily: String(provider.modelFamily ?? '').trim() || null,
    metrics: ['evaluated', 'skipped'].includes(providerStatus) && count(metric.samples) !== null ? {
      samples: count(metric.samples),
      activePredictions: count(metric.activePredictions),
      independentDays: count(metric.independentDays),
      periodStart: iso(metric.periodStart),
      periodEnd: iso(metric.periodEnd),
      activeHitRate: rate(metric.activeHitRate),
      netDirectionalReturnAfterCost: researchFinite(metric.netDirectionalReturnAfterCost),
      averageDirectionalReturnAfterCost: researchFinite(metric.averageDirectionalReturnAfterCost),
      brierScore: researchFinite(metric.brierScore),
      medianForecastMae: researchFinite(metric.medianForecastMae),
      zeroReturnBaselineMae: researchFinite(metric.zeroReturnBaselineMae),
      maeImprovementVsZeroReturn: researchFinite(metric.maeImprovementVsZeroReturn),
      intervalCoverage: rate(metric.intervalCoverage),
      bySymbol: record(metric.bySymbol)
    } : null,
    evidenceAvailable: ['evaluated', 'skipped'].includes(providerStatus)
      && count(metric.samples) !== null
      && (count(metric.samples) ?? 0) > 0,
    evidenceUse: 'historical_diagnostic_only_router_requires_live_prequential_feedback',
    executionAllowed: false,
    promotionEvidence: false
  };
};

const buildCapabilities = (
  input: ExpertPortfolioInput,
  rows: NormalizedPrediction[],
  routing: ReturnType<typeof buildRouting>,
  now: Date
) => {
  const artifacts = input.artifacts ?? [];
  const policies = input.policies ?? [];
  const decisions = input.decisions ?? [];
  const artifactsByExpert = new Map<ExpertId, UnknownRecord[]>();
  const registerArtifact = (expert: ExpertId | null, artifact: UnknownRecord): void => {
    if (!expert) return;
    artifactsByExpert.set(expert, [...(artifactsByExpert.get(expert) ?? []), artifact]);
  };
  for (const artifact of artifacts) {
    registerArtifact(artifactExpert(artifact), artifact);
  }
  // Offline CQL is persisted in the policy registry rather than ModelVersion.
  // Count that durable artifact in the same capability inventory so the UI
  // does not claim it is merely waiting for its first training run.
  for (const policy of policies) {
    registerArtifact(canonicalExpert(policy.algorithm), policy);
  }
  const routedWeight = new Map<ExpertId, {
    sum: number;
    demoSum: number;
    evidence: number;
  }>();
  for (const scope of routing.scopes) {
    for (const weight of scope.weights) {
      const previous = routedWeight.get(weight.expertId) ?? {
        sum: 0,
        demoSum: 0,
        evidence: 0
      };
      const evidence = Math.max(1, weight.evidence.independentDecisions);
      previous.sum += weight.weight * evidence;
      previous.demoSum += weight.demoAdvisoryWeight * evidence;
      previous.evidence += evidence;
      routedWeight.set(weight.expertId, previous);
    }
  }
  const current = capabilityDefinitions.map((definition) => {
    const expertRows = rows.filter((row) => row.expertId === definition.expertId);
    const registryArtifacts = artifactsByExpert.get(definition.expertId) ?? [];
    const predictionCount = expertRows.length;
    const weight = routedWeight.get(definition.expertId);
    const coordinator = definition.id === 'lightgbm_coordinator';
    const coordinatorStatusObserved = coordinator
      && input.runtime?.currentBundleStatusObserved === true;
    const coordinatorBundleReady = coordinatorStatusObserved
      && input.runtime?.currentApprovedBundleAvailable === true;
    const coordinatorExecutionAllowed = coordinatorBundleReady
      && input.runtime?.currentExecutionEligible === true
      && input.runtime?.coordinatorExecutionConfigured === true;
    const kronos = definition.id === 'kronos_financial_foundation';
    const timesfm = definition.id === 'timesfm_foundation';
    const integratedChallenger = definition.id === 'tabm'
      || definition.id === 'causal_tcn'
      || definition.id === 'causal_ssm'
      || definition.id === 'patchtst';
    const integratedResearch = definition.id === 'diffusion_scenarios'
      || definition.id === 'cross_asset_gnn'
      || definition.id === 'candlestick_vision_transformer'
      || definition.id === 'cql_iql_offline_rl';
    const researchEvidence = specialistResearchEvidence(
      input.specialistSnapshot,
      definition.expertId
    );
    const researchRows = Array.isArray(researchEvidence?.rows)
      ? researchEvidence.rows.map(record)
      : [];
    const researchArtifactReady = researchRows.some((item) =>
      item.status === 'predicted' && item.incrementalValueProven === true
    );
    const researchBlockers = researchRows.flatMap((item) =>
      Array.isArray(item.blockers)
        ? item.blockers.map((blocker) => String(blocker ?? '').trim()).filter(Boolean)
        : []
    );
    const specialistQualityRejected = researchRows.length > 0
      && !researchArtifactReady
      && researchBlockers.some((blocker) =>
        /(?:OOS|INCREMENTAL_VALUE|QUALITY_GATE|NOT_PROVEN)/.test(blocker)
      );
    const specialistTechnicalError = researchRows.some((item) =>
      ['failed', 'error'].includes(normalizedText(item.status))
    ) || researchBlockers.some((blocker) =>
      /(?:_INVALID|_FAILED|ERROR|EXCEPTION|TIMEOUT|ABORTED|TRANSPORT)/.test(blocker)
    );
    const usableRegistryArtifact = registryArtifacts.some((artifact) => {
      const status = normalizedText(artifact.status);
      return !status || [
        'trained', 'validated', 'backtested', 'shadow_testing',
        'approved', 'deployed', 'evaluated'
      ].includes(status);
    });
    const registryArtifactTechnicalError = registryArtifacts.length > 0
      && !usableRegistryArtifact
      && registryArtifacts.some((artifact) => [
        'failed', 'error'
      ].includes(normalizedText(artifact.status)));
    const registryArtifactRejected = registryArtifacts.length > 0
      && !usableRegistryArtifact
      && registryArtifacts.some((artifact) => [
        'rejected', 'blocked'
      ].includes(normalizedText(artifact.status)));
    const researchTechnicalError = specialistTechnicalError
      || ((integratedResearch || integratedChallenger)
        && !coordinator
        && registryArtifactTechnicalError);
    const researchQualityRejected = !researchTechnicalError
      && (specialistQualityRejected
      || ((integratedResearch || integratedChallenger)
        && !coordinator
        && registryArtifactRejected));
    const researchDataBlocked = researchRows.length > 0
      && !researchArtifactReady
      && !researchTechnicalError
      && !researchQualityRejected
      && researchBlockers.some((blocker) =>
        /(?:DATA|HISTORY|COVERAGE|MANIFEST|UNAVAILABLE|MISSING|INSUFFICIENT|REQUIRES)/.test(blocker)
      );
    const artifactsObserved = registryArtifacts.length + (researchArtifactReady ? 1 : 0);
    const present = predictionCount > 0
      || researchArtifactReady
      || (coordinator ? registryArtifacts.length > 0 : usableRegistryArtifact);
    const queuedIntegratedArtifact = !present
      && !researchTechnicalError
      && !researchQualityRejected
      && !researchDataBlocked
      && (integratedResearch || integratedChallenger);
    const historicalEvaluation = foundationHistoricalResearchEvidence(
      input.foundationHistoricalSnapshot,
      definition.expertId
    );
    const historicalEvaluationStatus = String(historicalEvaluation?.status ?? '');
    const historicallyEvaluated = historicalEvaluationStatus === 'evaluated'
      || historicalEvaluation?.evidenceAvailable === true;
    const evidence = capabilityEvidence(expertRows, now, definition.expertId);
    const currentDemoAdvisoryWeight = weight && weight.evidence > 0
      ? weight.demoSum / weight.evidence
      : 0;
    const evidenceState = currentDemoAdvisoryWeight > 0
      ? 'eligible'
      : predictionCount === 0
        ? historicallyEvaluated ? 'historical_only' : 'none'
        : evidence.netDirectionalReturn !== null
          && evidence.netDirectionalReturn <= 0
          ? 'prequential_negative'
          : 'prequential_insufficient';
    return {
      id: definition.id,
      displayName: definition.displayName,
      family: definition.family,
      role: definition.role,
      status: coordinator
        ? coordinatorBundleReady ? 'ready' : 'research'
        : present
          ? 'research'
        : historicallyEvaluated
          ? 'research'
        : researchTechnicalError
          ? 'research'
        : researchQualityRejected
          ? 'research'
        : queuedIntegratedArtifact
          ? 'research'
        : researchDataBlocked
          ? 'blocked_by_data'
        : timesfm
          ? 'blocked_by_dependency'
        : kronos
          ? 'blocked_by_dependency'
          : 'blocked_by_data',
      statusReason: coordinator
        ? !coordinatorStatusObserved
          ? 'CURRENT_COORDINATOR_RUNTIME_BUNDLE_STATUS_UNAVAILABLE_FAIL_CLOSED'
          : !coordinatorBundleReady
            ? 'CURRENT_COORDINATOR_NO_COMPLETE_COHERENT_APPROVED_BUNDLE'
            : coordinatorExecutionAllowed
              ? 'CURRENT_COORDINATOR_APPROVED_BUNDLE_EXECUTION_ELIGIBLE'
              : 'CURRENT_COORDINATOR_APPROVED_BUNDLE_NOT_ARMED'
        : present
          ? 'SHADOW_EXPERT_PRESENT_EXECUTION_AUTHORITY_DISABLED'
        : historicallyEvaluated
          ? 'HISTORICAL_ROLLING_ORIGIN_EVIDENCE_PRESENT_WAITING_FOR_LIVE_PREQUENTIAL_CONFIRMATION'
        : researchTechnicalError
          ? 'INTEGRATED_RESEARCH_TECHNICAL_ERROR_OBSERVED'
        : kronos
          ? 'OFFICIAL_KRONOS_RUNTIME_OR_LOCAL_CHECKPOINT_NOT_OBSERVED'
        : timesfm
          ? 'TIMESFM_RUNTIME_PACKAGE_CHECKPOINT_OR_SERIAL_JOB_NOT_CONFIGURED'
        : researchQualityRejected
          ? 'INTEGRATED_RESEARCH_ARTIFACT_REJECTED_BY_LOCKED_OOS_QUALITY_GATE'
        : researchDataBlocked
          ? 'INTEGRATED_RESEARCH_TRAINING_BLOCKED_BY_OBSERVED_DATA_READINESS'
        : queuedIntegratedArtifact
          ? 'INTEGRATED_TRAINING_QUEUED_OR_ARTIFACT_REFRESH_PENDING'
          : 'NO_ARTIFACT_OR_MATURE_PREQUENTIAL_PREDICTION_OBSERVED',
      operationalState: coordinator
        ? !coordinatorStatusObserved
          ? 'status_unavailable'
          : !coordinatorBundleReady
            ? 'no_approved_bundle'
            : coordinatorExecutionAllowed
              ? 'execution_active'
              : 'approved_not_armed'
        : present
          ? 'collecting_feedback'
          : researchTechnicalError
            ? 'technical_error'
          : researchQualityRejected
            ? 'quality_rejected'
          : researchDataBlocked
            ? 'blocked_data'
          : queuedIntegratedArtifact
            ? 'queued_training'
            : historicallyEvaluated
              ? 'waiting_feedback'
              : timesfm || kronos
                ? 'blocked_dependency'
                : 'blocked_data',
      authorityState: coordinator ? 'coordinator' : 'shadow_only',
      evidenceState,
      dataReadiness: {
        status: predictionCount > 0
          ? 'observed'
          : integratedResearch || integratedChallenger
            ? 'training_data_available'
            : timesfm
              ? 'observed'
              : 'missing',
        reason: predictionCount > 0
          ? 'MATURE_PREQUENTIAL_PREDICTIONS_PRESENT'
          : historicallyEvaluated
            ? 'HISTORICAL_DIAGNOSTIC_PRESENT_BUT_LIVE_PREQUENTIAL_EVIDENCE_MISSING'
          : researchDataBlocked
            ? 'OBSERVED_SPECIALIST_DATA_READINESS_BLOCKER'
          : integratedResearch || integratedChallenger
            ? 'SHARED_CAUSAL_TRAINING_DATA_AVAILABLE_ARTIFACT_OR_FEEDBACK_PENDING'
          : timesfm
            ? 'CAUSAL_MARKET_HISTORY_AVAILABLE_PROVIDER_NOT_CONFIGURED'
          : 'NO_MATURE_PREQUENTIAL_PREDICTIONS',
        observations: predictionCount
      },
      dependencyReadiness: {
        status: integratedResearch || integratedChallenger
          ? 'integrated'
          : historicallyEvaluated
            ? 'observed_runtime_evidence'
          : artifactsObserved > 0 || predictionCount > 0
            ? 'observed_runtime_evidence'
            : 'unverified',
        reason: integratedResearch || integratedChallenger
          ? 'CPU_SHADOW_ADAPTER_AND_COMMON_MODELPREDICTION_FEEDBACK_CONTRACT_INTEGRATED'
          : historicallyEvaluated
            ? 'PROVIDER_COMPLETED_CAUSAL_HISTORICAL_ROLLING_ORIGIN_EVALUATION'
          : artifactsObserved > 0 || predictionCount > 0
          ? 'ARTIFACT_OR_PREDICTION_PROVES_PROVIDER_PATH_WAS_AVAILABLE'
          : 'NO_RUNTIME_EVIDENCE_AVAILABLE'
      },
      executionAllowed: coordinatorExecutionAllowed,
      executionScope: coordinator
        ? 'existing_unified_coordinator_only_subject_to_runtime_broker_and_risk_guards'
        : 'shadow_feedback_only',
      currentWeight: weight && weight.evidence > 0 ? weight.sum / weight.evidence : 0,
      currentWeightBasis: coordinator
        ? 'EXTERNAL_ROUTER_WEIGHT_ONLY_COORDINATOR_RETAINS_85_TO_100_PERCENT'
        : 'bounded_shadow_router_not_execution_authority',
      coordinatorResidualWeightRange: coordinator
        ? { minimum: .85, maximum: 1 }
        : null,
      currentDemoAdvisoryWeight,
      currentDemoAdvisoryWeightBasis:
        'bounded_exact_evidence_demo_advisory_not_order_authority',
      evidence,
      artifactsObserved,
      researchEvidence,
      historicalEvaluation
    };
  });
  const ppoPolicies = policies.filter((item) =>
    ['ppo', 'dqn'].includes(normalizedText(item.algorithm))
  );
  const ppoQualityAccepted = ppoPolicies.some((item) => [
    'approved', 'deployed', 'validated', 'backtested'
  ].includes(normalizedText(item.status)));
  const rlDecisions = decisions.filter((item) =>
    Boolean(record(item.rlPolicyEvidence).policyVersion)
  );
  const newsDecisions = decisions.filter((item) => {
    const quality = normalizedText(item.newsQuality);
    return quality && quality !== 'missing';
  });
  const lastDecisionAt = (items: UnknownRecord[]) => newestIso(
    items.map((item) => iso(item.timestamp))
  );
  return [
    ...current,
    {
      id: 'ppo_rl', displayName: 'PPO Reinforcement-Learning Critic',
      family: 'reinforcement_learning', role: 'bounded_shadow_critic_and_feedback',
      status: ppoPolicies.length ? 'research' : 'blocked_by_data',
      statusReason: ppoPolicies.length
        ? 'POLICY_PRESENT_BUT_NO_INDEPENDENT_ORDER_AUTHORITY'
        : 'NO_PPO_POLICY_ARTIFACT_OBSERVED',
      operationalState: ppoPolicies.length
        ? ppoQualityAccepted ? 'collecting_feedback' : 'quality_rejected'
        : 'waiting_feedback',
      authorityState: 'bounded_demo_advisory',
      evidenceState: ppoQualityAccepted ? 'prequential_insufficient' : 'prequential_negative',
      dataReadiness: {
        status: rlDecisions.length ? 'observed' : 'insufficient',
        reason: rlDecisions.length
          ? 'RL_POLICY_EVIDENCE_RECORDED_IN_UNIFIED_DECISIONS'
          : 'NO_RECORDED_RL_DECISION_EVIDENCE',
        observations: rlDecisions.length
      },
      dependencyReadiness: {
        status: ppoPolicies.length ? 'observed_runtime_evidence' : 'unverified',
        reason: ppoPolicies.length ? 'POLICY_ARTIFACT_PRESENT' : 'NO_POLICY_ARTIFACT'
      },
      executionAllowed: false,
      executionScope: 'shadow_critic_only',
      currentWeight: 0,
      currentWeightBasis: 'NOT_A_CONTRACT_COMPATIBLE_PROBABILITY_EXPERT',
      evidence: {
        maturePredictions: null, activePredictions: null,
        independentDecisions: rlDecisions.length,
        independentDays: new Set(rlDecisions.flatMap((item) => {
          const timestamp = iso(item.timestamp);
          return timestamp ? [timestamp.slice(0, 10)] : [];
        })).size,
        activeHitRate: null, netDirectionalReturn: null,
        averageDirectionalReturn: null, brierScore: null,
        lastEvidenceAt: lastDecisionAt(rlDecisions),
        windows: null
      },
      artifactsObserved: ppoPolicies.length
    },
    {
      id: 'multimodal_price_news_macro', displayName: 'Price + News + Macro Multimodal Context',
      family: 'multimodal_context', role: 'causal_context_feature_provider',
      status: newsDecisions.length ? 'ready' : 'blocked_by_data',
      statusReason: newsDecisions.length
        ? 'CONTEXT_IS_INTEGRATED_INSIDE_COORDINATOR_NOT_AN_INDEPENDENT_VOTER'
        : 'NO_RECENT_NON_MISSING_NEWS_CONTEXT_OBSERVED',
      operationalState: newsDecisions.length ? 'active' : 'waiting_feedback',
      authorityState: 'feature_provider',
      evidenceState: newsDecisions.length ? 'prequential_insufficient' : 'none',
      dataReadiness: {
        status: newsDecisions.length ? 'observed' : 'missing',
        reason: newsDecisions.length ? 'POINT_IN_TIME_CONTEXT_RECORDED' : 'NO_CONTEXT_EVIDENCE',
        observations: newsDecisions.length
      },
      dependencyReadiness: { status: 'integrated', reason: 'LOCAL_NEWS_AND_NUMERIC_EVENT_PIPELINE' },
      executionAllowed: false,
      executionScope: 'feature_provider_only',
      currentWeight: 0,
      currentWeightBasis: 'NOT_AN_INDEPENDENT_CONTRACT_COMPATIBLE_EXPERT',
      evidence: {
        maturePredictions: null, activePredictions: null,
        independentDecisions: newsDecisions.length,
        independentDays: new Set(newsDecisions.flatMap((item) => {
          const timestamp = iso(item.timestamp);
          return timestamp ? [timestamp.slice(0, 10)] : [];
        })).size,
        activeHitRate: null, netDirectionalReturn: null,
        averageDirectionalReturn: null, brierScore: null,
        lastEvidenceAt: lastDecisionAt(newsDecisions),
        windows: null
      },
      artifactsObserved: null
    },
    {
      id: 'adaptive_expert_router', displayName: 'Bounded Adaptive Expert Router',
      family: 'mixture_of_experts', role: 'per_horizon_regime_algorithm_router',
      status: 'research',
      statusReason: routing.scopes.some((scope) => scope.status === 'weighted_shadow')
        ? 'MATURE_COMPATIBLE_EXPERT_COMPETITION_AVAILABLE'
        : 'IMPLEMENTED_BUT_WAITING_FOR_TWO_ELIGIBLE_COMPATIBLE_EXPERTS',
      operationalState: 'active',
      authorityState: 'bounded_demo_advisory',
      evidenceState: routing.scopes.some((scope) => scope.status === 'weighted_shadow')
        ? 'eligible'
        : 'prequential_insufficient',
      dataReadiness: {
        status: routing.scopes.length ? 'observed' : 'insufficient',
        reason: routing.scopes.length ? 'ROUTING_SCOPES_DERIVED_FROM_REAL_FEEDBACK' : 'NO_ROUTING_SCOPES',
        observations: routing.scopes.length
      },
      dependencyReadiness: { status: 'integrated', reason: ROUTER_CONTRACT },
      executionAllowed: false, executionScope: 'shadow_router_only',
      currentWeight: 0, currentWeightBasis: 'ROUTER_ORCHESTRATOR_HAS_NO_VOTE',
      evidence: {
        maturePredictions: rows.length, activePredictions: null,
        independentDecisions: new Set(rows.map((row) => row.decisionKey)).size,
        independentDays: new Set(rows.map((row) => row.timestamp.toISOString().slice(0, 10))).size,
        activeHitRate: null, netDirectionalReturn: null,
        averageDirectionalReturn: null, brierScore: null,
        lastEvidenceAt: newestIso(rows.map((row) => row.timestamp.toISOString())),
        windows: null
      }, artifactsObserved: null
    },
    {
      id: 'adaptive_conformal', displayName: 'Adaptive Conformal Monitor',
      family: 'uncertainty_quantification', role: 'shadow_coverage_and_abstention_monitor',
      status: 'research',
      statusReason: 'PREQUENTIAL_DIAGNOSTIC_ONLY_NO_EXECUTION_VETO',
      operationalState: 'active',
      authorityState: 'monitor',
      evidenceState: rows.length ? 'prequential_insufficient' : 'none',
      dataReadiness: { status: rows.length ? 'observed' : 'insufficient', reason: rows.length ? 'MATURE_PROBABILITIES_PRESENT' : 'NO_MATURE_PROBABILITIES', observations: rows.length },
      dependencyReadiness: { status: 'integrated', reason: CONFORMAL_CONTRACT },
      executionAllowed: false, executionScope: 'shadow_monitor_only',
      currentWeight: 0, currentWeightBasis: 'UNCERTAINTY_MONITOR_HAS_NO_DIRECTIONAL_VOTE',
      evidence: {
        maturePredictions: rows.length, activePredictions: null,
        independentDecisions: new Set(rows.map((row) => row.decisionKey)).size,
        independentDays: new Set(rows.map((row) => row.timestamp.toISOString().slice(0, 10))).size,
        activeHitRate: null, netDirectionalReturn: null,
        averageDirectionalReturn: null, brierScore: null,
        lastEvidenceAt: newestIso(rows.map((row) => row.timestamp.toISOString())),
        windows: null
      }, artifactsObserved: null
    },
    ...futureCapabilities()
  ];
};

const futureCapabilities = () => [
  {
    id: 'moirai_moe_foundation', displayName: 'Moirai-MoE Foundation Model',
    family: 'sparse_time_series_mixture_of_experts', role: 'token_level_foundation_model_research_candidate',
    status: 'blocked_by_dependency', statusReason: 'MOIRAI_MOE_RUNTIME_CHECKPOINT_AND_FINANCIAL_OOS_BENCHMARK_ARE_NOT_INTEGRATED',
    dataStatus: 'insufficient', dataReason: 'TIME_SERIES_EXIST_BUT_PROVIDER_SPECIFIC_CAUSAL_ADAPTER_IS_MISSING', dependencyStatus: 'missing', dependencyReason: 'MOIRAI_MOE_PROVIDER_NOT_INSTALLED'
  },
  {
    id: 'mamba_ssm', displayName: 'Mamba / State Space Model', family: 'state_space_sequence_model',
    role: 'long_context_realtime_research_candidate', status: 'blocked_by_dependency',
    statusReason: 'OFFICIAL_MAMBA_REQUIRES_AN_UNAVAILABLE_LINUX_CUDA_RUNTIME_NATIVE_CAUSAL_SSM_IS_SEPARATE',
    dataStatus: 'observed', dataReason: 'THE_SHARED_CAUSAL_64_STEP_SEQUENCE_CONTRACT_EXISTS', dependencyStatus: 'missing', dependencyReason: 'OFFICIAL_MAMBA_LINUX_CUDA_RUNTIME_NOT_AVAILABLE_ON_THIS_WINDOWS_CPU_HOST'
  },
  {
    id: 'tlob_lit', displayName: 'TLOB / LiT', family: 'limit_order_book_transformer',
    role: 'level2_microstructure_research_candidate', status: 'blocked_by_data',
    statusReason: 'TRUE_MULTI_LEVEL_LEVEL2_ORDER_BOOK_HISTORY_IS_UNAVAILABLE',
    dataStatus: 'missing', dataReason: 'CANDLES_AND_TOP_OF_BOOK_CANNOT_SUBSTITUTE_FOR_LEVEL2_DEPTH', dependencyStatus: 'integrated', dependencyReason: 'STRICT_TRUE_LEVEL2_READINESS_VALIDATOR_IS_INTEGRATED_TRAINING_REMAINS_BLOCKED_BY_DATA'
  },
  {
    id: 'grpo', displayName: 'GRPO Policy Research', family: 'group_relative_policy_optimization',
    role: 'policy_research_candidate', status: 'blocked_by_data',
    statusReason: 'NO_DEFENSIBLE_GROUPED_POLICY_OBJECTIVE_OR_OFF_POLICY_EVALUATION_CONTRACT',
    dataStatus: 'missing', dataReason: 'GROUPED_COUNTERFACTUAL_TRAJECTORIES_ARE_UNAVAILABLE', dependencyStatus: 'missing', dependencyReason: 'GRPO_TRAINER_INTENTIONALLY_NOT_INTEGRATED_WITHOUT_DEFENSIBLE_DATA'
  }
].map((item) => ({
  id: item.id,
  displayName: item.displayName,
  family: item.family,
  role: item.role,
  status: item.status as ExpertCapabilityStatus,
  statusReason: item.statusReason,
  operationalState: item.status === 'blocked_by_dependency'
    ? 'blocked_dependency'
    : 'blocked_data',
  authorityState: 'none',
  evidenceState: 'none',
  dataReadiness: { status: item.dataStatus, reason: item.dataReason, observations: 0 },
  dependencyReadiness: { status: item.dependencyStatus, reason: item.dependencyReason },
  executionAllowed: false,
  executionScope: 'not_available',
  currentWeight: 0,
  currentWeightBasis: 'COLD_START_OR_BLOCKED_CAPABILITY_FORCED_ZERO',
  evidence: {
    maturePredictions: 0, activePredictions: 0,
    independentDecisions: 0, independentDays: 0,
    activeHitRate: null, netDirectionalReturn: null,
    averageDirectionalReturn: null, brierScore: null,
    lastEvidenceAt: null, windows: null
  },
  artifactsObserved: 0
}));

export function buildExpertPortfolio(input: ExpertPortfolioInput): Record<string, unknown> {
  const now = input.now && Number.isFinite(input.now.getTime())
    ? input.now
    : new Date();
  const rows = normalizePredictions(
    input.predictions ?? [],
    input.artifacts ?? []
  );
  const demoAdvisoryEnabled = input.runtime?.configuredMode === 'demo'
    && input.runtime?.liveTradingEnabled === false
    && input.runtime?.coordinatorExecutionConfigured === true;
  const routing = buildRouting(rows, now, demoAdvisoryEnabled);
  routing.history = buildRoutingHistory(rows, now, demoAdvisoryEnabled);
  const conformal = buildConformal(rows, now);
  return {
    contractVersion: EXPERT_PORTFOLIO_CONTRACT,
    generatedAt: now.toISOString(),
    shadowOnly: true,
    autoPromotionAllowed: false,
    executionAuthority: 'existing_unified_coordinator_only',
    runtime: {
      configuredMode: input.runtime?.configuredMode ?? 'unknown',
      liveTradingEnabled: input.runtime?.liveTradingEnabled ?? null,
      coordinatorExecutionConfigured:
        input.runtime?.coordinatorExecutionConfigured ?? false,
      currentBundleStatusObserved:
        input.runtime?.currentBundleStatusObserved ?? false,
      currentApprovedBundleAvailable:
        input.runtime?.currentBundleStatusObserved === true
          ? input.runtime?.currentApprovedBundleAvailable === true
          : null,
      currentExecutionEligible:
        input.runtime?.currentBundleStatusObserved === true
          ? input.runtime?.currentExecutionEligible === true
          : null,
      currentInferenceMode:
        input.runtime?.currentBundleStatusObserved === true
          ? input.runtime?.currentInferenceMode ?? null
          : null,
      currentBundleBlockReasons:
        input.runtime?.currentBundleStatusObserved === true
          ? (input.runtime?.currentBundleBlockReasons ?? [])
            .map((reason) => String(reason ?? '').trim())
            .filter(Boolean)
            .slice(0, 16)
          : [],
      note: 'configuration_is_not_broker_order_authorization'
    },
    capabilities: buildCapabilities(input, rows, routing, now),
    routing,
    conformal
  };
}

/**
 * Execution-loop projection of the evidence router. It intentionally reuses
 * the exact normalization, lineage isolation and prequential gates used by the
 * full analytical portfolio, but does not reconstruct chart history,
 * capability inventory or conformal diagnostics. Those reports are useful to
 * humans and are far too expensive to place on an order-decision hot path.
 */
export function buildCoordinatorExpertRouter(
  input: ExpertPortfolioInput
): Record<string, unknown> {
  const now = input.now && Number.isFinite(input.now.getTime())
    ? input.now
    : new Date();
  const rows = normalizePredictions(
    input.predictions ?? [],
    input.artifacts ?? []
  );
  const demoAdvisoryEnabled = input.runtime?.configuredMode === 'demo'
    && input.runtime?.liveTradingEnabled === false
    && input.runtime?.coordinatorExecutionConfigured === true;
  const routing = buildRouting(rows, now, demoAdvisoryEnabled);
  return {
    contractVersion: EXPERT_PORTFOLIO_CONTRACT,
    generatedAt: now.toISOString(),
    shadowOnly: true,
    autoPromotionAllowed: false,
    executionAuthority: 'existing_unified_coordinator_only',
    runtime: {
      configuredMode: input.runtime?.configuredMode ?? 'unknown',
      liveTradingEnabled: input.runtime?.liveTradingEnabled ?? null,
      coordinatorExecutionConfigured:
        input.runtime?.coordinatorExecutionConfigured ?? false,
      currentBundleStatusObserved:
        input.runtime?.currentBundleStatusObserved ?? false,
      currentApprovedBundleAvailable:
        input.runtime?.currentBundleStatusObserved === true
          ? input.runtime?.currentApprovedBundleAvailable === true
          : null,
      currentExecutionEligible:
        input.runtime?.currentBundleStatusObserved === true
          ? input.runtime?.currentExecutionEligible === true
          : null,
      currentInferenceMode:
        input.runtime?.currentBundleStatusObserved === true
          ? input.runtime?.currentInferenceMode ?? null
          : null,
      currentBundleBlockReasons:
        input.runtime?.currentBundleStatusObserved === true
          ? (input.runtime?.currentBundleBlockReasons ?? [])
            .map((reason) => String(reason ?? '').trim())
            .filter(Boolean)
            .slice(0, 16)
          : [],
      note: 'configuration_is_not_broker_order_authorization'
    },
    routing: {
      ...routing,
      history: {
        availability: 'not_in_execution_projection',
        statusReason: 'ANALYTICAL_HISTORY_EXCLUDED_FROM_ORDER_HOT_PATH',
        pointContract: 'router-weight-point-v1',
        points: [] as unknown[]
      }
    }
  };
}

/** A contract-valid zero-weight value used while a materialization is absent. */
export function unavailableCoordinatorExpertRouter(input: {
  symbol: string;
  now?: Date;
  statusReason: string;
}): Record<string, unknown> {
  const now = input.now && Number.isFinite(input.now.getTime())
    ? input.now
    : new Date();
  const value = buildCoordinatorExpertRouter({ now });
  return {
    ...value,
    materialization: {
      contractVersion: COORDINATOR_EXPERT_ROUTER_MATERIALIZATION_CONTRACT,
      symbol: input.symbol.trim().toUpperCase(),
      generatedAt: now.toISOString(),
      complete: false,
      refreshInProgress: true,
      statusReason: input.statusReason,
      rowsLoaded: 0,
      hardLimit: null,
      evidenceWindowStart: null,
      evidenceWindowEnd: now.toISOString()
    }
  };
}

export type ExpertRouterFilter = {
  task?: string;
  symbol?: string;
  horizon?: string;
  regime?: string;
  outcomeContract?: string;
};

/** Small, stable projection consumed by dashboards and the demo coordinator. */
export function selectExpertRouterView(
  portfolioValue: Record<string, unknown>,
  filter: ExpertRouterFilter = {}
): Record<string, unknown> {
  const routing = record(portfolioValue.routing);
  const history = record(routing.history);
  const matches = (value: UnknownRecord) =>
    (!filter.task || value.task === filter.task)
    && (!filter.symbol || value.symbol === filter.symbol)
    && (!filter.horizon || value.horizon === filter.horizon)
    && (!filter.regime || value.regime === filter.regime)
    && (!filter.outcomeContract || value.outcomeContract === filter.outcomeContract);
  const scopes = (Array.isArray(routing.scopes) ? routing.scopes : [])
    .map(record)
    .filter(matches);
  const scopeKeys = new Set(scopes.map((scope) => String(scope.scopeKey ?? '')));
  const points = (Array.isArray(history.points) ? history.points : [])
    .map(record)
    .filter((point) => scopeKeys.has(String(point.scopeKey ?? '')));
  return {
    contractVersion: routing.contractVersion ?? ROUTER_CONTRACT,
    generatedAt: portfolioValue.generatedAt ?? null,
    shadowOnly: true,
    executionAuthority: false,
    filter: {
      task: filter.task ?? null,
      symbol: filter.symbol ?? null,
      horizon: filter.horizon ?? null,
      regime: filter.regime ?? null,
      outcomeContract: filter.outcomeContract ?? null
    },
    policy: routing.policy ?? {},
    scopes,
    chart: {
      availability: history.availability ?? 'unavailable',
      statusReason: history.statusReason ?? 'NO_ROUTER_HISTORY',
      pointContract: history.pointContract ?? 'router-weight-point-v1',
      points
    }
  };
}

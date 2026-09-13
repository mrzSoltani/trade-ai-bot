export const MOMENTUM_THESIS_EXIT_SHADOW_CONTRACT_VERSION =
  'momentum-thesis-exit-shadow-v2' as const;
export const MOMENTUM_THESIS_EXIT_SHADOW_RULE_VERSION =
  'momentum-thesis-exit-rules-v1' as const;

export type MomentumThesisShadowAction = 'hold' | 'tighten' | 'close';
export type MomentumThesisHealth =
  | 'unavailable'
  | 'healthy'
  | 'softening'
  | 'failing';

export type MomentumThesisExitShadowInput = {
  direction: 'buy' | 'sell';
  currentR: number;
  maxFavorableR: number;
  givebackR: number;
  currentStopR: number;
  executionCostR: number;
  transactionCostEstimateComplete: boolean;
  consecutiveWeakBars: number;
  momentumEwmaR: number;
  momentumAccelerationR: number;
  directionalCloseDeltaR: number;
  directionalCloseLocation: number;
  directionalVolumeImpulse: number;
  liquiditySweepAgainstPosition: number;
  liquiditySweepWithPosition: number;
  volumeMomentumDivergence: number;
  microstructureWeaknessScore: number;
  marketFeatureQuality: number;
  entryTrendSupport: number;
  entryMomentumSupport: number;
  currentTrendSupport: number;
  currentMomentumSupport: number;
  currentStateAvailable: boolean;
  currentStateAgeSeconds: number | null;
  tickDynamicsAvailable: boolean;
  tickSignedMoveImbalance: number;
  tickMidReturn: number;
};

export type MomentumThesisExitShadowDecision = {
  contractVersion: typeof MOMENTUM_THESIS_EXIT_SHADOW_CONTRACT_VERSION;
  ruleVersion: typeof MOMENTUM_THESIS_EXIT_SHADOW_RULE_VERSION;
  evaluationMode: 'prospective_at_observation' | 'retrospective_projection';
  decisionObservedAt: string | null;
  action: MomentumThesisShadowAction;
  health: MomentumThesisHealth;
  adverseWitnesses: string[];
  healthyWitnesses: string[];
  independentAdverseGroups: string[];
  netProfitFloorR: number;
  suggestedStopR: number | null;
  evidenceAvailable: boolean;
  reasons: string[];
  researchOnly: true;
  shadowOnly: true;
  executionAuthority: false;
  changesBrokerStop: false;
  canWidenStop: false;
  canReversePosition: false;
};

export type MomentumThesisExitShadowEvaluationRow = {
  positionId: string;
  symbol: string;
  observedAt: string;
  availableAt: string;
  exitAdvantageR: number;
  decision: MomentumThesisExitShadowDecision;
};

export type MomentumThesisExitShadowSummary = {
  contractVersion: typeof MOMENTUM_THESIS_EXIT_SHADOW_CONTRACT_VERSION;
  rowsEvaluated: number;
  distinctPositions: number;
  independentDays: number;
  evidenceAvailableRows: number;
  actionCounts: Record<MomentumThesisShadowAction, number>;
  firstCloseRecommendations: number;
  firstCloseIndependentDays: number;
  beneficialCloseRecommendations: number;
  harmfulCloseRecommendations: number;
  neutralCloseRecommendations: number;
  recommendationPrecision: number | null;
  harmfulRecommendationRate: number | null;
  meanExitAdvantageR: number | null;
  meanExitAdvantageRLower95: number | null;
  researchGatePassed: boolean;
  researchGateReasons: string[];
  researchOnly: true;
  executionAllowed: false;
  automaticActivationAllowed: false;
};

export function isMomentumThesisExitShadowDecision(
  value: unknown
): value is MomentumThesisExitShadowDecision {
  if (!value || typeof value !== 'object') return false;
  const row = value as Record<string, unknown>;
  return row.contractVersion === MOMENTUM_THESIS_EXIT_SHADOW_CONTRACT_VERSION
    && (row.action === 'hold' || row.action === 'tighten' || row.action === 'close')
    && row.ruleVersion === MOMENTUM_THESIS_EXIT_SHADOW_RULE_VERSION
    && (
      row.evaluationMode === 'prospective_at_observation'
      || row.evaluationMode === 'retrospective_projection'
    )
    && (row.decisionObservedAt === null
      || (typeof row.decisionObservedAt === 'string'
        && Number.isFinite(Date.parse(row.decisionObservedAt))))
    && (row.evaluationMode !== 'prospective_at_observation'
      || typeof row.decisionObservedAt === 'string')
    && (
      row.health === 'unavailable'
      || row.health === 'healthy'
      || row.health === 'softening'
      || row.health === 'failing'
    )
    && Array.isArray(row.adverseWitnesses)
    && row.adverseWitnesses.every((reason) => typeof reason === 'string')
    && Array.isArray(row.healthyWitnesses)
    && row.healthyWitnesses.every((reason) => typeof reason === 'string')
    && Array.isArray(row.independentAdverseGroups)
    && row.independentAdverseGroups.every((group) => typeof group === 'string')
    && typeof row.netProfitFloorR === 'number'
    && Number.isFinite(row.netProfitFloorR)
    && (row.suggestedStopR === null
      || (typeof row.suggestedStopR === 'number' && Number.isFinite(row.suggestedStopR)))
    && typeof row.evidenceAvailable === 'boolean'
    && Array.isArray(row.reasons)
    && row.reasons.every((reason) => typeof reason === 'string')
    && row.researchOnly === true
    && row.shadowOnly === true
    && row.executionAuthority === false
    && row.changesBrokerStop === false
    && row.canWidenStop === false
    && row.canReversePosition === false;
}

const finite = (value: number, fallback = 0): number =>
  Number.isFinite(value) ? value : fallback;
const clamp = (value: number, minimum: number, maximum: number): number =>
  Math.max(minimum, Math.min(maximum, value));

type Witness = { reason: string; group: string };

function pushWitness(
  target: Witness[],
  condition: boolean,
  reason: string,
  group: string
): void {
  if (condition) target.push({ reason, group });
}

/**
 * Produce a causal, research-only opinion about an already-open position.
 *
 * The incumbent direction, stop and broker policy remain authoritative.  The
 * evaluator can neither reverse a position nor loosen protection.  A losing
 * trade receives an early-close hypothesis only when fresh Unified state and
 * high-quality market structure agree with at least three adverse witnesses
 * drawn from two independent evidence groups.
 */
export function evaluateMomentumThesisExitShadow(
  raw: MomentumThesisExitShadowInput,
  context: {
    mode?: 'prospective_at_observation' | 'retrospective_projection';
    observedAt?: unknown;
  } = {}
): MomentumThesisExitShadowDecision {
  const requestedProspective = context.mode === 'prospective_at_observation';
  const observedAtMs = context.observedAt instanceof Date
    ? context.observedAt.getTime()
    : Date.parse(String(context.observedAt ?? ''));
  const prospective = requestedProspective && Number.isFinite(observedAtMs);
  const evaluationMode = prospective
    ? 'prospective_at_observation' as const
    : 'retrospective_projection' as const;
  const decisionObservedAt = prospective
    ? new Date(observedAtMs).toISOString()
    : null;
  const currentR = finite(raw.currentR);
  const maxFavorableR = Math.max(0, finite(raw.maxFavorableR));
  const givebackR = Math.max(0, finite(raw.givebackR));
  const executionCostR = Math.max(0, finite(raw.executionCostR));
  const currentStopR = finite(raw.currentStopR, -1);
  const marketFeatureQuality = clamp(finite(raw.marketFeatureQuality), 0, 1);
  const currentStateAgeSeconds = raw.currentStateAgeSeconds === null
    ? null
    : Math.max(0, finite(raw.currentStateAgeSeconds, Number.POSITIVE_INFINITY));
  const currentStateFresh = raw.currentStateAvailable
    && currentStateAgeSeconds !== null
    && currentStateAgeSeconds <= 120;
  const costEvidenceAvailable = raw.transactionCostEstimateComplete
    && Number.isFinite(raw.executionCostR)
    && raw.executionCostR >= 0;
  const netProfitFloorR = Math.max(.15, executionCostR + .10);
  const side = raw.direction === 'sell' ? -1 : 1;
  const directionalTickImbalance = side * finite(raw.tickSignedMoveImbalance);
  const directionalTickReturn = side * finite(raw.tickMidReturn);

  const adverse: Witness[] = [];
  pushWitness(
    adverse,
    finite(raw.momentumEwmaR) <= -.03,
    'MOMENTUM_EWMA_ADVERSE',
    'momentum'
  );
  pushWitness(
    adverse,
    finite(raw.momentumAccelerationR) <= -.02,
    'MOMENTUM_ACCELERATION_ADVERSE',
    'momentum'
  );
  pushWitness(
    adverse,
    finite(raw.directionalCloseDeltaR) <= -.03,
    'DIRECTIONAL_CLOSE_ADVERSE',
    'price_path'
  );
  pushWitness(
    adverse,
    finite(raw.directionalCloseLocation) <= -.35,
    'CLOSE_LOCATION_ADVERSE',
    'price_path'
  );
  pushWitness(
    adverse,
    finite(raw.liquiditySweepAgainstPosition) > 0,
    'LIQUIDITY_SWEEP_AGAINST_POSITION',
    'liquidity'
  );
  pushWitness(
    adverse,
    finite(raw.volumeMomentumDivergence) > 0,
    'VOLUME_MOMENTUM_DIVERGENCE',
    'volume'
  );
  pushWitness(
    adverse,
    finite(raw.microstructureWeaknessScore) >= 2,
    'MICROSTRUCTURE_WEAKNESS',
    'microstructure'
  );
  pushWitness(
    adverse,
    currentStateFresh && finite(raw.currentMomentumSupport) <= -.25,
    'CURRENT_MOMENTUM_SUPPORT_COLLAPSED',
    'unified_state'
  );
  pushWitness(
    adverse,
    currentStateFresh
      && finite(raw.entryTrendSupport) > 0
      && finite(raw.currentTrendSupport) <= -.20,
    'ENTRY_TREND_THESIS_INVALIDATED',
    'unified_state'
  );
  pushWitness(
    adverse,
    currentStateFresh
      && finite(raw.entryMomentumSupport) > 0
      && finite(raw.currentMomentumSupport) <= -.20,
    'ENTRY_MOMENTUM_THESIS_INVALIDATED',
    'unified_state'
  );
  pushWitness(
    adverse,
    raw.tickDynamicsAvailable
      && directionalTickImbalance <= -.20
      && directionalTickReturn < 0,
    'TICK_FLOW_ADVERSE',
    'tick_flow'
  );
  pushWitness(
    adverse,
    Math.max(0, Math.trunc(finite(raw.consecutiveWeakBars))) >= 2,
    'CONSECUTIVE_WEAK_CLOSED_BARS',
    'price_path'
  );

  const healthy: Witness[] = [];
  pushWitness(
    healthy,
    finite(raw.momentumEwmaR) >= .03,
    'MOMENTUM_EWMA_HEALTHY',
    'momentum'
  );
  pushWitness(
    healthy,
    finite(raw.momentumAccelerationR) >= .01,
    'MOMENTUM_ACCELERATION_HEALTHY',
    'momentum'
  );
  pushWitness(
    healthy,
    finite(raw.directionalCloseDeltaR) >= .03,
    'DIRECTIONAL_CLOSE_HEALTHY',
    'price_path'
  );
  pushWitness(
    healthy,
    finite(raw.directionalVolumeImpulse) >= .20,
    'DIRECTIONAL_VOLUME_IMPULSE_HEALTHY',
    'volume'
  );
  pushWitness(
    healthy,
    finite(raw.liquiditySweepWithPosition) > 0,
    'LIQUIDITY_SWEEP_WITH_POSITION',
    'liquidity'
  );
  pushWitness(
    healthy,
    currentStateFresh && finite(raw.currentMomentumSupport) >= .20,
    'CURRENT_MOMENTUM_SUPPORT_HEALTHY',
    'unified_state'
  );
  pushWitness(
    healthy,
    raw.tickDynamicsAvailable
      && directionalTickImbalance >= .20
      && directionalTickReturn > 0,
    'TICK_FLOW_HEALTHY',
    'tick_flow'
  );

  const adverseGroups = [...new Set(adverse.map((item) => item.group))];
  const evidenceAvailable = marketFeatureQuality >= .70
    && costEvidenceAvailable;
  const reliableFailureEvidence = evidenceAvailable
    && currentStateFresh
    && adverse.length >= 3
    && adverseGroups.length >= 2;
  const profitableWeaknessEvidence = evidenceAvailable
    && adverse.length >= 2
    && adverseGroups.length >= 2;
  const materialGiveback = givebackR >= Math.max(.25, .35 * maxFavorableR);
  const profitIsWorthCapturing = currentR >= netProfitFloorR;
  const profitProtectionCohort = maxFavorableR >= .50;

  let action: MomentumThesisShadowAction = 'hold';
  const reasons: string[] = [];

  if (!evidenceAvailable) {
    reasons.push('SHADOW_EVIDENCE_INCOMPLETE');
  } else if (
    currentR < 0
    && maxFavorableR < .50
    && reliableFailureEvidence
  ) {
    action = 'close';
    reasons.push('EARLY_THESIS_FAILURE_CLOSE_HYPOTHESIS');
  } else if (
    profitProtectionCohort
    && profitIsWorthCapturing
    && materialGiveback
    && adverse.length >= 3
    && adverseGroups.length >= 2
  ) {
    action = 'close';
    reasons.push('MOMENTUM_FAILURE_PROFIT_CAPTURE_HYPOTHESIS');
  } else if (
    profitProtectionCohort
    && profitableWeaknessEvidence
  ) {
    action = 'tighten';
    reasons.push('MOMENTUM_SOFTENING_TIGHTEN_HYPOTHESIS');
  } else if (
    profitProtectionCohort
    && healthy.length >= 2
    && adverse.length <= 1
  ) {
    reasons.push('HEALTHY_MOMENTUM_DELAY_TRAIL_HYPOTHESIS');
  } else {
    reasons.push('NO_PROVEN_SHADOW_INTERVENTION');
  }

  // A Shadow tightening suggestion is deliberately bounded below the current
  // executable mark and can only improve the existing stop.  If those two
  // constraints cannot both hold, no synthetic stop is emitted.
  const maximumExecutableStopR = currentR - .05;
  const candidateStopR = Math.min(
    maximumExecutableStopR,
    Math.max(netProfitFloorR, maxFavorableR - Math.max(.30, .25 * maxFavorableR))
  );
  const suggestedStopR = action === 'tighten'
    && candidateStopR > currentStopR + .05
    ? candidateStopR
    : null;

  const health: MomentumThesisHealth = !evidenceAvailable
    ? 'unavailable'
    : adverse.length >= 3 && adverseGroups.length >= 2
      ? 'failing'
      : adverse.length >= 2
        ? 'softening'
        : healthy.length >= 2
          ? 'healthy'
          : 'softening';

  return {
    contractVersion: MOMENTUM_THESIS_EXIT_SHADOW_CONTRACT_VERSION,
    ruleVersion: MOMENTUM_THESIS_EXIT_SHADOW_RULE_VERSION,
    evaluationMode,
    decisionObservedAt,
    action,
    health,
    adverseWitnesses: adverse.map((item) => item.reason),
    healthyWitnesses: healthy.map((item) => item.reason),
    independentAdverseGroups: adverseGroups,
    netProfitFloorR,
    suggestedStopR,
    evidenceAvailable,
    reasons,
    researchOnly: true,
    shadowOnly: true,
    executionAuthority: false,
    changesBrokerStop: false,
    canWidenStop: false,
    canReversePosition: false
  };
}

const mean = (values: number[]): number =>
  values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);

/**
 * Evaluate the first Shadow close opinion per completed position.  All rows
 * of a position become available together at broker close, so no row is used
 * before `availableAt`; day-blocked uncertainty prevents thousands of minute
 * states from being mistaken for thousands of independent trades.
 */
export function summarizeMomentumThesisExitShadow(
  rows: readonly MomentumThesisExitShadowEvaluationRow[]
): MomentumThesisExitShadowSummary {
  const valid = rows.filter((row) =>
    Boolean(row.positionId)
    && Boolean(row.symbol)
    && Number.isFinite(new Date(row.observedAt).getTime())
    && Number.isFinite(new Date(row.availableAt).getTime())
    && new Date(row.availableAt).getTime() >= new Date(row.observedAt).getTime()
    && Number.isFinite(row.exitAdvantageR)
    && row.decision.contractVersion === MOMENTUM_THESIS_EXIT_SHADOW_CONTRACT_VERSION
    && row.decision.executionAuthority === false
    && row.decision.researchOnly === true
  ).sort((left, right) =>
    new Date(left.observedAt).getTime() - new Date(right.observedAt).getTime()
  );
  const positions = new Set(valid.map((row) => row.positionId));
  const days = new Set(valid.map((row) => row.availableAt.slice(0, 10)));
  const actionCounts: Record<MomentumThesisShadowAction, number> = {
    hold: 0,
    tighten: 0,
    close: 0
  };
  for (const row of valid) actionCounts[row.decision.action] += 1;

  const firstCloseByPosition = new Map<string, MomentumThesisExitShadowEvaluationRow>();
  for (const row of valid) {
    if (
      row.decision.action === 'close'
      && row.decision.evidenceAvailable
      && !firstCloseByPosition.has(row.positionId)
    ) firstCloseByPosition.set(row.positionId, row);
  }
  const acted = [...firstCloseByPosition.values()];
  const actedDays = new Set(acted.map((row) => row.availableAt.slice(0, 10)));
  const advantages = acted.map((row) => row.exitAdvantageR);
  const beneficial = advantages.filter((value) => value > .01).length;
  const harmful = advantages.filter((value) => value < -.01).length;
  const neutral = advantages.length - beneficial - harmful;

  const advantagesByDay = new Map<string, number[]>();
  for (const row of acted) {
    const day = row.availableAt.slice(0, 10);
    const previous = advantagesByDay.get(day) ?? [];
    previous.push(row.exitAdvantageR);
    advantagesByDay.set(day, previous);
  }
  const dayMeans = [...advantagesByDay.values()].map(mean);
  const meanAdvantage = advantages.length ? mean(advantages) : null;
  let lower95: number | null = null;
  if (dayMeans.length >= 20) {
    const dayMean = mean(dayMeans);
    const variance = dayMeans.reduce(
      (sum, value) => sum + ((value - dayMean) ** 2),
      0
    ) / Math.max(1, dayMeans.length - 1);
    lower95 = dayMean - (1.96 * Math.sqrt(variance / dayMeans.length));
  }
  const precision = advantages.length ? beneficial / advantages.length : null;
  const harmfulRate = advantages.length ? harmful / advantages.length : null;

  const researchGateReasons: string[] = [];
  if (valid.length < 1_000) researchGateReasons.push('MINIMUM_1000_OBSERVATIONS_NOT_MET');
  if (positions.size < 100) researchGateReasons.push('MINIMUM_100_POSITIONS_NOT_MET');
  if (days.size < 20) researchGateReasons.push('MINIMUM_20_INDEPENDENT_DAYS_NOT_MET');
  if (advantages.length < 50) researchGateReasons.push('MINIMUM_50_FIRST_CLOSE_ACTIONS_NOT_MET');
  if (actedDays.size < 20) researchGateReasons.push('MINIMUM_20_FIRST_CLOSE_ACTION_DAYS_NOT_MET');
  if (precision === null || precision < .60) researchGateReasons.push('RECOMMENDATION_PRECISION_BELOW_60_PERCENT');
  if (harmfulRate === null || harmfulRate > .20) researchGateReasons.push('HARMFUL_RECOMMENDATION_RATE_ABOVE_20_PERCENT');
  if (meanAdvantage === null || meanAdvantage < .03) researchGateReasons.push('MEAN_EXIT_ADVANTAGE_BELOW_POINT_03R');
  if (lower95 === null || lower95 <= 0) researchGateReasons.push('DAY_BLOCKED_LOWER_95_NOT_POSITIVE');

  return {
    contractVersion: MOMENTUM_THESIS_EXIT_SHADOW_CONTRACT_VERSION,
    rowsEvaluated: valid.length,
    distinctPositions: positions.size,
    independentDays: days.size,
    evidenceAvailableRows: valid.filter((row) => row.decision.evidenceAvailable).length,
    actionCounts,
    firstCloseRecommendations: advantages.length,
    firstCloseIndependentDays: actedDays.size,
    beneficialCloseRecommendations: beneficial,
    harmfulCloseRecommendations: harmful,
    neutralCloseRecommendations: neutral,
    recommendationPrecision: precision,
    harmfulRecommendationRate: harmfulRate,
    meanExitAdvantageR: meanAdvantage,
    meanExitAdvantageRLower95: lower95,
    researchGatePassed: researchGateReasons.length === 0,
    researchGateReasons,
    researchOnly: true,
    executionAllowed: false,
    automaticActivationAllowed: false
  };
}

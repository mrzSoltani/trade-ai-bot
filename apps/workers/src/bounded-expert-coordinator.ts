export const BOUNDED_EXPERT_BLEND_CONTRACT_VERSION =
  'bounded-demo-expert-blend-v1' as const;
export const FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION =
  'cost_adjusted_first_passage_feedback_v1' as const;
export const NEXT_OPEN_FILL_POLICY =
  'next_m1_open_after_decision_v1' as const;

export type CoordinatorProbabilityVector = {
  buy: number;
  flat: number;
  sell: number;
};

export type CoordinatorBaselineHead = {
  horizonMinutes: number;
  status: 'predicted' | 'waiting' | 'failed';
  pUp: number;
  pDown: number;
  pFlat: number;
};

export type CoordinatorExpertOpinion = {
  modelVersion?: unknown;
  modelType?: unknown;
  symbol?: unknown;
  timeframe?: unknown;
  timestamp?: unknown;
  horizon?: unknown;
  prediction?: unknown;
  probabilityUp?: unknown;
  probabilityDown?: unknown;
  probabilityNoTrade?: unknown;
  metadata?: unknown;
};

type RouterWeight = {
  expertId?: unknown;
  sourceModelVersions?: unknown;
  lineage?: unknown;
  weight?: unknown;
  eligible?: unknown;
  reasons?: unknown;
  evidence?: unknown;
  demoAdvisoryWeight?: unknown;
  demoColdStartEligible?: unknown;
  demoColdStartReasons?: unknown;
};

type RouterScope = {
  scopeKey?: unknown;
  task?: unknown;
  symbol?: unknown;
  horizon?: unknown;
  regime?: unknown;
  outcomeContract?: unknown;
  feedbackContractVersion?: unknown;
  labelContractVersion?: unknown;
  fillPolicy?: unknown;
  costModelVersion?: unknown;
  status?: unknown;
  statusReason?: unknown;
  weights?: unknown;
};

export type CoordinatorExpertPortfolio = {
  contractVersion?: unknown;
  routing?: unknown;
};

export type ExpertBlendOpinionAudit = {
  expertId: string;
  algorithm: string;
  modelVersion: string;
  modelStatus: string;
  routerWeight: number;
  effectiveWeight: number;
  probabilities: CoordinatorProbabilityVector;
  evidenceReasons: string[];
  statusReasons: string[];
  evidence: Record<string, unknown>;
};

export type ExpertBlendHorizonAudit = {
  horizonMinutes: number;
  scopeKey: string | null;
  scopeStatus: string;
  before: CoordinatorProbabilityVector;
  after: CoordinatorProbabilityVector;
  externalWeight: number;
  opinions: ExpertBlendOpinionAudit[];
  reasons: string[];
};

export type BoundedExpertBlendAudit = {
  schemaVersion: typeof BOUNDED_EXPERT_BLEND_CONTRACT_VERSION;
  demoOnly: true;
  singleCoordinator: true;
  executionAuthority: false;
  applied: boolean;
  symbol: string;
  timestamp: string;
  session: string;
  stateVersion: string;
  labelContractVersion: string;
  costModelVersion: string;
  outcomeContractVersion: typeof FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION;
  maximumExternalWeight: number;
  effectiveExternalWeight: number;
  before: CoordinatorProbabilityVector;
  after: CoordinatorProbabilityVector;
  perHorizon: ExpertBlendHorizonAudit[];
  reasons: string[];
};

export type BoundedExpertBlendInput = {
  demoCandidate: boolean;
  tradingMode: string;
  liveTradingEnabled: boolean;
  symbol: string;
  timestamp: string;
  stateVersion: string;
  labelContractVersion: string;
  costModelVersion: string;
  heads: CoordinatorBaselineHead[];
  horizonWeights: Partial<Record<5 | 15 | 30, number>>;
  opinions: CoordinatorExpertOpinion[];
  portfolio: CoordinatorExpertPortfolio | null;
  maximumExternalWeight?: number;
};

const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

const record = (value: unknown): Record<string, unknown> =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};

const strings = (value: unknown): string[] =>
  (Array.isArray(value) ? value : [])
    .map((item) => String(item ?? '').trim())
    .filter(Boolean)
    .slice(0, 16);

const normalizedText = (value: unknown): string =>
  String(value ?? '').trim().toLowerCase().replace(/[\s-]+/g, '_');

const unique = (values: string[]): string[] => [...new Set(values)];

const emptyVector = (): CoordinatorProbabilityVector => ({
  buy: 0,
  flat: 1,
  sell: 0
});

/**
 * Accept a three-class probability vector only when all masses are finite,
 * bounded, and already close to a normalized distribution. Small floating
 * point drift is normalized; malformed model output fails closed.
 */
export function normalizeCoordinatorProbabilities(input: {
  buy: unknown;
  flat: unknown;
  sell: unknown;
}): CoordinatorProbabilityVector | null {
  const buy = finite(input.buy);
  const flat = finite(input.flat);
  const sell = finite(input.sell);
  if (
    buy === null || flat === null || sell === null
    || buy < 0 || buy > 1
    || flat < 0 || flat > 1
    || sell < 0 || sell > 1
  ) return null;
  const total = buy + flat + sell;
  if (!(total > Number.EPSILON) || Math.abs(total - 1) > .08) return null;
  return { buy: buy / total, flat: flat / total, sell: sell / total };
}

/**
 * Reapply an already validated external-expert convex mixture to a different
 * coordinator-owned baseline (for example, after internal factor
 * calibration). This preserves the expert's exact nominal share without
 * treating the calibration transform as another external advisor.
 */
export function rebaseBoundedExpertBlend(
  coordinatorBaseline: CoordinatorProbabilityVector,
  blend: Pick<BoundedExpertBlendAudit,
    'applied' | 'effectiveExternalWeight' | 'before' | 'after'>
): CoordinatorProbabilityVector {
  const baseline = normalizeCoordinatorProbabilities(coordinatorBaseline);
  if (!baseline) return emptyVector();
  const weight = finite(blend.effectiveExternalWeight);
  if (!blend.applied || weight === null || !(weight > 0) || weight > .15) {
    return baseline;
  }
  const recover = (after: number, before: number): number =>
    (after - ((1 - weight) * before)) / weight;
  const rawOpinion = {
    buy: recover(blend.after.buy, blend.before.buy),
    flat: recover(blend.after.flat, blend.before.flat),
    sell: recover(blend.after.sell, blend.before.sell)
  };
  // Permit only floating-point dust around [0,1]. A malformed audit never
  // receives a second chance to influence the coordinator.
  if (Object.values(rawOpinion).some((value) =>
    !Number.isFinite(value) || value < -1e-9 || value > 1 + 1e-9
  )) return baseline;
  const opinion = normalizeCoordinatorProbabilities({
    buy: Math.max(0, Math.min(1, rawOpinion.buy)),
    flat: Math.max(0, Math.min(1, rawOpinion.flat)),
    sell: Math.max(0, Math.min(1, rawOpinion.sell))
  });
  if (!opinion) return baseline;
  return normalizeCoordinatorProbabilities({
    buy: ((1 - weight) * baseline.buy) + (weight * opinion.buy),
    flat: ((1 - weight) * baseline.flat) + (weight * opinion.flat),
    sell: ((1 - weight) * baseline.sell) + (weight * opinion.sell)
  }) ?? baseline;
}

export function coordinatorMarketSessionAt(timestamp: string): string {
  const parsed = new Date(timestamp);
  if (!Number.isFinite(parsed.getTime())) return 'unknown';
  const hour = parsed.getUTCHours();
  if (hour >= 12 && hour < 16) return 'london_new_york_overlap';
  if (hour >= 7 && hour < 12) return 'london';
  if (hour >= 16 && hour < 21) return 'new_york';
  if (hour < 7) return 'asia';
  return 'off_session';
}

/** Keep this mapping identical to the evidence router's canonical families. */
export function canonicalCoordinatorExpert(value: unknown): string | null {
  const algorithm = normalizedText(value);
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
  if (algorithm.includes('cross_asset_gnn') || algorithm.includes('cross_asset_sgc')) {
    return 'cross_asset_gnn';
  }
  if (algorithm.includes('candlestick_vision') || algorithm.includes('candle_patch_attention')) {
    return 'candlestick_vision';
  }
  if (
    algorithm.includes('offline_cql')
    || algorithm.includes('discrete_cql')
    || algorithm.includes('terminal_contextual_cql')
  ) {
    return 'offline_cql';
  }
  if (algorithm.includes('timesfm')) return 'timesfm_foundation';
  // Kronos and Chronos are independent model families. Kronos must be checked
  // first so its financial-foundation evidence is never pooled with Chronos.
  if (algorithm.includes('kronos')) return 'kronos_financial_foundation';
  if (algorithm.includes('chronos')) return 'chronos_foundation';
  if (algorithm.includes('lightgbm')) return 'lightgbm_coordinator';
  return null;
}

function aggregateHeads(
  values: Array<{ horizonMinutes: number; probabilities: CoordinatorProbabilityVector }>,
  weights: Partial<Record<5 | 15 | 30, number>>
): CoordinatorProbabilityVector {
  const usable = values.filter((item) =>
    item.horizonMinutes === 5 || item.horizonMinutes === 15 || item.horizonMinutes === 30
  );
  const total = usable.reduce((sum, item) =>
    sum + Math.max(0, finite(weights[item.horizonMinutes as 5 | 15 | 30]) ?? 0), 0);
  if (!(total > Number.EPSILON)) return emptyVector();
  const output = usable.reduce((sum, item) => {
    const weight = Math.max(0, finite(weights[item.horizonMinutes as 5 | 15 | 30]) ?? 0);
    return {
      buy: sum.buy + (item.probabilities.buy * weight),
      flat: sum.flat + (item.probabilities.flat * weight),
      sell: sum.sell + (item.probabilities.sell * weight)
    };
  }, { buy: 0, flat: 0, sell: 0 });
  return normalizeCoordinatorProbabilities({
    buy: output.buy / total,
    flat: output.flat / total,
    sell: output.sell / total
  }) ?? emptyVector();
}

function portfolioScopes(portfolio: CoordinatorExpertPortfolio | null): RouterScope[] {
  if (
    portfolio?.contractVersion !== 'algorithm-expert-portfolio-v1'
    && portfolio?.contractVersion !== 'algorithm-expert-portfolio-v2'
  ) return [];
  const routing = record(portfolio.routing);
  if (
    routing.contractVersion !== 'bounded-shadow-algorithm-moe-v1'
    && routing.contractVersion !== 'bounded-demo-advisory-algorithm-moe-v2'
  ) return [];
  return (Array.isArray(routing.scopes) ? routing.scopes : [])
    .filter((item): item is RouterScope => item !== null && typeof item === 'object');
}

function exactOpinion(input: BoundedExpertBlendInput, value: CoordinatorExpertOpinion, horizon: number): {
  expertId: string;
  modelVersion: string;
  modelStatus: string;
  algorithm: string;
  stateVersion: string;
  featureSetVersion: string;
  labelContractVersion: string;
  fillPolicy: string;
  costModelVersion: string;
  probabilities: CoordinatorProbabilityVector;
} | null {
  const metadata = record(value.metadata);
  const expertId = canonicalCoordinatorExpert(metadata.algorithm ?? metadata.source);
  const modelVersion = String(value.modelVersion ?? '').trim();
  const timestamp = new Date(String(value.timestamp ?? ''));
  const expectedTimestamp = new Date(input.timestamp);
  const probabilities = normalizeCoordinatorProbabilities({
    buy: value.probabilityUp,
    flat: value.probabilityNoTrade,
    sell: value.probabilityDown
  });
  if (
    !expertId || expertId === 'lightgbm_coordinator'
    || !modelVersion || !probabilities
    || String(value.symbol ?? '').trim().toUpperCase() !== input.symbol.trim().toUpperCase()
    || String(value.timeframe ?? '').trim().toUpperCase() !== 'M1'
    || String(value.horizon ?? '').trim().toLowerCase() !== `${horizon}m`
    || !Number.isFinite(timestamp.getTime())
    || !Number.isFinite(expectedTimestamp.getTime())
    || timestamp.getTime() !== expectedTimestamp.getTime()
    || metadata.researchOnly !== true
    || metadata.feedbackEligible !== true
    || metadata.executionEligible !== false
    // External experts are intentionally heterogeneous. Their state and
    // feature contracts must be explicit, but must not impersonate the
    // coordinator's 242-feature state. Exact compatibility with the selected
    // Router lineage is checked below before any weight is applied.
    || !String(metadata.stateVersion ?? '').trim()
    || !String(metadata.featureSetVersion ?? '').trim()
    || String(metadata.labelContractVersion ?? '') !== input.labelContractVersion
    || String(metadata.fillPolicy ?? '') !== NEXT_OPEN_FILL_POLICY
    || String(metadata.costModelVersion ?? '') !== input.costModelVersion
  ) return null;
  return {
    expertId,
    modelVersion,
    modelStatus: String(metadata.modelStatus ?? 'unknown').trim().slice(0, 80),
    algorithm: String(metadata.algorithm ?? metadata.source ?? '').trim(),
    stateVersion: String(metadata.stateVersion ?? ''),
    featureSetVersion: String(metadata.featureSetVersion ?? ''),
    labelContractVersion: String(metadata.labelContractVersion ?? ''),
    fillPolicy: String(metadata.fillPolicy ?? ''),
    costModelVersion: String(metadata.costModelVersion ?? ''),
    probabilities
  };
}

function blendHorizon(
  input: BoundedExpertBlendInput,
  horizon: 5 | 15 | 30,
  before: CoordinatorProbabilityVector,
  session: string,
  maximumExternalWeight: number,
  scopes: RouterScope[]
): ExpertBlendHorizonAudit {
  const expectedOutcomeContract = [
    FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION,
    input.labelContractVersion,
    NEXT_OPEN_FILL_POLICY,
    input.costModelVersion
  ].join(':');
  const expectedScopeKey = [
    input.symbol.trim().toUpperCase(),
    `${horizon}m`,
    session,
    expectedOutcomeContract
  ].join('|');
  const scope = scopes.find((item) =>
    String(item.task ?? '') === 'directional_entry'
    && String(item.symbol ?? '').toUpperCase() === input.symbol.trim().toUpperCase()
    && String(item.horizon ?? '').toLowerCase() === `${horizon}m`
    && String(item.regime ?? '') === session
    && String(item.outcomeContract ?? '') === expectedOutcomeContract
    && String(item.feedbackContractVersion ?? '') === FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION
    && String(item.labelContractVersion ?? '') === input.labelContractVersion
    && String(item.fillPolicy ?? '') === NEXT_OPEN_FILL_POLICY
    && String(item.costModelVersion ?? '') === input.costModelVersion
  );
  const base = {
    horizonMinutes: horizon,
    scopeKey: scope
      ? String(scope.scopeKey ?? `directional_entry:${expectedScopeKey}`)
      : null,
    scopeStatus: String(scope?.status ?? 'unavailable'),
    before,
    after: before,
    externalWeight: 0,
    opinions: [] as ExpertBlendOpinionAudit[],
    reasons: [] as string[]
  };
  if (!scope) return { ...base, reasons: ['EXPERT_ROUTER_SCOPE_UNAVAILABLE'] };
  const fullEvidenceScope = scope.status === 'weighted_shadow'
    && scope.statusReason === 'AT_LEAST_TWO_EXPERTS_PASSED_MATURE_PREQUENTIAL_GATE';
  const demoColdStartScope = scope.status === 'bounded_demo_cold_start'
    && scope.statusReason === 'REAL_MATURE_EVIDENCE_PASSED_BOUNDED_DEMO_COLD_START_GATE';
  if (!fullEvidenceScope && !demoColdStartScope) {
    return { ...base, reasons: ['EXPERT_ROUTER_MATURE_COMPETITION_NOT_READY'] };
  }
  const routerWeights = (Array.isArray(scope.weights) ? scope.weights : [])
    .filter((item): item is RouterWeight => item !== null && typeof item === 'object');
  const eligible = new Map<string, {
    weight: number;
    reasons: string[];
    evidence: Record<string, unknown>;
    sourceModelVersions: Set<string>;
    lineage: Record<string, unknown>;
  }>();
  const evidenceAgeDays = (evidence: Record<string, unknown>): number => {
    const lastEvidenceAt = new Date(String(evidence.lastEvidenceAt ?? ''));
    const decisionAt = new Date(input.timestamp);
    return Number.isFinite(lastEvidenceAt.getTime())
      && Number.isFinite(decisionAt.getTime())
      ? (decisionAt.getTime() - lastEvidenceAt.getTime()) / 86_400_000
      : Number.POSITIVE_INFINITY;
  };
  const lineageMatchesDecisionContract = (
    item: RouterWeight,
    expertId: string
  ): boolean => {
    const lineage = record(item.lineage);
    const sourceModelVersions = strings(item.sourceModelVersions);
    return sourceModelVersions.length > 0
      && canonicalCoordinatorExpert(lineage.algorithm) === expertId
      // State/features are expert-local. The current prediction is matched to
      // these exact values later; only the decision/feedback contract is
      // shared with the coordinator.
      && Boolean(String(lineage.stateVersion ?? '').trim())
      && Boolean(String(lineage.featureSetVersion ?? '').trim())
      && String(lineage.labelContractVersion ?? '') === input.labelContractVersion
      && String(lineage.fillPolicy ?? '') === NEXT_OPEN_FILL_POLICY
      && String(lineage.costModelVersion ?? '') === input.costModelVersion
      && String(lineage.feedbackContractVersion ?? '')
        === FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION;
  };
  const fullMatureEvidencePassed = (
    evidence: Record<string, unknown>,
    item: RouterWeight,
    expertId: string
  ): boolean => {
    const mature = finite(evidence.maturePredictions) ?? 0;
    const active = finite(evidence.activePredictions) ?? 0;
    const days = finite(evidence.independentDays) ?? 0;
    const hit = finite(evidence.activeHitRate) ?? 0;
    const net = finite(evidence.netDirectionalReturn) ?? 0;
    const average = finite(evidence.averageDirectionalReturn) ?? 0;
    const successes = hit * active;
    const z = 1.96;
    const denominator = active > 0 ? 1 + (z * z / active) : 1;
    const centre = active > 0 ? hit + (z * z / (2 * active)) : 0;
    const margin = active > 0
      ? z * Math.sqrt(
          (hit * (1 - hit) / active) + (z * z / (4 * active * active))
        )
      : 0;
    const lowerHit = active > 0
      ? Math.max(0, (centre - margin) / denominator)
      : 0;
    return item.eligible === true
      && strings(item.reasons).includes('MATURE_PREQUENTIAL_EVIDENCE_PASSED')
      && mature >= 48
      && active >= 24
      && days >= 3
      && successes >= 0
      && lowerHit > (1 / 3)
      && net > 0
      && average > 0
      && evidenceAgeDays(evidence) >= 0
      && evidenceAgeDays(evidence) <= 14
      && lineageMatchesDecisionContract(item, expertId);
  };
  const coldStartEvidencePassed = (
    evidence: Record<string, unknown>,
    item: RouterWeight
  ): boolean => {
    const mature = finite(evidence.maturePredictions) ?? 0;
    const active = finite(evidence.activePredictions) ?? 0;
    const days = finite(evidence.independentDays) ?? 0;
    const hit = finite(evidence.activeHitRate) ?? 0;
    const net = finite(evidence.netDirectionalReturn) ?? 0;
    const average = finite(evidence.averageDirectionalReturn) ?? 0;
    const expertId = String(item.expertId ?? '').trim();
    const ageDays = evidenceAgeDays(evidence);
    return item.demoColdStartEligible === true
      && mature >= 12
      && active >= 6
      && days >= 2
      && hit > .50
      && net > 0
      && average > 0
      && ageDays >= 0
      && ageDays <= 14
      && lineageMatchesDecisionContract(item, expertId);
  };
  const fullCompetitionCount = routerWeights.filter((item) => {
    const expertId = String(item.expertId ?? '').trim();
    return Boolean(expertId)
      && fullMatureEvidencePassed(record(item.evidence), item, expertId)
      && (finite(item.weight) ?? 0) > 0;
  }).length;
  for (const item of routerWeights) {
    const expertId = String(item.expertId ?? '').trim();
    const demoAdvisoryWeight = finite(item.demoAdvisoryWeight);
    const evidenceReasons = strings(item.reasons);
    const evidence = record(item.evidence);
    const fullEvidencePassed = fullEvidenceScope
      && expertId !== 'lightgbm_coordinator'
      && fullMatureEvidencePassed(evidence, item, expertId)
      && demoAdvisoryWeight !== null
      && demoAdvisoryWeight > 0;
    const coldEvidencePassed = demoColdStartScope
      && expertId !== 'lightgbm_coordinator'
      && demoAdvisoryWeight !== null
      && demoAdvisoryWeight > 0
      && coldStartEvidencePassed(evidence, item);
    if (!expertId || (!fullEvidencePassed && !coldEvidencePassed)) continue;
    eligible.set(expertId, {
      weight: Math.min(.15, demoAdvisoryWeight!),
      reasons: unique([
        ...evidenceReasons,
        ...strings(item.demoColdStartReasons),
        ...(coldEvidencePassed
          ? ['BOUNDED_DEMO_COLD_START_EVIDENCE_PASSED']
          : [])
      ]),
      evidence,
      sourceModelVersions: new Set(strings(item.sourceModelVersions)),
      lineage: record(item.lineage)
    });
  }
  if (fullEvidenceScope && fullCompetitionCount < 2) {
    return { ...base, reasons: ['EXPERT_ROUTER_ELIGIBLE_COMPETITION_INVALID'] };
  }
  if (demoColdStartScope && eligible.size < 1) {
    return { ...base, reasons: ['EXPERT_ROUTER_COLD_START_EVIDENCE_INVALID'] };
  }
  const exact = input.opinions.flatMap((opinion) => {
    const normalized = exactOpinion(input, opinion, horizon);
    return normalized ? [normalized] : [];
  });
  const byExpert = new Map<string, typeof exact>();
  for (const opinion of exact) {
    byExpert.set(opinion.expertId, [...(byExpert.get(opinion.expertId) ?? []), opinion]);
  }
  const audits: ExpertBlendOpinionAudit[] = [];
  const reasons: string[] = [];
  for (const [expertId, current] of byExpert) {
    const evidence = eligible.get(expertId);
    if (!evidence) continue;
    const lineageCompatible = current.filter((opinion) =>
      evidence.sourceModelVersions.has(opinion.modelVersion)
      && canonicalCoordinatorExpert(evidence.lineage.algorithm) === expertId
      && opinion.stateVersion === String(evidence.lineage.stateVersion ?? '')
      && opinion.featureSetVersion === String(evidence.lineage.featureSetVersion ?? '')
      && opinion.labelContractVersion === String(evidence.lineage.labelContractVersion ?? '')
      && opinion.fillPolicy === String(evidence.lineage.fillPolicy ?? '')
      && opinion.costModelVersion === String(evidence.lineage.costModelVersion ?? '')
    );
    if (!lineageCompatible.length) {
      reasons.push(`EXPERT_CURRENT_LINEAGE_CONTRACT_MISMATCH:${expertId}`);
      continue;
    }
    if (lineageCompatible.length !== 1) {
      reasons.push(`EXPERT_CURRENT_VERSION_AMBIGUOUS:${expertId}`);
      continue;
    }
    const selected = lineageCompatible[0]!;
    audits.push({
      expertId,
      algorithm: selected.algorithm,
      modelVersion: selected.modelVersion,
      modelStatus: selected.modelStatus,
      routerWeight: evidence.weight,
      effectiveWeight: evidence.weight,
      probabilities: selected.probabilities,
      evidenceReasons: evidence.reasons,
      statusReasons: [
        `MODEL_STATUS_${(selected.modelStatus || 'unknown')
          .toUpperCase().replace(/[^A-Z0-9_]/g, '_')}`,
        ...evidence.reasons
      ],
      evidence: evidence.evidence
    });
  }
  const rawExternalWeight = audits.reduce((sum, item) => sum + item.effectiveWeight, 0);
  if (!(rawExternalWeight > 0)) {
    return {
      ...base,
      reasons: unique([...reasons, 'NO_EXACT_MATURE_EXPERT_OPINION'])
    };
  }
  const scale = rawExternalWeight > maximumExternalWeight
    ? maximumExternalWeight / rawExternalWeight
    : 1;
  audits.forEach((item) => { item.effectiveWeight *= scale; });
  const externalWeight = audits.reduce((sum, item) => sum + item.effectiveWeight, 0);
  const after = normalizeCoordinatorProbabilities({
    buy: ((1 - externalWeight) * before.buy)
      + audits.reduce((sum, item) => sum + item.effectiveWeight * item.probabilities.buy, 0),
    flat: ((1 - externalWeight) * before.flat)
      + audits.reduce((sum, item) => sum + item.effectiveWeight * item.probabilities.flat, 0),
    sell: ((1 - externalWeight) * before.sell)
      + audits.reduce((sum, item) => sum + item.effectiveWeight * item.probabilities.sell, 0)
  });
  if (!after) {
    return { ...base, reasons: unique([...reasons, 'EXPERT_BLEND_OUTPUT_INVALID']) };
  }
  return {
    ...base,
    after,
    externalWeight,
    opinions: audits,
    reasons: unique([...reasons, 'EXACT_MATURE_EXPERT_BLEND_APPLIED'])
  };
}

/**
 * Convex, Demo-only mixture. The baseline always keeps at least 85% mass;
 * every external opinion remains advisory and has no signal/order dependency.
 */
export function buildBoundedExpertBlend(
  input: BoundedExpertBlendInput
): BoundedExpertBlendAudit {
  const maximumExternalWeight = Math.max(
    0,
    Math.min(.15, finite(input.maximumExternalWeight) ?? .15)
  );
  const session = coordinatorMarketSessionAt(input.timestamp);
  const scopes = portfolioScopes(input.portfolio);
  const baseline = input.heads.flatMap((head) => {
    if (
      head.status !== 'predicted'
      || (head.horizonMinutes !== 5 && head.horizonMinutes !== 15 && head.horizonMinutes !== 30)
    ) return [];
    const probabilities = normalizeCoordinatorProbabilities({
      buy: head.pUp,
      flat: head.pFlat,
      sell: head.pDown
    });
    return probabilities ? [{ horizonMinutes: head.horizonMinutes, probabilities }] : [];
  });
  const before = aggregateHeads(baseline, input.horizonWeights);
  const common = {
    schemaVersion: BOUNDED_EXPERT_BLEND_CONTRACT_VERSION,
    demoOnly: true as const,
    singleCoordinator: true as const,
    executionAuthority: false as const,
    applied: false,
    symbol: input.symbol.trim().toUpperCase(),
    timestamp: Number.isFinite(new Date(input.timestamp).getTime())
      ? new Date(input.timestamp).toISOString()
      : input.timestamp,
    session,
    stateVersion: input.stateVersion,
    labelContractVersion: input.labelContractVersion,
    costModelVersion: input.costModelVersion,
    outcomeContractVersion: FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION,
    maximumExternalWeight,
    effectiveExternalWeight: 0,
    before,
    after: before,
    perHorizon: [] as ExpertBlendHorizonAudit[],
    reasons: [] as string[]
  };
  if (!input.demoCandidate) {
    return { ...common, reasons: ['EXPERT_BLEND_NON_DEMO_SHADOW_ONLY'] };
  }
  if (input.tradingMode.toLowerCase() !== 'demo' || input.liveTradingEnabled) {
    return { ...common, reasons: ['EXPERT_BLEND_REQUIRES_VERIFIED_DEMO_MODE'] };
  }
  if (maximumExternalWeight <= 0) {
    return { ...common, reasons: ['EXPERT_BLEND_DISABLED'] };
  }
  if (baseline.length !== 3) {
    return { ...common, reasons: ['EXPERT_BLEND_BASELINE_HEAD_CONTRACT_INVALID'] };
  }
  const perHorizon = ([5, 15, 30] as const).map((horizon) => {
    const base = baseline.find((item) => item.horizonMinutes === horizon);
    return blendHorizon(
      input,
      horizon,
      base?.probabilities ?? emptyVector(),
      session,
      maximumExternalWeight,
      scopes
    );
  });
  const after = aggregateHeads(
    perHorizon.map((item) => ({
      horizonMinutes: item.horizonMinutes,
      probabilities: item.after
    })),
    input.horizonWeights
  );
  const totalHorizonWeight = perHorizon.reduce((sum, item) =>
    sum + Math.max(0, finite(input.horizonWeights[item.horizonMinutes as 5 | 15 | 30]) ?? 0), 0);
  const effectiveExternalWeight = totalHorizonWeight > Number.EPSILON
    ? perHorizon.reduce((sum, item) => sum + (
        item.externalWeight
        * Math.max(0, finite(input.horizonWeights[item.horizonMinutes as 5 | 15 | 30]) ?? 0)
      ), 0) / totalHorizonWeight
    : 0;
  const applied = perHorizon.some((item) => item.externalWeight > 0);
  const directionBefore = before.buy >= before.sell ? 'buy' : 'sell';
  const directionAfter = after.buy >= after.sell ? 'buy' : 'sell';
  const reasons = unique([
    ...perHorizon.flatMap((item) => item.reasons),
    ...(applied ? ['BOUNDED_EXPERT_BLEND_APPLIED'] : ['NO_EXPERT_WEIGHT_APPLIED']),
    ...(applied && directionBefore !== directionAfter
      ? ['EXPERT_BLEND_DIRECTION_FLIP_BLOCKED']
      : [])
  ]);
  return {
    ...common,
    applied,
    effectiveExternalWeight,
    before,
    after,
    perHorizon,
    reasons
  };
}

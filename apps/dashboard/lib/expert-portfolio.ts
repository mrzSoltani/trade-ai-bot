import type {
  ExpertCapability,
  ExpertConformalSummary,
  ExpertEvidenceMetrics,
  ExpertPortfolio,
  ExpertRoutingHistoryPoint,
  ExpertRoutingScope,
  ExpertRoutingWeight,
  ExpertWindowEvidence
} from './api';

type UnknownRecord = Record<string, unknown>;

const object = (value: unknown): UnknownRecord | null =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as UnknownRecord
    : null;

const text = (value: unknown): string | null => {
  if (typeof value !== 'string') return null;
  const normalized = value.trim();
  return normalized ? normalized : null;
};

const finite = (value: unknown, minimum = -Infinity, maximum = Infinity): number | null =>
  typeof value === 'number' && Number.isFinite(value) && value >= minimum && value <= maximum
    ? value
    : null;

const count = (value: unknown): number | null => {
  const parsed = finite(value, 0);
  return parsed === null ? null : Math.floor(parsed);
};

const boolean = (value: unknown): boolean | null => typeof value === 'boolean' ? value : null;

const iso = (value: unknown): string | null => {
  const raw = text(value);
  if (!raw) return null;
  const timestamp = new Date(raw).getTime();
  return Number.isFinite(timestamp) ? new Date(timestamp).toISOString() : null;
};

const texts = (value: unknown): string[] => Array.isArray(value)
  ? value.flatMap((item) => {
      const parsed = text(item);
      return parsed ? [parsed] : [];
    })
  : [];

const parseEvidence = (value: unknown): ExpertEvidenceMetrics => {
  const source = object(value) ?? {};
  return {
    maturePredictions: count(source.maturePredictions),
    activePredictions: count(source.activePredictions),
    independentDecisions: count(source.independentDecisions),
    independentDays: count(source.independentDays),
    activeHitRate: finite(source.activeHitRate, 0, 1),
    netDirectionalReturn: finite(source.netDirectionalReturn),
    averageDirectionalReturn: finite(source.averageDirectionalReturn),
    brierScore: finite(source.brierScore, 0),
    lastEvidenceAt: iso(source.lastEvidenceAt)
  };
};

const parseWindow = (value: unknown): ExpertWindowEvidence | null => {
  const source = object(value);
  if (!source) return null;
  return {
    ...parseEvidence(source),
    eligible: boolean(source.eligible) ?? undefined,
    score: finite(source.score),
    reasons: texts(source.reasons)
  };
};

const parseWindows = (value: unknown): NonNullable<NonNullable<ExpertCapability['evidence']>['windows']> | null => {
  const source = object(value);
  if (!source) return null;
  return {
    day: parseWindow(source.day),
    week: parseWindow(source.week),
    month: parseWindow(source.month)
  };
};

const parseResearchEvidence = (value: unknown): ExpertCapability['researchEvidence'] => {
  const source = object(value);
  if (
    !source
    || text(source.contractVersion) !== 'specialist-research-evidence-v1'
    || boolean(source.executionAllowed) !== false
    || !Array.isArray(source.rows)
  ) return null;
  return {
    contractVersion: 'specialist-research-evidence-v1',
    source: text(source.source) ?? 'unknown',
    generatedAt: iso(source.generatedAt),
    executionAllowed: false,
    rows: source.rows.flatMap((value) => {
      const row = object(value);
      if (!row) return [];
      return [{
        symbol: text(row.symbol),
        status: text(row.status) ?? 'unknown',
        modelType: text(row.modelType),
        architecture: text(row.architecture),
        blockers: texts(row.blockers),
        samples: count(row.samples),
        sourceWindowCount: count(row.sourceWindowCount),
        validationNetReturnDifference: finite(row.validationNetReturnDifference),
        lockedOosNetReturnDifference: finite(row.lockedOosNetReturnDifference),
        pairedBlockBootstrap90CiLower: finite(row.pairedBlockBootstrap90CiLower),
        lockedOosCandidateNetReturn: finite(row.lockedOosCandidateNetReturn),
        lockedOosBaselineNetReturn: finite(row.lockedOosBaselineNetReturn),
        lockedOosCandidateActivePredictions: count(row.lockedOosCandidateActivePredictions),
        lockedOosCandidateDirectionalHitRate: finite(
          row.lockedOosCandidateDirectionalHitRate,
          0,
          1
        ),
        lockedOosSamples: count(row.lockedOosSamples),
        lockedOosMedianPathMae: finite(row.lockedOosMedianPathMae, 0),
        bootstrapMedianPathMae: finite(row.bootstrapMedianPathMae, 0),
        incrementalMedianMaeVsBootstrap: finite(row.incrementalMedianMaeVsBootstrap),
        lockedOosCrps: finite(row.lockedOosCrps, 0),
        bootstrapCrps: finite(row.bootstrapCrps, 0),
        incrementalCrpsVsBootstrap: finite(row.incrementalCrpsVsBootstrap),
        lockedOos80IntervalCoverage: finite(row.lockedOos80IntervalCoverage, 0, 1),
        incrementalValueProven: boolean(row.incrementalValueProven) ?? false,
        trainablePatchProjection: boolean(row.trainablePatchProjection) ?? false,
        trainableSelfAttention: boolean(row.trainableSelfAttention) ?? false,
        lockedOosCandidateProfitFactor: finite(row.lockedOosCandidateProfitFactor, 0),
        lockedOosStressNetReturnDifference: finite(row.lockedOosStressNetReturnDifference),
        interpretability: (() => {
          const interpretation = object(row.interpretability);
          if (
            !interpretation
            || text(interpretation.contractVersion) !== 'candlestick-vision-explanation-v1'
            || boolean(interpretation.causalExplanationOnly) !== true
            || boolean(interpretation.promotionAuthority) !== false
          ) return null;
          const namedPatterns = object(interpretation.namedPatterns) ?? {};
          return {
            contractVersion: 'candlestick-vision-explanation-v1',
            causalExplanationOnly: true,
            promotionAuthority: false,
            namedPatterns: Object.fromEntries(Object.entries(namedPatterns).flatMap(([key, value]) => {
              const parsed = finite(value, 0, 1);
              return parsed === null ? [] : [[key, parsed]];
            })),
            timeBlockImportance: Array.isArray(interpretation.timeBlockImportance)
              ? interpretation.timeBlockImportance.slice(0, 8).map((item) => finite(item, 0, 1))
              : [],
            mostAttendedTimeBlock: count(interpretation.mostAttendedTimeBlock)
          };
        })(),
        latestStateAt: iso(row.latestStateAt)
      }];
    })
  };
};

const parseFoundationHistoricalEvaluation = (
  value: unknown
): ExpertCapability['historicalEvaluation'] => {
  const source = object(value);
  if (
    !source
    || text(source.contractVersion) !== 'foundation-rolling-origin-evaluation-v1'
    || boolean(source.executionAllowed) !== false
    || boolean(source.promotionEvidence) !== false
    || text(source.evidenceUse)
      !== 'historical_diagnostic_only_router_requires_live_prequential_feedback'
  ) return null;
  const metrics = object(source.metrics);
  return {
    contractVersion: 'foundation-rolling-origin-evaluation-v1',
    source: text(source.source) ?? 'unknown',
    generatedAt: iso(source.generatedAt),
    updatedAt: iso(source.updatedAt),
    status: text(source.status) ?? 'unknown',
    detail: text(source.detail),
    providerKey: text(source.providerKey),
    provider: text(source.provider),
    modelId: text(source.modelId),
    modelVersion: text(source.modelVersion),
    modelFamily: text(source.modelFamily),
    metrics: metrics ? {
      samples: count(metrics.samples),
      activePredictions: count(metrics.activePredictions),
      independentDays: count(metrics.independentDays),
      periodStart: iso(metrics.periodStart),
      periodEnd: iso(metrics.periodEnd),
      activeHitRate: finite(metrics.activeHitRate, 0, 1),
      netDirectionalReturnAfterCost: finite(metrics.netDirectionalReturnAfterCost),
      averageDirectionalReturnAfterCost: finite(metrics.averageDirectionalReturnAfterCost),
      brierScore: finite(metrics.brierScore, 0),
      medianForecastMae: finite(metrics.medianForecastMae, 0),
      zeroReturnBaselineMae: finite(metrics.zeroReturnBaselineMae, 0),
      maeImprovementVsZeroReturn: finite(metrics.maeImprovementVsZeroReturn),
      intervalCoverage: finite(metrics.intervalCoverage, 0, 1)
    } : null,
    evidenceUse: 'historical_diagnostic_only_router_requires_live_prequential_feedback',
    evidenceAvailable: boolean(source.evidenceAvailable) ?? false,
    executionAllowed: false,
    promotionEvidence: false
  };
};

const parseCapability = (value: unknown): ExpertCapability | null => {
  const source = object(value);
  const id = text(source?.id);
  const displayName = text(source?.displayName);
  if (!source || !id || !displayName) return null;
  const dataReadiness = object(source.dataReadiness);
  const dependencyReadiness = object(source.dependencyReadiness);
  const coordinatorResidualWeightRange = object(source.coordinatorResidualWeightRange);
  const evidence = object(source.evidence);
  const status = text(source.status) ?? 'unknown';
  return {
    id,
    displayName,
    family: text(source.family) ?? 'unknown',
    role: text(source.role) ?? 'unknown',
    status,
    statusReason: text(source.statusReason) ?? 'STATUS_REASON_NOT_RECORDED',
    operationalState: text(source.operationalState) ?? undefined,
    authorityState: text(source.authorityState) ?? undefined,
    evidenceState: text(source.evidenceState) ?? undefined,
    dataReadiness: dataReadiness ? {
      status: text(dataReadiness.status) ?? 'unknown',
      reason: text(dataReadiness.reason) ?? 'DATA_READINESS_REASON_NOT_RECORDED',
      observations: count(dataReadiness.observations)
    } : null,
    dependencyReadiness: dependencyReadiness ? {
      status: text(dependencyReadiness.status) ?? 'unknown',
      reason: text(dependencyReadiness.reason) ?? 'DEPENDENCY_REASON_NOT_RECORDED'
    } : null,
    executionAllowed: boolean(source.executionAllowed) ?? false,
    executionScope: text(source.executionScope) ?? 'unknown',
    currentWeight: finite(source.currentWeight, 0, 1),
    currentWeightBasis: text(source.currentWeightBasis) ?? 'WEIGHT_BASIS_NOT_RECORDED',
    coordinatorResidualWeightRange: coordinatorResidualWeightRange ? {
      minimum: finite(coordinatorResidualWeightRange.minimum, 0, 1),
      maximum: finite(coordinatorResidualWeightRange.maximum, 0, 1)
    } : null,
    currentDemoAdvisoryWeight: finite(source.currentDemoAdvisoryWeight, 0, 1),
    currentDemoAdvisoryWeightBasis: text(source.currentDemoAdvisoryWeightBasis)
      ?? 'DEMO_ADVISORY_WEIGHT_BASIS_NOT_RECORDED',
    evidence: evidence ? {
      ...parseEvidence(evidence),
      windows: parseWindows(evidence.windows)
    } : undefined,
    artifactsObserved: count(source.artifactsObserved),
    researchEvidence: parseResearchEvidence(source.researchEvidence),
    historicalEvaluation: parseFoundationHistoricalEvaluation(source.historicalEvaluation)
  };
};

const parseRoutingWeight = (value: unknown): ExpertRoutingWeight | null => {
  const source = object(value);
  const expertId = text(source?.expertId);
  if (!source || !expertId) return null;
  const drift = object(source.drift);
  const evidence = object(source.evidence);
  return {
    expertId,
    expertLineageKey: text(source.expertLineageKey),
    sourceModelVersions: texts(source.sourceModelVersions),
    weight: finite(source.weight, 0, 1),
    demoAdvisoryWeight: finite(source.demoAdvisoryWeight, 0, .15),
    eligible: boolean(source.eligible) ?? false,
    demoColdStartEligible: boolean(source.demoColdStartEligible) ?? false,
    score: finite(source.score),
    demoColdStartScore: finite(source.demoColdStartScore),
    reasons: texts(source.reasons),
    demoColdStartReasons: texts(source.demoColdStartReasons),
    drift: drift ? {
      status: text(drift.status) ?? 'unknown',
      activeHitRateDelta: finite(drift.activeHitRateDelta, -1, 1),
      averageDirectionalReturnDelta: finite(drift.averageDirectionalReturnDelta),
      scoreMultiplier: finite(drift.scoreMultiplier, 0)
    } : null,
    evidence: evidence ? {
      ...parseEvidence(evidence),
      windows: parseWindows(evidence.windows)
    } : undefined
  };
};

const parseRoutingScope = (value: unknown): ExpertRoutingScope | null => {
  const source = object(value);
  const scopeKey = text(source?.scopeKey);
  if (!source || !scopeKey) return null;
  return {
    scopeKey,
    task: text(source.task) ?? 'unknown',
    symbol: text(source.symbol) ?? 'unknown',
    horizon: text(source.horizon) ?? 'unknown',
    regime: text(source.regime) ?? 'unknown',
    outcomeContract: text(source.outcomeContract) ?? 'unknown',
    feedbackContractVersion: text(source.feedbackContractVersion) ?? 'unknown',
    labelContractVersion: text(source.labelContractVersion) ?? 'unknown',
    fillPolicy: text(source.fillPolicy) ?? 'unknown',
    costModelVersion: text(source.costModelVersion) ?? 'unknown',
    status: text(source.status) ?? 'unknown',
    statusReason: text(source.statusReason) ?? 'ROUTING_STATUS_REASON_NOT_RECORDED',
    sampleCount: count(source.sampleCount),
    lastEvidenceAt: iso(source.lastEvidenceAt),
    compatibility: object(source.compatibility),
    demoAdvisory: (() => {
      const advisory = object(source.demoAdvisory);
      return advisory ? {
        configured: boolean(advisory.configured) ?? false,
        executionAuthority: boolean(advisory.executionAuthority) ?? false,
        appliedByThisApi: boolean(advisory.appliedByThisApi) ?? false,
        totalExternalWeight: finite(advisory.totalExternalWeight, 0, .15),
        coordinatorResidualWeight: finite(advisory.coordinatorResidualWeight, .85, 1),
        maximumTotalExternalWeight: finite(advisory.maximumTotalExternalWeight, 0, .15)
      } : null;
    })(),
    weights: Array.isArray(source.weights)
      ? source.weights.flatMap((item) => {
          const parsed = parseRoutingWeight(item);
          return parsed ? [parsed] : [];
        })
      : []
  };
};

const parseConformalSummary = (value: unknown): ExpertConformalSummary | null => {
  const source = object(value);
  const scopeKey = text(source?.scopeKey);
  const expertId = text(source?.expertId);
  if (!source || !scopeKey || !expertId) return null;
  return {
    scopeKey,
    expertId,
    symbol: text(source.symbol) ?? 'unknown',
    horizon: text(source.horizon) ?? 'unknown',
    regime: text(source.regime) ?? 'unknown',
    targetCoverage: finite(source.targetCoverage, 0, 1),
    samples: count(source.samples),
    lastEvidenceAt: iso(source.lastEvidenceAt),
    coverageGuarantee: text(source.coverageGuarantee) ?? 'unknown',
    status: text(source.status) ?? 'unknown',
    statusReason: text(source.statusReason) ?? 'CONFORMAL_STATUS_REASON_NOT_RECORDED',
    calibrationSamples: count(source.calibrationSamples),
    evaluationSamples: count(source.evaluationSamples),
    empiricalCoverage: finite(source.empiricalCoverage, 0, 1),
    meanSetSize: finite(source.meanSetSize, 0, 3),
    abstainRate: finite(source.abstainRate, 0, 1),
    coverageDrift: finite(source.coverageDrift, -1, 1),
    driftAlert: boolean(source.driftAlert),
    adaptiveAlphaFinal: finite(source.adaptiveAlphaFinal, 0, 1),
    evaluatedAt: iso(source.evaluatedAt)
  };
};

/** Fail-closed parser: malformed or non-finite telemetry is omitted, never shown as a zero. */
export function parseExpertPortfolio(value: unknown): ExpertPortfolio | null {
  const source = object(value);
  const portfolioContract = text(source?.contractVersion);
  if (
    !source
    || !portfolioContract
    || !['algorithm-expert-portfolio-v1', 'algorithm-expert-portfolio-v2'].includes(portfolioContract)
  ) return null;
  const runtime = object(source.runtime);
  const materialization = object(source.materialization);
  const routing = object(source.routing);
  const history = object(routing?.history);
  const conformal = object(source.conformal);
  const capabilities = Array.isArray(source.capabilities)
    ? source.capabilities.flatMap((item) => {
        const parsed = parseCapability(item);
        return parsed ? [parsed] : [];
      })
    : [];
  return {
    contractVersion: portfolioContract,
    generatedAt: iso(source.generatedAt),
    shadowOnly: boolean(source.shadowOnly) ?? true,
    autoPromotionAllowed: boolean(source.autoPromotionAllowed) ?? false,
    executionAuthority: text(source.executionAuthority) ?? 'unknown',
    materialization: materialization ? {
      contractVersion: text(materialization.contractVersion) ?? 'unknown',
      generatedAt: iso(materialization.generatedAt),
      servedAt: iso(materialization.servedAt),
      complete: boolean(materialization.complete),
      refreshInProgress: boolean(materialization.refreshInProgress),
      statusReason: text(materialization.statusReason),
      rowsLoaded: count(materialization.rowsLoaded),
      rowsAvailableAtBoundary: count(materialization.rowsAvailableAtBoundary),
      hardLimit: count(materialization.hardLimit),
      truncated: boolean(materialization.truncated),
      ageSeconds: finite(materialization.ageSeconds, 0),
      stale: boolean(materialization.stale),
      samplingContract: text(materialization.samplingContract),
      perScopeLineageLimit: count(materialization.perScopeLineageLimit),
      overlappingDecisionBucketsDeduplicated: boolean(
        materialization.overlappingDecisionBucketsDeduplicated
      )
    } : null,
    runtime: runtime ? {
      configuredMode: text(runtime.configuredMode) ?? 'unknown',
      liveTradingEnabled: boolean(runtime.liveTradingEnabled),
      coordinatorExecutionConfigured: boolean(runtime.coordinatorExecutionConfigured) ?? false,
      currentBundleStatusObserved: boolean(runtime.currentBundleStatusObserved) ?? false,
      currentApprovedBundleAvailable: boolean(runtime.currentApprovedBundleAvailable),
      currentExecutionEligible: boolean(runtime.currentExecutionEligible),
      currentInferenceMode: text(runtime.currentInferenceMode),
      currentBundleBlockReasons: Array.isArray(runtime.currentBundleBlockReasons)
        ? runtime.currentBundleBlockReasons
          .map(text)
          .filter((item): item is string => item !== null)
          .slice(0, 16)
        : [],
      note: text(runtime.note) ?? 'unknown'
    } : null,
    capabilities,
    routing: routing ? {
      contractVersion: text(routing.contractVersion) ?? 'unknown',
      shadowOnly: boolean(routing.shadowOnly) ?? true,
      executionAllowed: boolean(routing.executionAllowed) ?? false,
      policy: object(routing.policy),
      scopes: Array.isArray(routing.scopes)
        ? routing.scopes.flatMap((item) => {
            const parsed = parseRoutingScope(item);
            return parsed ? [parsed] : [];
          })
        : [],
      history: history ? {
        availability: text(history.availability) ?? 'unavailable',
        statusReason: text(history.statusReason) ?? 'ROUTER_HISTORY_STATUS_NOT_RECORDED',
        pointContract: text(history.pointContract) ?? 'unknown',
        generatedAt: iso(history.generatedAt),
        points: Array.isArray(history.points) ? history.points.flatMap((item) => {
          const point = object(item);
          const asOf = iso(point?.asOf);
          const scopeKey = text(point?.scopeKey);
          const expertId = text(point?.expertId);
          if (!point || !asOf || !scopeKey || !expertId) return [];
          return [{
            asOf,
            scopeKey,
            task: text(point.task) ?? 'unknown',
            symbol: text(point.symbol) ?? 'unknown',
            horizon: text(point.horizon) ?? 'unknown',
            regime: text(point.regime) ?? 'unknown',
            outcomeContract: text(point.outcomeContract) ?? 'unknown',
            feedbackContractVersion: text(point.feedbackContractVersion) ?? 'unknown',
            labelContractVersion: text(point.labelContractVersion) ?? 'unknown',
            fillPolicy: text(point.fillPolicy) ?? 'unknown',
            costModelVersion: text(point.costModelVersion) ?? 'unknown',
            status: text(point.status) ?? 'unknown',
            expertId,
            expertLineageKey: text(point.expertLineageKey),
            sourceModelVersions: texts(point.sourceModelVersions),
            qualifiedShadowWeight: finite(point.qualifiedShadowWeight, 0, 1),
            demoAdvisoryWeight: finite(point.demoAdvisoryWeight, 0, .15),
            eligible: boolean(point.eligible) ?? false,
            demoColdStartEligible: boolean(point.demoColdStartEligible) ?? false,
            score: finite(point.score),
            maturePredictions: count(point.maturePredictions),
            activePredictions: count(point.activePredictions),
            independentDays: count(point.independentDays),
            activeHitRate: finite(point.activeHitRate, 0, 1),
            netDirectionalReturn: finite(point.netDirectionalReturn),
            driftMultiplier: finite(point.driftMultiplier, 0),
            lastEvidenceAt: iso(point.lastEvidenceAt)
          }];
        }) : []
      } : null
    } : null,
    conformal: conformal ? {
      contractVersion: text(conformal.contractVersion) ?? 'unknown',
      shadowOnly: boolean(conformal.shadowOnly) ?? true,
      executionAllowed: boolean(conformal.executionAllowed) ?? false,
      targetCoverage: finite(conformal.targetCoverage, 0, 1),
      calibrationPolicy: object(conformal.calibrationPolicy),
      summaries: Array.isArray(conformal.summaries)
        ? conformal.summaries.flatMap((item) => {
            const parsed = parseConformalSummary(item);
            return parsed ? [parsed] : [];
          })
        : []
    } : null
  };
}

export type ExpertWindowRow = {
  key: 'day' | 'week' | 'month';
  label: string;
  evidence: ExpertWindowEvidence;
};

export function expertEvidenceWindows(capability: ExpertCapability | null | undefined): ExpertWindowRow[] {
  const windows = capability?.evidence?.windows;
  if (!windows) return [];
  const definitions: Array<[ExpertWindowRow['key'], string]> = [
    ['day', 'روز'],
    ['week', 'هفته'],
    ['month', 'ماه']
  ];
  return definitions.flatMap(([key, label]) => {
    const evidence = windows[key];
    return evidence ? [{ key, label, evidence }] : [];
  });
}

export type SelectedRoutingRow = {
  scope: ExpertRoutingScope;
  weight: ExpertRoutingWeight;
};

export function expertRoutingRows(
  portfolio: ExpertPortfolio | null | undefined,
  expertId: string
): SelectedRoutingRow[] {
  return (portfolio?.routing?.scopes ?? []).flatMap((scope) => {
    const weight = (scope.weights ?? []).find((item) => item.expertId === expertId);
    return weight ? [{ scope, weight }] : [];
  });
}

export type ExpertRoutingHistorySeries = {
  continuityKey: string;
  scopeKey: string;
  symbol: string;
  horizon: string;
  regime: string;
  expertLineageKey: string | null;
  points: ExpertRoutingHistoryPoint[];
};

/**
 * Causal history is split by exact scope and lineage. Connecting different
 * symbols, horizons, market sessions or retraining lineages would create a
 * visually plausible but invalid time series.
 */
export function expertRoutingHistorySeries(
  portfolio: ExpertPortfolio | null | undefined,
  expertId: string
): ExpertRoutingHistorySeries[] {
  const grouped = new Map<string, ExpertRoutingHistoryPoint[]>();
  for (const point of portfolio?.routing?.history?.points ?? []) {
    if (point.expertId !== expertId || !point.asOf || !point.scopeKey) continue;
    const continuityKey = `${point.scopeKey}|${point.expertLineageKey ?? 'lineage-unavailable'}`;
    grouped.set(continuityKey, [...(grouped.get(continuityKey) ?? []), point]);
  }
  return [...grouped.entries()].map(([continuityKey, points]) => {
    const chronological = [...points].sort((left, right) =>
      String(left.asOf).localeCompare(String(right.asOf))
    );
    const latest = chronological.at(-1) ?? {};
    return {
      continuityKey,
      scopeKey: latest.scopeKey ?? 'unknown',
      symbol: latest.symbol ?? 'unknown',
      horizon: latest.horizon ?? 'unknown',
      regime: latest.regime ?? 'unknown',
      expertLineageKey: latest.expertLineageKey ?? null,
      points: chronological
    };
  }).sort((left, right) => left.scopeKey.localeCompare(right.scopeKey)
    || left.continuityKey.localeCompare(right.continuityKey));
}

export function expertConformalRows(
  portfolio: ExpertPortfolio | null | undefined,
  expertId: string
): ExpertConformalSummary[] {
  return (portfolio?.conformal?.summaries ?? []).filter((item) => item.expertId === expertId);
}

export function expertPortfolioWatermark(portfolio: ExpertPortfolio | null | undefined): string | null {
  const timestamps: string[] = [];
  const push = (value: unknown): void => {
    const parsed = iso(value);
    if (parsed) timestamps.push(parsed);
  };
  for (const capability of portfolio?.capabilities ?? []) {
    push(capability.evidence?.lastEvidenceAt);
    for (const window of expertEvidenceWindows(capability)) push(window.evidence.lastEvidenceAt);
    push(capability.researchEvidence?.generatedAt);
    for (const row of capability.researchEvidence?.rows ?? []) push(row.latestStateAt);
    // Processing time is not a market-data watermark.  A weekend rerun must
    // not make stale historical outcomes look like fresh live evidence.
    push(capability.historicalEvaluation?.metrics?.periodEnd);
  }
  for (const scope of portfolio?.routing?.scopes ?? []) {
    push(scope.lastEvidenceAt);
    for (const weight of scope.weights ?? []) {
      push(weight.evidence?.lastEvidenceAt);
      const windows = weight.evidence?.windows;
      if (windows) {
        push(windows.day?.lastEvidenceAt);
        push(windows.week?.lastEvidenceAt);
        push(windows.month?.lastEvidenceAt);
      }
    }
  }
  for (const point of portfolio?.routing?.history?.points ?? []) {
    push(point.lastEvidenceAt);
  }
  for (const summary of portfolio?.conformal?.summaries ?? []) push(summary.lastEvidenceAt);
  if (!timestamps.length) return null;
  return timestamps.sort((left, right) => new Date(left).getTime() - new Date(right).getTime()).at(-1) ?? null;
}

export function expertDisplayWeight(capability: ExpertCapability | null | undefined): number | null {
  if (!capability || capability.status?.startsWith('blocked_')) return null;
  const basis = capability.currentWeightBasis ?? '';
  if (/NO_VOTE|NOT_A_|NOT_AN_|UNCERTAINTY_MONITOR|COLD_START/.test(basis)) return null;
  return finite(capability.currentWeight, 0, 1);
}

export function expertStatusCounts(capabilities: ExpertCapability[]): {
  total: number;
  ready: number;
  research: number;
  blocked: number;
  executionAllowed: number;
} {
  const queuedForFirstArtifact = (item: ExpertCapability): boolean =>
    item.operationalState === 'queued_training'
    || (
      (item.id === 'causal_ssm' || item.id === 'patchtst')
      && item.statusReason === 'NO_ARTIFACT_OR_MATURE_PREQUENTIAL_PREDICTION_OBSERVED'
    );
  const operationallyBlocked = (item: ExpertCapability): boolean => [
    'status_unavailable',
    'no_approved_bundle',
    'technical_error'
  ].includes(item.operationalState ?? '');
  return {
    total: capabilities.length,
    ready: capabilities.filter((item) => item.status === 'ready').length,
    research: capabilities.filter((item) =>
      item.status === 'research'
      || queuedForFirstArtifact(item)
      || item.operationalState === 'collecting_feedback'
      || item.operationalState === 'waiting_feedback'
      || item.operationalState === 'quality_rejected'
    ).filter((item) => !operationallyBlocked(item)).length,
    blocked: capabilities.filter((item) =>
      operationallyBlocked(item)
      || (item.status?.startsWith('blocked_') && !queuedForFirstArtifact(item))
    ).length,
    executionAllowed: capabilities.filter((item) => item.executionAllowed === true).length
  };
}

const reasonLabels: Record<string, string> = {
  HISTORICAL_ROLLING_ORIGIN_EVIDENCE_PRESENT_WAITING_FOR_LIVE_PREQUENTIAL_CONFIRMATION: 'ارزیابی علّی روی گذشته ثبت شده، اما مدل هنوز برای وزن‌گیری به بازخورد زندهٔ پیش‌نگر نیاز دارد.',
  HISTORICAL_DIAGNOSTIC_PRESENT_BUT_LIVE_PREQUENTIAL_EVIDENCE_MISSING: 'شاهد تاریخی موجود است؛ شاهد زندهٔ بالغ هنوز کافی نیست و تعداد مشاهدات زنده صفر/ناکافی می‌ماند.',
  PROVIDER_COMPLETED_CAUSAL_HISTORICAL_ROLLING_ORIGIN_EVALUATION: 'ارائه‌دهنده ارزیابی Rolling-Origin علّی را روی کندل‌های بستهٔ تاریخی کامل کرده است.',
  ROLLING_ORIGIN_EVALUATION_COMPLETED: 'ارزیابی Rolling-Origin روی مبدأهای قدیمی و اخیر کامل شده است.',
  NO_NEW_UNEVALUATED_ROLLING_ORIGINS: 'مبدأ تاریخی تازه‌ای که قبلاً ارزیابی نشده باشد موجود نبود.',
  IMPLEMENTED_SHADOW_PATH_WAITING_FOR_MATURE_PREQUENTIAL_EVIDENCE: 'مسیر واقعی Shadow پیاده شده و برای وزن‌گیری منتظر بازخورد بالغ پیش‌نگر است.',
  CPU_SHADOW_ADAPTER_AND_COMMON_MODELPREDICTION_FEEDBACK_CONTRACT_INTEGRATED: 'آداپتر CPU و قرارداد مشترک Prediction→Feedback یکپارچه شده است.',
  GNN_SYNCHRONIZED_CAUSAL_WINDOWS_INSUFFICIENT: 'پنجره‌های تاریخی هم‌زمان و علّیِ کافی برای مدل گراف فراهم نیست.',
  GNN_PURGED_PARTITIONS_OR_LOCKED_OOS_TOO_SMALL: 'بخش‌های زمانی پاک‌سازی‌شده یا آزمون قفل‌شدهٔ مدل گراف برای ارزیابی معتبر کوچک‌اند.',
  GNN_INCREMENTAL_OOS_VALUE_NOT_PROVEN: 'مدل گراف در آزمون قفل‌شده هنوز ارزش افزودهٔ پایدار نسبت به خط مبنا نشان نداده است.',
  GNN_LINEAGE_OR_CHECKSUM_INVALID: 'تبار داده یا checksum مدل گراف معتبر نیست و خروجی بسته شده است.',
  GNN_DISABLED_BY_CONFIG: 'مدل گراف در تنظیمات غیرفعال شده است.',
  VISION_CAUSAL_RASTER_WINDOWS_INSUFFICIENT: 'پنجره‌های OHLCV علّیِ کافی برای ساخت تصویر کندلی موجود نیست.',
  VISION_PURGED_PARTITIONS_OR_LOCKED_OOS_TOO_SMALL: 'بخش‌های زمانی پاک‌سازی‌شده یا آزمون قفل‌شدهٔ مدل بینایی برای ارزیابی معتبر کوچک‌اند.',
  VISION_OOS_INCREMENTAL_VALUE_NOT_PROVEN: 'مدل بینایی در آزمون قفل‌شده هنوز از خط مبنای سادهٔ OHLCV بهتر نشده است.',
  VISION_VALIDATION_INCREMENTAL_VALUE_NOT_PROVEN: 'Tiny-ViT در Validation پس از هزینه هنوز از خط مبنای خام OHLCV بهتر نشده است.',
  VISION_EXACT_UNIFIED_SUPERVISION_UNAVAILABLE: 'برچسب بالغ و دقیق Unified برای آموزش بینایی این نماد در دسترس نیست؛ مدل بدون آن آموزش داده نمی‌شود.',
  VISION_EXACT_UNIFIED_SUPERVISION_CONTRACT_INVALID: 'قرارداد برچسب دقیق Vision با state، fill، هزینه یا افق Unified هم‌خوان نیست و آموزش بسته شد.',
  VISION_EXACT_UNIFIED_SUPERVISION_CHECKSUM_INVALID: 'Checksum برچسب‌های دقیق Vision معتبر نیست و برای جلوگیری از اختلاط داده آموزش متوقف شد.',
  VISION_EXACT_UNIFIED_SUPERVISION_ROW_INVALID: 'حداقل یک ردیف supervision بینایی ناقص، نابالغ یا خارج از قرارداد علّی است.',
  VISION_DUPLICATE_OR_OVERLAPPING_DECISION_CLOCK: 'یک ساعت تصمیم در چند پنجرهٔ تاریخی تکرار شده است؛ برای جلوگیری از نشت بین Train و آزمون، چرخه متوقف شد.',
  VISION_EXACT_SUPERVISION_OHLCV_JOIN_INSUFFICIENT: 'تعداد اتصال‌های دقیق بین برچسب Unified و پنجرهٔ OHLCV برای آموزش معتبر کافی نیست.',
  VISION_UNIFIED_SUPERVISION_DATASET_INVALID: 'دیتاست singleton مخصوص نماد برای supervision Vision معتبر نیست.',
  VISION_UNIFIED_SUPERVISION_LINEAGE_INVALID: 'تبار دیتاست Vision با قرارداد v7/242، first-passage یا هزینهٔ Unified هم‌خوان نیست.',
  VISION_SUPERVISION_OHLCV_WINDOWS_OVERLAP: 'پنجره‌های OHLCV انتخاب‌شده هم‌پوشانی دارند و برای جلوگیری از نشت رد شدند.',
  VISION_EXACT_MATURE_SUPERVISION_INSUFFICIENT: 'تعداد برچسب‌های بالغ و دقیق Vision هنوز به حداقل امن آموزش نرسیده است.',
  VISION_UNIFIED_SUPERVISION_FETCH_FAILED: 'دریافت دیتاست دقیق supervision Vision ناموفق بود؛ چرخه بدون ساخت دادهٔ جایگزین به تعویق افتاد.',
  VISION_LINEAGE_OR_CHECKSUM_INVALID: 'تبار داده یا checksum مدل بینایی معتبر نیست و خروجی بسته شده است.',
  VISION_DISABLED_BY_CONFIG: 'مدل بینایی کندلی در تنظیمات غیرفعال شده است.',
  LATEST_CLOSED_M1_SEQUENCE_STALE: 'آخرین توالی بسته‌شدهٔ M1 قدیمی است؛ در زمان تعطیلی بازار پیش‌بینی تازه ثبت نمی‌شود.',
  LATEST_M1_DECISION_TIMESTAMP_FROM_FUTURE: 'ساعت دادهٔ M1 از ساعت تصمیم جلوتر است و خروجی برای جلوگیری از نشت بسته شد.',
  SPECIALIST_OOS_EVIDENCE_NOT_RECORDED: 'هنوز آزمون معتبر افزایشی Validation/Locked OOS برای این متخصص ثبت نشده است.',
  SPECIALIST_MODELPREDICTION_PERSIST_FAILED: 'خروجی متخصص در دفتر ModelPrediction ذخیره نشد؛ برای جلوگیری از شاهد کاذب، چرخه fail closed شد.',
  OFFICIAL_MAMBA_REQUIRES_AN_UNAVAILABLE_LINUX_CUDA_RUNTIME_NATIVE_CAUSAL_SSM_IS_SEPARATE: 'Mamba رسمی به محیط Linux/CUDA نیاز دارد؛ SSM علّی بومی پروژه یک مدل جدا و فعال است.',
  OFFICIAL_MAMBA_LINUX_CUDA_RUNTIME_NOT_AVAILABLE_ON_THIS_WINDOWS_CPU_HOST: 'وابستگی رسمی Mamba روی این میزبان Windows/CPU قابل اجرا نیست.',
  THE_SHARED_CAUSAL_64_STEP_SEQUENCE_CONTRACT_EXISTS: 'قرارداد مشترک توالی علّی ۶۴ گام موجود است.',
  STRICT_TRUE_LEVEL2_READINESS_VALIDATOR_IS_INTEGRATED_TRAINING_REMAINS_BLOCKED_BY_DATA: 'اعتبارسنج سخت‌گیرانه Level 2 وصل است، اما بدون تاریخچهٔ عمق واقعی آموزش مجاز نیست.',
  PIT_GRAPH_MANIFEST_EXISTS_BUT_NEURAL_GNN_INCREMENTAL_OOS_VALUE_IS_NOT_PROVEN: 'مانیفست گراف Point-in-Time ساخته می‌شود، اما ارزش افزودهٔ خارج‌ازنمونهٔ GNN هنوز اثبات نشده است.',
  SYNCHRONIZED_CLOSED_M1_GRAPH_COVERAGE_IS_MEASURED_AT_RUNTIME: 'پوشش هم‌زمان کندل‌های بستهٔ M1 در زمان اجرا اندازه‌گیری می‌شود.',
  GRAPH_READINESS_AND_TRAIN_ONLY_ADJACENCY_CONTRACT_INTEGRATED_GNN_TRAINING_NOT_YET_AUTHORIZED: 'قرارداد گراف و ساخت adjacency فقط روی Train یکپارچه است؛ آموزش GNN تا اثبات شواهد مجاز نشده است.',
  CAUSAL_CANDLE_TENSOR_ADAPTER_INTEGRATED_VISION_TRAINING_REMAINS_BLOCKED_UNTIL_INCREMENTAL_OOS_VALUE: 'تنسور علّی کندل وصل است؛ مدل بینایی تا اثبات ارزش افزودهٔ مستقل خارج‌ازنمونه مسدود می‌ماند.',
  CURRENT_COORDINATOR_ARTIFACT_OR_PREQUENTIAL_EVIDENCE_PRESENT: 'مدل هماهنگ‌کننده، آرتیفکت یا شاهد پیش‌نگر واقعی دارد.',
  CURRENT_COORDINATOR_RUNTIME_BUNDLE_STATUS_UNAVAILABLE_FAIL_CLOSED: 'وضعیت زندهٔ Bundle هماهنگ‌کننده دریافت نشد؛ قابلیت اجرایی نامعلوم و بسته در نظر گرفته می‌شود.',
  CURRENT_COORDINATOR_NO_COMPLETE_COHERENT_APPROVED_BUNDLE: 'هیچ Bundle کامل، هم‌قرارداد و مصوب برای هماهنگ‌کنندهٔ فعلی آماده نیست.',
  CURRENT_COORDINATOR_APPROVED_BUNDLE_EXECUTION_ELIGIBLE: 'Bundle کامل و مصوب آماده است و تنظیم مسیر Unified نیز اجازهٔ اجرا دارد.',
  CURRENT_COORDINATOR_APPROVED_BUNDLE_NOT_ARMED: 'Bundle کامل و مصوب موجود است، اما مسیر اجرا در Runtime مسلح نیست.',
  NO_COMPLETE_COHERENT_APPROVED_BUNDLE: 'هیچ Bundle سه‌هدی کامل، هم‌قرارداد و مصوب در دسترس نیست.',
  INTEGRATED_RESEARCH_TECHNICAL_ERROR_OBSERVED: 'مسیر پژوهشی یکپارچه است، اما آخرین اجرای ثبت‌شده با خطای فنی متوقف شده است.',
  SHADOW_EXPERT_PRESENT_EXECUTION_AUTHORITY_DISABLED: 'متخصص در مسیر پژوهشی حاضر است اما مجوز مستقل ارسال سفارش ندارد.',
  NO_ARTIFACT_OR_MATURE_PREQUENTIAL_PREDICTION_OBSERVED: 'هنوز آرتیفکت یا پیش‌بینی بالغ پیش‌نگر ثبت نشده است.',
  NO_MATURE_PREQUENTIAL_PREDICTIONS: 'پیش‌بینی بالغ و قابل ارزیابی ثبت نشده است.',
  MATURE_PREQUENTIAL_PREDICTIONS_PRESENT: 'پیش‌بینی‌های بالغ پیش‌نگر ثبت شده‌اند.',
  ARTIFACT_OR_PREDICTION_PROVES_PROVIDER_PATH_WAS_AVAILABLE: 'آرتیفکت یا پیش‌بینی ثبت‌شده نشان می‌دهد مسیر ارائه‌دهنده واقعاً اجرا شده است.',
  NO_RUNTIME_EVIDENCE_AVAILABLE: 'شاهدی از اجرای واقعی این وابستگی در دسترس نیست.',
  OFFICIAL_KRONOS_RUNTIME_OR_LOCAL_CHECKPOINT_NOT_OBSERVED: 'اجرای رسمی Kronos یا checkpoint محلی آن هنوز در تله‌متری مشاهده نشده است.',
  IMPLEMENTED_BUT_WAITING_FOR_TWO_ELIGIBLE_COMPATIBLE_EXPERTS: 'Router پیاده شده اما هنوز دو متخصص سازگارِ واجد شرایط ندارد.',
  MATURE_COMPATIBLE_EXPERT_COMPETITION_AVAILABLE: 'رقابت معتبر بین متخصص‌های سازگار با شاهد بالغ شکل گرفته است.',
  ROUTING_SCOPES_DERIVED_FROM_REAL_FEEDBACK: 'دامنه‌های وزن‌دهی از بازخورد واقعی و بالغ ساخته شده‌اند.',
  NO_ROUTING_SCOPES: 'دامنهٔ معتبری برای وزن‌دهی Router ثبت نشده است.',
  AT_LEAST_TWO_COMPATIBLE_EXPERTS_REQUIRED: 'برای وزن‌دهی معتبر حداقل دو متخصص سازگار لازم است.',
  AT_LEAST_TWO_EXPERTS_PASSED_MATURE_PREQUENTIAL_GATE: 'حداقل دو متخصص از حداقل شاهد پیش‌نگر عبور کرده‌اند.',
  MATURE_PREQUENTIAL_EVIDENCE_PASSED: 'شاهد بالغ پیش‌نگر از گیت کیفیت عبور کرده است.',
  ACTIVE_PREQUENTIAL_PREDICTIONS_BELOW_MINIMUM: 'تعداد پیش‌بینی‌های فعال پیش‌نگر از حداقل لازم کمتر است.',
  INDEPENDENT_EVIDENCE_DAYS_BELOW_MINIMUM: 'تعداد روزهای مستقلِ شاهد از حداقل لازم کمتر است.',
  NET_DIRECTIONAL_RETURN_NOT_POSITIVE: 'بازده جهت‌دار خالص مثبت نیست.',
  AVERAGE_DIRECTIONAL_RETURN_NOT_POSITIVE: 'میانگین بازده جهت‌دار مثبت نیست.',
  DIRECTIONAL_HIT_LOWER_BOUND_NOT_ABOVE_CHANCE: 'کران پایین اطمینان Hit جهت از سطح شانس بالاتر نیست.',
  PREQUENTIAL_EVIDENCE_STALE: 'شاهد پیش‌نگر قدیمی است و برای وزن‌دهی تازه کافی نیست.',
  RECENT_PERFORMANCE_DRIFT_SHRINKAGE_APPLIED: 'به‌دلیل افت عملکرد اخیر، وزن با ضریب محافظه‌کارانه کوچک شده است.',
  WEIGHT_HISTORY_NOT_PERSISTED_FIXED_SHARE_USED_INSTEAD: 'تاریخچهٔ وزن ذخیره نشده و سهم ثابت محافظه‌کارانه جایگزین شده است.',
  ROUTER_WEIGHT_HISTORY_IS_NOT_YET_PERSISTED: 'تاریخچهٔ وزن‌های Router هنوز ذخیره نمی‌شود؛ فقط snapshot فعلی معتبر است.',
  CAUSAL_HISTORY_RECONSTRUCTED_FROM_EXACT_MATURED_EVIDENCE: 'تاریخچه فقط از شاهد بالغ، هم‌قرارداد و در دسترس در همان زمان بازسازی شده است.',
  NO_EXACT_CONTRACT_MATURE_PREQUENTIAL_EVIDENCE: 'برای این قرارداد دقیق هنوز شاهد بالغ پیش‌نگر وجود ندارد.',
  REAL_MATURE_EVIDENCE_PASSED_BOUNDED_DEMO_COLD_START_GATE: 'شاهد واقعی از گیت شروع محدود Demo عبور کرده است؛ وزن همچنان محدود و بدون اختیار مستقل سفارش است.',
  BOUNDED_DEMO_COLD_START_EVIDENCE_PASSED: 'حداقل شاهد واقعی لازم برای سهم کوچک و محدود Demo فراهم شده است.',
  DEMO_MATURE_PREDICTIONS_BELOW_COLD_START_MINIMUM: 'تعداد پیش‌بینی بالغ برای شروع محدود Demo کافی نیست.',
  DEMO_ACTIVE_PREDICTIONS_BELOW_COLD_START_MINIMUM: 'تعداد پیش‌بینی فعال برای شروع محدود Demo کافی نیست.',
  DEMO_INDEPENDENT_DAYS_BELOW_COLD_START_MINIMUM: 'تعداد روزهای مستقل برای شروع محدود Demo کافی نیست.',
  DEMO_PREQUENTIAL_EVIDENCE_STALE: 'شاهد پیش‌نگر Demo قدیمی است و وزن آن صفر نگه داشته شد.',
  DEMO_NET_DIRECTIONAL_RETURN_NOT_POSITIVE: 'بازده جهت‌دار خالص Demo مثبت نیست؛ وزن صفر می‌ماند.',
  DEMO_AVERAGE_DIRECTIONAL_RETURN_NOT_POSITIVE: 'میانگین بازده جهت‌دار Demo مثبت نیست؛ وزن صفر می‌ماند.',
  DEMO_ACTIVE_HIT_RATE_NOT_ABOVE_HALF: 'Hit فعال Demo از سطح شانس بالاتر نیست؛ وزن صفر می‌ماند.',
  NO_CAUSAL_ROUTER_WEIGHT_HISTORY_FOR_SELECTED_EXPERT: 'برای متخصص انتخاب‌شده تاریخچهٔ علّی وزن ثبت نشده است.',
  ROUTER_HISTORY_POINTS_HAVE_NO_MEASURED_WEIGHT: 'snapshot تاریخی وجود دارد اما وزن عددی معتبر در آن ثبت نشده است.',
  NO_VALID_EXPERT_BLEND_AUDIT_IN_DECISION_WINDOW: 'در پنجرهٔ تصمیم فعلی Audit معتبر و هم‌زمانی از ترکیب متخصص‌ها ثبت نشده است.',
  EXPERT_PNL_ASSOCIATION_CONTRACT_NOT_AVAILABLE: 'قرارداد ارتباط وزن متخصص با نتیجهٔ Demo در دسترس نیست.',
  NO_CLOSED_DEMO_EXPERIENCE_WITH_APPLIED_EXPERT_BLEND: 'هنوز معاملهٔ بسته‌شدهٔ Demo با وزن متخصصِ اعمال‌شده وجود ندارد.',
  DEMO_EXPERIENCE_MODEL_UNAVAILABLE: 'منبع DemoExperience برای ساخت این گزارش در دسترس نبود.',
  MATURE_PREQUENTIAL_SAMPLES_BELOW_MINIMUM: 'نمونهٔ بالغ برای کالیبراسیون و ارزیابی Conformal کافی نیست.',
  MATURE_PREQUENTIAL_CALIBRATION_AND_EVALUATION_AVAILABLE: 'کالیبراسیون و ارزیابی پیش‌نگر بالغ در دسترس است.',
  PREQUENTIAL_DIAGNOSTIC_ONLY_NO_EXECUTION_VETO: 'این سنجش فقط تشخیصی است و حق جلوگیری از اجرا یا ارسال سفارش ندارد.',
  MATURE_PROBABILITIES_PRESENT: 'احتمال‌های بالغ مدل برای سنجش عدم‌قطعیت موجود است.',
  NO_MATURE_PROBABILITIES: 'احتمال بالغی برای سنجش عدم‌قطعیت موجود نیست.',
  POLICY_PRESENT_BUT_NO_INDEPENDENT_ORDER_AUTHORITY: 'سیاست RL موجود است اما اختیار مستقل ارسال سفارش ندارد.',
  NO_PPO_POLICY_ARTIFACT_OBSERVED: 'آرتیفکت سیاست PPO مشاهده نشده است.',
  RL_POLICY_EVIDENCE_RECORDED_IN_UNIFIED_DECISIONS: 'شاهد سیاست RL داخل تصمیم‌های Unified ثبت شده است.',
  NO_RECORDED_RL_DECISION_EVIDENCE: 'شاهدی از مشارکت RL در تصمیم‌های Unified ثبت نشده است.',
  POLICY_ARTIFACT_PRESENT: 'آرتیفکت سیاست ثبت شده و قابل ردیابی است.',
  NO_POLICY_ARTIFACT: 'آرتیفکت سیاست در دسترس نیست.',
  CONTEXT_IS_INTEGRATED_INSIDE_COORDINATOR_NOT_AN_INDEPENDENT_VOTER: 'زمینهٔ خبر و ماکرو داخل هماهنگ‌کننده ادغام شده و رأی‌دهندهٔ مستقل نیست.',
  NO_RECENT_NON_MISSING_NEWS_CONTEXT_OBSERVED: 'زمینهٔ خبری معتبر و تازه‌ای در تصمیم‌ها مشاهده نشده است.',
  POINT_IN_TIME_CONTEXT_RECORDED: 'زمینهٔ علّی و point-in-time در زمان تصمیم ثبت شده است.',
  NO_CONTEXT_EVIDENCE: 'شاهدی از زمینهٔ خبر و ماکرو ثبت نشده است.',
  TRUE_MULTI_LEVEL_LEVEL2_ORDER_BOOK_HISTORY_IS_UNAVAILABLE: 'تاریخچهٔ واقعی عمق چندسطحی دفتر سفارش موجود نیست.',
  TRUSTWORTHY_STATE_ACTION_REWARD_NEXT_STATE_DONE_CORPUS_IS_MISSING: 'دیتاست معتبر انتقال‌های RL آفلاین هنوز ساخته نشده است.',
  SYNCHRONIZED_POINT_IN_TIME_CROSS_ASSET_GRAPH_COVERAGE_IS_NOT_VALIDATED: 'پوشش هم‌زمان و point-in-time دارایی‌ها برای GNN اعتبارسنجی نشده است.',
  BLOCKED_BY_REDUNDANT_INPUT_OR_NO_VALIDATED_IMAGE_CONTRACT: 'ارزش افزودهٔ مستقل ورودی تصویری نسبت به OHLCV خام هنوز اثبات نشده است.',
  NO_CAUSAL_DIFFUSION_ARTIFACT_OR_CALIBRATED_SCENARIO_BENCHMARK: 'آرتیفکت علّی و بنچمارک کالیبرهٔ سناریوهای Diffusion موجود نیست.',
  NO_DEFENSIBLE_GROUPED_POLICY_OBJECTIVE_OR_OFF_POLICY_EVALUATION_CONTRACT: 'هدف گروهی و قرارداد ارزیابی off-policy قابل دفاع موجود نیست.'
};

export function expertReasonLabel(value: string | null | undefined): string {
  const code = value?.trim();
  if (!code) return 'علت در منبع ثبت نشده است.';
  return reasonLabels[code] ?? `علت ثبت‌شده: ${code}`;
}

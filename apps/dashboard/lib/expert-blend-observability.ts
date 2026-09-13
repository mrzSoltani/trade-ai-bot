import type {
  ExpertBlendAudit,
  ExpertBlendProbability,
  ExpertPnlAssociation,
  UnifiedMarketAnalytics
} from './api';

type UnknownRecord = Record<string, unknown>;

const record = (value: unknown): UnknownRecord | null =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as UnknownRecord
    : null;

const finite = (value: unknown, minimum = -Infinity, maximum = Infinity): number | null =>
  typeof value === 'number' && Number.isFinite(value) && value >= minimum && value <= maximum
    ? value
    : null;

const text = (value: unknown): string | null => {
  if (typeof value !== 'string') return null;
  const output = value.trim();
  return output || null;
};

const iso = (value: unknown): string | null => {
  const raw = text(value);
  if (!raw) return null;
  const timestamp = Date.parse(raw);
  return Number.isFinite(timestamp) ? new Date(timestamp).toISOString() : null;
};

const texts = (value: unknown): string[] => Array.isArray(value)
  ? value.flatMap((item) => {
      const parsed = text(item);
      return parsed ? [parsed] : [];
    })
  : [];

const probability = (value: unknown): ExpertBlendProbability | null => {
  const source = record(value);
  const buy = finite(source?.buy, 0, 1);
  const flat = finite(source?.flat, 0, 1);
  const sell = finite(source?.sell, 0, 1);
  if (buy === null || flat === null || sell === null || Math.abs(buy + flat + sell - 1) > 1e-4) {
    return null;
  }
  return { buy, flat, sell };
};

const snapshot = (value: unknown): NonNullable<ExpertBlendAudit['baseline']> | null => {
  const source = record(value);
  const probabilities = probability(source?.probabilities);
  if (!source || !probabilities) return null;
  return {
    probabilities,
    action: text(source.action),
    edgeR: finite(source.edgeR, -20, 20)
  };
};

/** Strict public parser: malformed blend telemetry is omitted, never repaired. */
export function parseExpertBlendAudit(value: unknown): ExpertBlendAudit | null {
  const source = record(value);
  if (
    !source
    || source.contractVersion !== 'bounded-demo-expert-blend-v1'
    || source.demoOnly !== true
    || source.singleCoordinator !== true
    || source.executionAuthority !== false
  ) return null;
  const timestamp = iso(source.timestamp);
  const baseline = snapshot(source.baseline);
  const final = snapshot(source.final);
  const totalWeight = finite(source.totalWeight, 0, .15);
  const effectiveExternalWeight = finite(source.effectiveExternalWeight, 0, .15);
  const disagreement = finite(source.disagreement, 0, 1);
  if (
    !timestamp
    || !baseline
    || !final
    || totalWeight === null
    || effectiveExternalWeight === null
    || disagreement === null
  ) return null;

  const perHorizon = (Array.isArray(source.perHorizon) ? source.perHorizon : []).flatMap((item) => {
    const horizon = record(item);
    const horizonName = text(horizon?.horizon);
    const horizonWeight = finite(horizon?.totalWeight, 0, .15);
    if (!horizon || !horizonName || !['5m', '15m', '30m'].includes(horizonName) || horizonWeight === null) return [];
    const experts = (Array.isArray(horizon.experts) ? horizon.experts : []).flatMap((entry) => {
      const expert = record(entry);
      const expertId = text(expert?.expertId);
      const modelVersion = text(expert?.modelVersion);
      const rawProbabilities = probability(expert?.rawProbabilities);
      const routerWeight = finite(expert?.routerWeight, 0, 1);
      const effectiveWeight = finite(expert?.effectiveWeight, 0, .15);
      if (!expert || !expertId || !modelVersion || !rawProbabilities || routerWeight === null || effectiveWeight === null) return [];
      const evidence = record(expert.evidence);
      return [{
        expertId,
        modelVersion,
        algorithm: text(expert.algorithm),
        horizon: text(expert.horizon) ?? horizonName,
        rawProbabilities,
        routerWeight,
        effectiveWeight,
        evidence: evidence ? {
          status: text(evidence.status),
          maturePredictions: finite(evidence.maturePredictions, 0),
          activePredictions: finite(evidence.activePredictions, 0),
          independentDays: finite(evidence.independentDays, 0),
          activeHitRate: finite(evidence.activeHitRate, 0, 1),
          netDirectionalReturn: finite(evidence.netDirectionalReturn),
          lastEvidenceAt: iso(evidence.lastEvidenceAt),
          reasons: texts(evidence.reasons)
        } : null,
        reasons: texts(expert.reasons)
      }];
    });
    return [{ horizon: horizonName, totalWeight: horizonWeight, experts }];
  });

  return {
    contractVersion: 'bounded-demo-expert-blend-v1',
    timestamp,
    demoOnly: true,
    singleCoordinator: true,
    executionAuthority: false,
    applied: source.applied === true,
    baseline,
    final,
    totalWeight,
    effectiveExternalWeight,
    disagreement,
    changedAction: source.changedAction === true,
    abstain: source.abstain === true,
    perHorizon,
    sourceModelVersions: texts(source.sourceModelVersions),
    reasons: texts(source.reasons)
  };
}

export type ExpertBlendDecisionPoint = {
  timestamp: string;
  symbol: string;
  audit: ExpertBlendAudit;
};

export function expertBlendDecisionPoints(
  analytics: UnifiedMarketAnalytics | null | undefined
): ExpertBlendDecisionPoint[] {
  return (analytics?.decisions ?? []).flatMap((decision) => {
    const decisionTimestamp = iso(decision.timestamp);
    const symbol = text(decision.symbol);
    const audit = parseExpertBlendAudit(decision.expertBlend);
    if (!decisionTimestamp || !symbol || !audit || audit.timestamp !== decisionTimestamp) return [];
    return [{ timestamp: decisionTimestamp, symbol, audit }];
  }).sort((left, right) => left.timestamp.localeCompare(right.timestamp)
    || left.symbol.localeCompare(right.symbol));
}

export type ParsedExpertPnlAssociation = Required<Pick<ExpertPnlAssociation,
  'contractVersion' | 'availability' | 'statusReason' | 'causalAttribution' | 'interpretation' | 'source' | 'window'
>> & {
  closedExperiencesWithContract: number | null;
  influencedClosedExperiences: number | null;
  experts: NonNullable<ExpertPnlAssociation['experts']>;
};

export function parseExpertPnlAssociation(value: unknown): ParsedExpertPnlAssociation | null {
  const source = record(value);
  if (
    !source
    || source.contractVersion !== 'demo-expert-blend-pnl-association-v1'
    || source.causalAttribution !== false
    || source.interpretation !== 'weight_scaled_association_not_incremental_causal_pnl'
  ) return null;
  return {
    contractVersion: 'demo-expert-blend-pnl-association-v1',
    availability: text(source.availability) ?? 'unavailable',
    statusReason: text(source.statusReason) ?? 'ASSOCIATION_STATUS_NOT_RECORDED',
    causalAttribution: false,
    interpretation: 'weight_scaled_association_not_incremental_causal_pnl',
    source: text(source.source) ?? 'unknown',
    window: text(source.window) ?? 'unknown',
    closedExperiencesWithContract: finite(source.closedExperiencesWithContract, 0),
    influencedClosedExperiences: finite(source.influencedClosedExperiences, 0),
    experts: (Array.isArray(source.experts) ? source.experts : []).flatMap((item) => {
      const expert = record(item);
      const expertId = text(expert?.expertId);
      if (!expert || !expertId) return [];
      return [{
        expertId,
        influencedTrades: finite(expert.influencedTrades, 0),
        realizedPnlSamples: finite(expert.realizedPnlSamples, 0),
        rewardReturnSamples: finite(expert.rewardReturnSamples, 0),
        wins: finite(expert.wins, 0),
        losses: finite(expert.losses, 0),
        breakeven: finite(expert.breakeven, 0),
        averageEffectiveWeight: finite(expert.averageEffectiveWeight, 0, .15),
        weightedRealizedPnl: finite(expert.weightedRealizedPnl),
        weightedRewardReturn: finite(expert.weightedRewardReturn),
        lastClosedAt: iso(expert.lastClosedAt)
      }];
    })
  };
}

export function expertBlendZeroWeightReasons(points: ExpertBlendDecisionPoint[]): Array<{ reason: string; count: number }> {
  const counts = new Map<string, number>();
  for (const point of points) {
    if ((point.audit.effectiveExternalWeight ?? 0) > 0) continue;
    const reasons = new Set([
      ...(point.audit.reasons ?? []),
      ...(point.audit.perHorizon ?? []).flatMap((horizon) =>
        (horizon.experts ?? []).flatMap((expert) => [
          ...(expert.reasons ?? []),
          ...(expert.evidence?.reasons ?? [])
        ])
      )
    ]);
    for (const reason of reasons) counts.set(reason, (counts.get(reason) ?? 0) + 1);
  }
  return [...counts.entries()]
    .map(([reason, count]) => ({ reason, count }))
    .sort((left, right) => right.count - left.count || left.reason.localeCompare(right.reason));
}

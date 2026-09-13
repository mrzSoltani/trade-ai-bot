/**
 * Deterministic, point-in-time news context for the shared market state.
 *
 * The text/translation pipeline is intentionally not used here.  A cluster's
 * structured bias is produced by the existing analysis pipeline, while this
 * module only consumes fields that were observable at `decisionAt`.  Missing
 * or stale news is represented explicitly instead of being silently treated
 * as a directional signal.
 */

export const NEWS_SNAPSHOT_FEATURE_NAMES = [
  'news_directional_score',
  'news_confidence',
  'news_high_impact',
  'news_recent_high_impact_15m',
  'news_count_norm',
  'news_conflict',
  'news_source_count_norm',
  'news_age_norm',
  'news_missing_mask'
] as const;

export type PointInTimeNewsCluster = {
  affectedSymbols?: unknown;
  expectedBias?: unknown;
  biasVotes?: unknown;
  confidence?: unknown;
  impactLevel?: unknown;
  conflicting?: unknown;
  sourceCount?: unknown;
  availableTime?: unknown;
  firstSeenAt?: unknown;
  processingTime?: unknown;
  publishedAt?: unknown;
  lastSeenAt?: unknown;
  observedAt?: unknown;
  collectedAt?: unknown;
  ingestionTime?: unknown;
};

/**
 * Execution vetoes use a deliberately narrower contract than the model
 * feature vector.  The v7 vector keeps observing every raw cluster conflict;
 * only fresh, material, directional evidence can stop an order.
 *
 * The 180 minute horizon is the existing exponential recency time constant.
 * At its boundary a minimum-confidence medium-impact item still has weight
 * .6 * .6 * exp(-1) ~= .132, just above the bounded .12 floor.
 */
export const NEWS_BLOCKING_POLICY = {
  version: 'news-blocking-policy-v1',
  minimumImpactScore: .6,
  minimumConfidence: .6,
  maximumAgeMinutes: 180,
  minimumEffectiveWeight: .12,
  minimumConflictSourceCount: 2,
  requiresDirectionalBias: true,
  requiresOpposingSymbolVotes: true
} as const;

export type NewsBlockingPolicyTelemetry = {
  version: typeof NEWS_BLOCKING_POLICY.version;
  minimumImpactScore: number;
  minimumConfidence: number;
  maximumAgeMinutes: number;
  minimumEffectiveWeight: number;
  minimumConflictSourceCount: number;
  requiresDirectionalBias: boolean;
  requiresOpposingSymbolVotes: boolean;
  observedConflictCount: number;
  symbolDirectionalConflictCount: number;
  actionableDirectionalCount: number;
  blockingConflictCount: number;
  strongestActionableWeight: number;
};

export type NewsSnapshot = {
  features: number[];
  relevantClusterCount: number;
  latestObservedAt: string | null;
  /**
   * `observed` means a symbol-relevant cluster was available, `empty` means
   * the feed responded but no relevant cluster was in the lookback window,
   * and `missing` means the caller supplied no feed observations at all.
   * Keeping empty separate from missing prevents a quiet news session from
   * being mistaken for a broken collector.
   */
  quality: 'observed' | 'empty' | 'missing';
  directionalScore: number;
  confidence: number;
  highImpact: number;
  recentHighImpact: boolean;
  /** Raw observed conflict; this preserves feature[5] / v7 semantics. */
  conflicting: boolean;
  /** Narrow execution-veto signal; never substitute this into feature[5]. */
  blockingConflict: boolean;
  blockingRecentHighImpact: boolean;
  actionableDirectionalScore: number;
  actionableConfidence: number;
  conflictPolicy: NewsBlockingPolicyTelemetry;
  sourceCount: number;
  ageMinutes: number | null;
};

const finite = (value: unknown, fallback = 0): number => typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const clip = (value: number, minimum: number, maximum: number): number => Math.max(minimum, Math.min(maximum, value));
const timestamp = (value: unknown): number => {
  const parsed = value instanceof Date ? value.getTime() : new Date(String(value ?? '')).getTime();
  return Number.isFinite(parsed) ? parsed : Number.NaN;
};
const bias = (value: unknown): number => {
  const normalized = String(value ?? '').toLowerCase();
  return normalized === 'bullish' ? 1 : normalized === 'bearish' ? -1 : 0;
};
const impact = (value: unknown): number => {
  const normalized = String(value ?? '').toLowerCase();
  return normalized === 'high' ? 1 : normalized === 'medium' ? .6 : .25;
};
const symbolValue = (value: unknown, symbol: string): unknown => value && typeof value === 'object'
  ? Object.entries(value as Record<string, unknown>)
    .find(([key]) => key.toUpperCase() === symbol.toUpperCase())?.[1]
  : undefined;
const hasOpposingDirectionalVotes = (value: unknown): boolean => {
  if (!value || typeof value !== 'object') return false;
  const votes = Object.fromEntries(
    Object.entries(value as Record<string, unknown>)
      .map(([key, count]) => [key.toLowerCase(), count])
  );
  return finite(votes.bullish) > 0 && finite(votes.bearish) > 0;
};
const emptyConflictPolicy = (): NewsBlockingPolicyTelemetry => ({
  version: NEWS_BLOCKING_POLICY.version,
  minimumImpactScore: NEWS_BLOCKING_POLICY.minimumImpactScore,
  minimumConfidence: NEWS_BLOCKING_POLICY.minimumConfidence,
  maximumAgeMinutes: NEWS_BLOCKING_POLICY.maximumAgeMinutes,
  minimumEffectiveWeight: NEWS_BLOCKING_POLICY.minimumEffectiveWeight,
  minimumConflictSourceCount: NEWS_BLOCKING_POLICY.minimumConflictSourceCount,
  requiresDirectionalBias: NEWS_BLOCKING_POLICY.requiresDirectionalBias,
  requiresOpposingSymbolVotes: NEWS_BLOCKING_POLICY.requiresOpposingSymbolVotes,
  observedConflictCount: 0,
  symbolDirectionalConflictCount: 0,
  actionableDirectionalCount: 0,
  blockingConflictCount: 0,
  strongestActionableWeight: 0
});

/** Build a causal news vector.  Default lookback is deliberately bounded. */
export function buildNewsSnapshot(
  symbol: string,
  decisionAt: Date,
  clusters: PointInTimeNewsCluster[],
  lookbackMinutes = 24 * 60
): NewsSnapshot {
  const decisionMs = decisionAt.getTime();
  if (!Number.isFinite(decisionMs)) throw new Error('INVALID_NEWS_DECISION_TIMESTAMP');
  const lowerBound = decisionMs - Math.max(1, lookbackMinutes) * 60_000;
  const relevant = clusters.flatMap((cluster) => {
    const affected = Array.isArray(cluster.affectedSymbols)
      ? cluster.affectedSymbols.map((value) => String(value).toUpperCase())
      : [];
    if (!affected.includes(symbol.toUpperCase())) return [];
    // Publication time describes the event, not when this system actually
    // knew about it. Never fall back to publishedAt: a late scrape/backfill
    // must not leak an old headline into an earlier market decision.
    // A cluster is a mutable aggregate: confidence, bias votes, conflict and
    // source count can all change when a later article joins it.  Therefore
    // the current aggregate cannot be backdated to firstSeenAt.  Until an
    // immutable observation history exists, make the whole current state
    // available at the latest known mutation/observation clock.  This loses
    // some historical news coverage, but it prevents future corroboration
    // from leaking into an earlier trading decision.
    const knowledgeClocks = [
      cluster.availableTime,
      cluster.firstSeenAt,
      cluster.observedAt,
      cluster.collectedAt,
      cluster.ingestionTime,
      cluster.lastSeenAt,
      cluster.processingTime
    ].map(timestamp).filter(Number.isFinite);
    const observedMs = knowledgeClocks.length
      ? Math.max(...knowledgeClocks)
      : Number.NaN;
    if (!Number.isFinite(observedMs) || observedMs > decisionMs || observedMs < lowerBound) return [];
    const confidence = clip(finite(cluster.confidence), 0, 1);
    const ageMinutes = Math.max(0, (decisionMs - observedMs) / 60_000);
    const recency = Math.exp(-ageMinutes / 180);
    const weight = impact(cluster.impactLevel) * confidence * recency;
    const expected = symbolValue(cluster.expectedBias, symbol);
    const symbolBiasVotes = symbolValue(cluster.biasVotes, symbol);
    return [{
      cluster,
      observedMs,
      confidence,
      impact: impact(cluster.impactLevel),
      direction: bias(expected),
      symbolDirectionalConflict: hasOpposingDirectionalVotes(symbolBiasVotes),
      weight,
      ageMinutes
    }];
  }).sort((left, right) => left.observedMs - right.observedMs);

  if (!relevant.length) {
    return {
      features: [...new Array(NEWS_SNAPSHOT_FEATURE_NAMES.length - 1).fill(0), clusters.length ? 0 : 1],
      relevantClusterCount: 0,
      latestObservedAt: null,
      quality: clusters.length ? 'empty' : 'missing',
      directionalScore: 0,
      confidence: 0,
      highImpact: 0,
      recentHighImpact: false,
      conflicting: false,
      blockingConflict: false,
      blockingRecentHighImpact: false,
      actionableDirectionalScore: 0,
      actionableConfidence: 0,
      conflictPolicy: emptyConflictPolicy(),
      sourceCount: 0,
      ageMinutes: null
    };
  }
  const totalWeight = relevant.reduce((sum, item) => sum + item.weight, 0);
  const directional = totalWeight > Number.EPSILON
    ? relevant.reduce((sum, item) => sum + item.direction * item.weight, 0) / totalWeight
    : 0;
  const latest = relevant.at(-1)!;
  const highImpact = Math.max(...relevant.map((item) => item.impact));
  const recentHigh = relevant.some((item) => item.impact >= 1 && item.ageMinutes <= 15) ? 1 : 0;
  const conflict = relevant.some((item) => item.cluster.conflicting === true) ? 1 : 0;
  const actionableDirectional = relevant.filter((item) =>
    item.impact >= NEWS_BLOCKING_POLICY.minimumImpactScore
    && item.confidence >= NEWS_BLOCKING_POLICY.minimumConfidence
    && item.ageMinutes <= NEWS_BLOCKING_POLICY.maximumAgeMinutes
    && item.weight >= NEWS_BLOCKING_POLICY.minimumEffectiveWeight
    && item.direction !== 0
  );
  const actionableWeight = actionableDirectional.reduce((sum, item) => sum + item.weight, 0);
  const actionableDirectionalScore = actionableWeight > Number.EPSILON
    ? actionableDirectional.reduce((sum, item) => sum + item.direction * item.weight, 0) / actionableWeight
    : 0;
  const actionableConfidence = actionableDirectional.length
    ? Math.max(...actionableDirectional.map((item) => item.confidence))
    : 0;
  const blockingConflicts = actionableDirectional.filter((item) =>
    item.cluster.conflicting === true
    && item.symbolDirectionalConflict
    && finite(item.cluster.sourceCount) >= NEWS_BLOCKING_POLICY.minimumConflictSourceCount
  );
  const blockingRecentHigh = actionableDirectional.some((item) =>
    item.impact >= 1 && item.ageMinutes <= 15
  );
  const observedConflictCount = relevant.filter((item) => item.cluster.conflicting === true).length;
  const symbolDirectionalConflictCount = relevant.filter((item) =>
    item.cluster.conflicting === true && item.symbolDirectionalConflict
  ).length;
  const sourceCount = Math.max(...relevant.map((item) => Math.max(0, finite(item.cluster.sourceCount))), 0);
  const confidence = clip(Math.max(...relevant.map((item) => item.confidence)), 0, 1);
  return {
    features: [
      clip(directional, -1, 1),
      clip(Math.max(...relevant.map((item) => item.confidence)), 0, 1),
      clip(highImpact, 0, 1),
      recentHigh,
      clip(relevant.length / 8, 0, 1),
      conflict,
      clip(sourceCount / 10, 0, 1),
      clip(latest.ageMinutes / (24 * 60), 0, 1),
      0
    ],
    relevantClusterCount: relevant.length,
    latestObservedAt: new Date(latest.observedMs).toISOString(),
    quality: 'observed',
    directionalScore: clip(directional, -1, 1),
    confidence,
    highImpact: clip(highImpact, 0, 1),
    recentHighImpact: recentHigh === 1,
    conflicting: conflict === 1,
    blockingConflict: blockingConflicts.length > 0,
    blockingRecentHighImpact: blockingRecentHigh,
    actionableDirectionalScore: clip(actionableDirectionalScore, -1, 1),
    actionableConfidence: clip(actionableConfidence, 0, 1),
    conflictPolicy: {
      ...emptyConflictPolicy(),
      observedConflictCount,
      symbolDirectionalConflictCount,
      actionableDirectionalCount: actionableDirectional.length,
      blockingConflictCount: blockingConflicts.length,
      strongestActionableWeight: actionableDirectional.length
        ? Math.max(...actionableDirectional.map((item) => item.weight))
        : 0
    },
    sourceCount,
    ageMinutes: latest.ageMinutes
  };
}

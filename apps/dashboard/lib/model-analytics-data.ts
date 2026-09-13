import type {
  ModelRecent,
  UnifiedMarketAnalytics,
  UnifiedRlShadowOverview,
  UnifiedTrainingProgress
} from './api';

export type AnalyticsChartPoint = {
  key: string;
  /** Values with different continuity keys must never share a line segment. */
  continuityKey?: string;
  label: string;
  title: string;
  values: Record<string, number | null>;
  metadata?: Record<string, string | number | boolean | null>;
};

export type FunnelStep = { key: string; label: string; count: number };
export type BlockerCount = { reason: string; count: number };
export type RlCategoryCount = { key: string; label: string; count: number };
export type RlSessionScore = {
  session: string;
  samples: number;
  meanReward: number;
  meanAdvantage: number | null;
  positiveAdvantageRate: number | null;
};

const finite = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value) ? value : null;
const validClock = (value: unknown): string | null => {
  if (typeof value !== 'string') return null;
  const time = new Date(value).getTime();
  return Number.isFinite(time) ? new Date(time).toISOString() : null;
};
const clockLabel = (value: string): string => value.slice(5, 16).replace('T', ' ');

type UnknownRecord = Record<string, unknown>;

const record = (value: unknown): UnknownRecord | null => (
  typeof value === 'object' && value !== null && !Array.isArray(value)
    ? value as UnknownRecord
    : null
);

const nonEmptyText = (value: unknown): string | null => {
  if (typeof value !== 'string') return null;
  const output = value.trim();
  return output ? output : null;
};

const familyFromText = (value: string | null): string | null => {
  if (!value) return null;
  const normalized = value.toLowerCase();
  if (normalized.includes('patchtst')) return 'patchtst';
  if (normalized.includes('tabm')) return 'tabm';
  if (normalized.includes('temporal_cnn') || normalized.includes('causal_tcn') || /(^|[^a-z0-9])tcn([^a-z0-9]|$)/.test(normalized)) return 'tcn';
  if (normalized.includes('lightgbm') || normalized.includes('lgbm')) return 'lightgbm';
  return null;
};

const familySlug = (value: string): string => value
  .toLowerCase()
  .replace(/[^a-z0-9]+/g, '-')
  .replace(/^-+|-+$/g, '') || 'unknown';

function qualityModelFamily(
  point: unknown,
  head: unknown,
  bundleId: string | null,
  modelVersion: string | null,
  fallbackIdentity: string
): string {
  const pointRecord = record(point);
  const headRecord = record(head);
  const headAlgorithm = nonEmptyText(headRecord?.algorithm);
  const pointAlgorithm = nonEmptyText(pointRecord?.algorithm);
  const knownFamily = familyFromText(headAlgorithm)
    ?? familyFromText(pointAlgorithm)
    ?? familyFromText(modelVersion)
    ?? familyFromText(bundleId);
  if (knownFamily) return knownFamily;

  const explicitAlgorithm = headAlgorithm ?? pointAlgorithm;
  if (explicitAlgorithm) return `algorithm-${familySlug(explicitAlgorithm)}`;

  // Missing family evidence must not connect unrelated historical artifacts.
  return `unknown-${familySlug(modelVersion ?? bundleId ?? fallbackIdentity)}`;
}

const canonicalSymbol = (value: unknown): string | null => {
  if (typeof value !== 'string') return null;
  const symbol = value.trim().toUpperCase();
  return symbol && /^[A-Z0-9._-]+$/.test(symbol) ? symbol : null;
};

/** Instruments present in the real analytical decision window. */
export function analyticsSymbols(analytics: UnifiedMarketAnalytics | null): string[] {
  const output: string[] = [];
  const seen = new Set<string>();
  for (const decision of analytics?.decisions ?? []) {
    const symbol = canonicalSymbol(decision.symbol);
    if (!symbol || seen.has(symbol)) continue;
    seen.add(symbol);
    output.push(symbol);
  }
  return output;
}

/**
 * Creates a single-instrument view and recomputes every displayed counter
 * from those same visible decisions. This avoids overlaying unrelated markets
 * as several same-colour copies of one time series.
 */
export function scopeAnalyticsToSymbol(
  analytics: UnifiedMarketAnalytics | null,
  selectedSymbol: string | null
): UnifiedMarketAnalytics | null {
  if (!analytics) return null;
  const symbol = canonicalSymbol(selectedSymbol);
  if (!symbol) return analytics;
  const decisions = (analytics.decisions ?? []).filter(
    (decision) => canonicalSymbol(decision.symbol) === symbol
  );
  const blockers = new Map<string, number>();
  for (const decision of decisions) {
    for (const reason of decision.reasons ?? []) {
      if (typeof reason !== 'string' || !reason) continue;
      blockers.set(reason, (blockers.get(reason) ?? 0) + 1);
    }
  }
  return {
    ...analytics,
    sampleCount: decisions.length,
    tradeActions: decisions.filter((item) => item.action === 'buy' || item.action === 'sell').length,
    executableDecisions: decisions.filter((item) => item.executionEligible === true).length,
    blockerCounts: [...blockers.entries()].map(([reason, count]) => ({ reason, count })),
    decisions
  };
}

type ValidRlReward = {
  availableAt: string;
  symbol: string;
  policyVersion: string;
  policyReward: number;
  advantage: number | null;
  action: string;
  source: string;
  session: string;
};

function validRlRewards(overview: UnifiedRlShadowOverview | null): ValidRlReward[] {
  return (overview?.feedback ?? []).flatMap((feedback) => {
    const symbol = typeof feedback.symbol === 'string' && feedback.symbol ? feedback.symbol : 'market';
    const policyVersion = typeof feedback.policyVersion === 'string' && feedback.policyVersion
      ? feedback.policyVersion
      : 'policy unavailable';
    return (feedback.rewardSeries ?? []).flatMap((sample) => {
      const availableAt = validClock(sample.availableAt);
      const policyReward = finite(sample.policyReward);
      if (!availableAt || policyReward === null) return [];
      return [{
        availableAt,
        symbol,
        policyVersion,
        policyReward,
        advantage: finite(sample.advantage),
        action: typeof sample.action === 'string' && sample.action ? sample.action : 'unknown',
        source: typeof sample.source === 'string' && sample.source ? sample.source : 'unknown',
        session: typeof sample.session === 'string' && sample.session ? sample.session : 'unknown'
      }];
    });
  }).sort((left, right) => left.availableAt.localeCompare(right.availableAt)
    || left.symbol.localeCompare(right.symbol)
    || left.policyVersion.localeCompare(right.policyVersion));
}

export function buildRlRewardTrajectory(overview: UnifiedRlShadowOverview | null): AnalyticsChartPoint[] {
  const cumulative = new Map<string, { reward: number; advantage: number; advantageSamples: number }>();
  return validRlRewards(overview).map((sample, index) => {
    const continuityKey = `${sample.symbol}:${sample.policyVersion}`;
    const previous = cumulative.get(continuityKey) ?? { reward: 0, advantage: 0, advantageSamples: 0 };
    const next = {
      reward: previous.reward + sample.policyReward,
      advantage: previous.advantage + (sample.advantage ?? 0),
      advantageSamples: previous.advantageSamples + (sample.advantage === null ? 0 : 1)
    };
    cumulative.set(continuityKey, next);
    return {
      key: `${sample.availableAt}:${sample.symbol}:${sample.policyVersion}:${index}`,
      continuityKey,
      label: clockLabel(sample.availableAt),
      title: `${sample.symbol} | ${sample.action} | ${sample.source} | ${sample.availableAt}`,
      values: {
        reward: sample.policyReward,
        advantage: sample.advantage,
        cumulativeReward: next.reward,
        cumulativeAdvantage: next.advantageSamples > 0 ? next.advantage : null
      }
    };
  });
}

export function buildRlActionDistribution(overview: UnifiedRlShadowOverview | null): RlCategoryCount[] {
  const labels: Record<string, string> = {
    target_long: 'نظر Buy',
    target_short: 'نظر Sell',
    target_flat: 'بدون معامله',
    reduce_half: 'کاهش نصف پوزیشن',
    hold: 'نگهداری'
  };
  const counts = new Map<string, number>();
  for (const sample of validRlRewards(overview)) counts.set(sample.action, (counts.get(sample.action) ?? 0) + 1);
  return [...counts.entries()]
    .map(([key, count]) => ({ key, label: labels[key] ?? key, count }))
    .sort((left, right) => right.count - left.count || left.key.localeCompare(right.key));
}

export function buildRlSessionScores(overview: UnifiedRlShadowOverview | null): RlSessionScore[] {
  const grouped = new Map<string, ValidRlReward[]>();
  for (const sample of validRlRewards(overview)) {
    const rows = grouped.get(sample.session) ?? [];
    rows.push(sample);
    grouped.set(sample.session, rows);
  }
  return [...grouped.entries()].map(([session, rows]) => {
    const advantages = rows.flatMap((row) => row.advantage === null ? [] : [row.advantage]);
    return {
      session,
      samples: rows.length,
      meanReward: rows.reduce((sum, row) => sum + row.policyReward, 0) / rows.length,
      meanAdvantage: advantages.length ? advantages.reduce((sum, value) => sum + value, 0) / advantages.length : null,
      positiveAdvantageRate: advantages.length ? advantages.filter((value) => value > 0).length / advantages.length : null
    };
  }).sort((left, right) => right.samples - left.samples || left.session.localeCompare(right.session));
}

export function buildHeadProbabilityPoints(
  analytics: UnifiedMarketAnalytics | null,
  horizonMinutes: number
): AnalyticsChartPoint[] {
  return (analytics?.decisions ?? []).flatMap((decision, index) => {
    const timestamp = validClock(decision.timestamp);
    const head = decision.heads?.find((item) => item.horizonMinutes === horizonMinutes);
    const up = finite(head?.pUp);
    const flat = finite(head?.pFlat);
    const down = finite(head?.pDown);
    if (!timestamp || up === null || flat === null || down === null) return [];
    const symbol = decision.symbol || 'market';
    return [{
      key: `${timestamp}:${symbol}:${horizonMinutes}:${index}`,
      continuityKey: symbol,
      label: clockLabel(timestamp),
      title: `${symbol} | ${timestamp}`,
      values: { up, flat, down }
    }];
  });
}

export function buildHeadQualityPoints(
  progress: UnifiedTrainingProgress | null,
  horizonMinutes: number
): AnalyticsChartPoint[] {
  type QualityCandidate = AnalyticsChartPoint & {
    dedupeKey: string;
    sourceIndex: number;
    timestampMs: number;
  };

  const deduplicated = new Map<string, QualityCandidate>();
  for (const [index, point] of (progress?.points ?? []).entries()) {
    const timestamp = validClock(point.finishedAt ?? point.startedAt);
    const heads = point.heads ?? point.quality?.heads ?? [];
    const head = heads.find((item) => item.horizonMinutes === horizonMinutes);
    if (!timestamp || !head) continue;
    const testReturn = finite(head.quality?.testNetReturn);
    const stressReturn = finite(head.quality?.stressNetReturn);
    const sharpe = finite(head.quality?.testSharpe);
    if (testReturn === null && stressReturn === null && sharpe === null) continue;

    const bundleId = nonEmptyText(point.bundleId);
    const modelVersion = nonEmptyText(head.modelVersion);
    const identity = bundleId ?? modelVersion ?? `point-${index}`;
    const family = qualityModelFamily(point, head, bundleId, modelVersion, identity);
    const dedupeKey = `${family}:${horizonMinutes}:${identity}`;
    const candidate: QualityCandidate = {
      key: dedupeKey,
      continuityKey: `unified-head-${family}-${horizonMinutes}`,
      label: clockLabel(timestamp),
      title: `${bundleId ?? modelVersion ?? 'bundle'} | ${family} | ${timestamp} | ${head.status ?? point.status ?? 'unknown'}`,
      values: { testReturn, stressReturn, sharpe },
      dedupeKey,
      sourceIndex: index,
      timestampMs: new Date(timestamp).getTime()
    };
    const previous = deduplicated.get(dedupeKey);
    if (
      !previous
      || candidate.timestampMs > previous.timestampMs
      || (candidate.timestampMs === previous.timestampMs && candidate.sourceIndex > previous.sourceIndex)
    ) {
      deduplicated.set(dedupeKey, candidate);
    }
  }

  return [...deduplicated.values()]
    .sort((left, right) => left.timestampMs - right.timestampMs || left.sourceIndex - right.sourceIndex)
    .map(({ dedupeKey: _dedupeKey, sourceIndex: _sourceIndex, timestampMs: _timestampMs, ...point }) => point);
}

export function buildRlPolicyPoints(recent: ModelRecent | null): AnalyticsChartPoint[] {
  return (recent?.rlPolicies ?? [])
    .filter((policy) => /-M1-/i.test(policy.policyVersion))
    .flatMap((policy, index) => {
      const timestamp = validClock(policy.createdAt);
      if (!timestamp) return [];
      const metrics = policy.evaluationMetrics ?? {};
      const configuredSymbol = typeof policy.trainingConfig?.symbol === 'string'
        ? policy.trainingConfig.symbol.trim().toUpperCase()
        : '';
      const inferredSymbol = /^(?:rl-(?:ppo|dqn)-)?([A-Z0-9._-]+)-M1-/i.exec(policy.policyVersion)?.[1]?.toUpperCase() ?? '';
      const continuityKey = configuredSymbol || inferredSymbol || policy.policyVersion;
      const independentLockedHoldout = finite(metrics.locked_holdout_evaluated) === 1
        && finite(metrics.locked_holdout_total_return) !== null;
      const legacyEvidence = !independentLockedHoldout && (
        finite(metrics.validation_total_return) !== null
        || finite(metrics.stress_cost_total_return) !== null
        || finite(metrics.walk_forward_mean_return) !== null
      );
      if (!independentLockedHoldout && !legacyEvidence) return [];
      return [{
        key: policy.policyVersion,
        continuityKey: `${continuityKey}:${independentLockedHoldout ? 'locked-v2' : 'legacy-v1'}`,
        label: clockLabel(timestamp),
        title: `${policy.policyVersion} | ${policy.status}`,
        values: {
          selectionValidationReturn: independentLockedHoldout
            ? finite(metrics.selection_validation_total_return)
            : finite(metrics.validation_total_return),
          lockedHoldoutReturn: independentLockedHoldout
            ? finite(metrics.locked_holdout_total_return)
            : null,
          lockedHoldoutStressReturn: independentLockedHoldout
            ? finite(metrics.locked_holdout_stress_total_return)
            : null,
          legacyStressReturn: legacyEvidence
            ? finite(metrics.stress_cost_total_return)
            : null,
          selectionValidationSharpe: independentLockedHoldout
            ? finite(metrics.selection_validation_mean_sharpe)
            : finite(metrics.validation_sharpe),
          lockedHoldoutSharpe: independentLockedHoldout
            ? finite(metrics.locked_holdout_mean_sharpe)
            : null,
          lockedHoldoutStressSharpe: independentLockedHoldout
            ? finite(metrics.locked_holdout_stress_mean_sharpe)
            : null,
          selectionValidationTrades: independentLockedHoldout
            ? finite(metrics.selection_validation_number_of_trades)
            : finite(metrics.validation_number_of_trades),
          lockedHoldoutTrades: independentLockedHoldout
            ? finite(metrics.locked_holdout_number_of_trades)
            : null,
          selectionValidationDrawdown: independentLockedHoldout
            ? finite(metrics.selection_validation_max_drawdown)
            : finite(metrics.validation_max_drawdown),
          lockedHoldoutDrawdown: independentLockedHoldout
            ? finite(metrics.locked_holdout_max_drawdown)
            : null
        },
        metadata: {
          evidenceGeneration: independentLockedHoldout
            ? 'selection_validation_plus_independent_locked_holdout_v2'
            : 'legacy_validation_without_independent_locked_holdout',
          legacyEvidence,
          independentLockedHoldout
        }
      }];
    })
    .sort((left, right) => left.label.localeCompare(right.label));
}

export function buildRlDecisionPoints(analytics: UnifiedMarketAnalytics | null): AnalyticsChartPoint[] {
  return (analytics?.decisions ?? []).flatMap((decision, index) => {
    const timestamp = validClock(decision.timestamp);
    if (!timestamp || !decision.rl) return [];
    const feedback = decision.rl.shadowFeedback;
    const symbol = decision.symbol ?? 'market';
    const policyVersion = decision.rl.policyVersion ?? `policy-unavailable-${index}`;
    return [{
      key: `${timestamp}:${symbol}:${index}`,
      continuityKey: `${symbol}:${policyVersion}`,
      label: clockLabel(timestamp),
      title: `${symbol} | ${decision.rl.policyVersion ?? 'policy unavailable'} | ${decision.rl.action ?? 'abstain'}`,
      values: {
        requestedWeight: finite(decision.rl.requestedWeight),
        effectiveWeight: finite(decision.rl.effectiveWeight),
        meanAdvantage: finite(feedback?.meanAdvantage),
        positiveAdvantageRate: finite(feedback?.positiveAdvantageRate),
        cumulativeReward: finite(feedback?.cumulativePolicyReward),
        feedbackSamples: finite(feedback?.samples)
      }
    }];
  });
}

export function buildDecisionEconomicsPoints(analytics: UnifiedMarketAnalytics | null): AnalyticsChartPoint[] {
  return (analytics?.decisions ?? []).flatMap((decision, index) => {
    const timestamp = validClock(decision.timestamp);
    if (!timestamp) return [];
    const confidence = finite(decision.confidence);
    const directionalMass = finite(decision.directionalMass);
    const conditionalConfidence = finite(decision.conditionalConfidence);
    const edgeR = finite(decision.edgeR);
    const executionCostR = finite(decision.executionCostR);
    if (
      confidence === null
      && directionalMass === null
      && conditionalConfidence === null
      && edgeR === null
      && executionCostR === null
    ) return [];
    const symbol = decision.symbol || 'market';
    return [{
      key: `${timestamp}:${symbol}:economics:${index}`,
      continuityKey: symbol,
      label: clockLabel(timestamp),
      title: `${symbol} | ${timestamp}`,
      values: { confidence, directionalMass, conditionalConfidence, edgeR, executionCostR }
    }];
  });
}

export function analyticsSeriesSegments(
  points: AnalyticsChartPoint[],
  key: string
): Array<Array<{ index: number; value: number }>> {
  const output: Array<Array<{ index: number; value: number }>> = [];
  const active = new Map<string, Array<{ index: number; value: number }>>();
  const flush = (continuityKey: string): void => {
    const segment = active.get(continuityKey);
    if (segment?.length) output.push(segment);
    active.delete(continuityKey);
  };
  points.forEach((point, index) => {
    const continuityKey = point.continuityKey ?? '__default__';
    const value = finite(point.values[key]);
    if (value === null) {
      flush(continuityKey);
      return;
    }
    const segment = active.get(continuityKey) ?? [];
    segment.push({ index, value });
    active.set(continuityKey, segment);
  });
  for (const continuityKey of [...active.keys()]) flush(continuityKey);
  return output;
}

export function buildOpportunityFunnel(analytics: UnifiedMarketAnalytics | null): FunnelStep[] {
  const decisions = analytics?.decisions ?? [];
  const coreModelReasons = new Set([
    'CANDIDATE_DIRECTIONAL_MASS_BELOW_THRESHOLD',
    'CANDIDATE_CONDITIONAL_CONFIDENCE_BELOW_THRESHOLD',
    'CANDIDATE_DIRECTIONAL_MARGIN_BELOW_THRESHOLD',
    'CANDIDATE_DEMO_DIRECTION_PROBABILITY_BELOW_THRESHOLD',
    'CANDIDATE_DEMO_NET_EXPECTED_EDGE_BELOW_THRESHOLD'
  ]);
  const positiveEdge = decisions.filter((item) => (finite(item.edgeR) ?? Number.NEGATIVE_INFINITY) > 0).length;
  const modelReady = decisions.filter((item) => !(item.reasons ?? []).some((reason) => coreModelReasons.has(reason))).length;
  const tradeAction = decisions.filter((item) => item.action === 'buy' || item.action === 'sell').length;
  const executed = decisions.filter((item) => item.executionEligible === true).length;
  return [
    { key: 'observed', label: 'تصمیم‌های بررسی‌شده', count: decisions.length },
    { key: 'positive_edge', label: 'Edge مثبت', count: positiveEdge },
    { key: 'model_ready', label: 'عبور از گیت مدل', count: modelReady },
    { key: 'trade_action', label: 'Buy / Sell', count: tradeAction },
    { key: 'executed', label: 'مجاز برای اجرا', count: executed }
  ];
}

export function buildTopBlockers(analytics: UnifiedMarketAnalytics | null, limit = 8): BlockerCount[] {
  return (analytics?.blockerCounts ?? [])
    .flatMap((item) => {
      const reason = typeof item.reason === 'string' ? item.reason : '';
      const count = finite(item.count);
      return reason && count !== null && count > 0 ? [{ reason, count }] : [];
    })
    .sort((left, right) => right.count - left.count || left.reason.localeCompare(right.reason))
    .slice(0, Math.max(1, limit));
}

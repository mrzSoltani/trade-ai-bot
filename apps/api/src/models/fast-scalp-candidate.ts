export type FastScalpCandidate = Record<string, any>;

export type FastScalpCandidatePolicy = {
  maxDrawdown: number;
  minimumTestTrades: number;
  minimumDirectionalHitRate: number;
};

const finite = (value: unknown, fallback: number): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;

const metricsFor = (candidate: FastScalpCandidate): Record<string, unknown> => ({
  ...(candidate.validationMetrics && typeof candidate.validationMetrics === 'object' ? candidate.validationMetrics : {}),
  ...(candidate.backtestMetrics && typeof candidate.backtestMetrics === 'object' ? candidate.backtestMetrics : {})
});

function worstCostAwareReturn(metrics: Record<string, unknown>): number {
  const values = [
    finite(metrics.validation_net_return_proxy, Number.NEGATIVE_INFINITY),
    finite(metrics.test_net_return_proxy, Number.NEGATIVE_INFINITY)
  ];
  if (finite(metrics.stress_test_available, 0) > 0) {
    values.push(finite(metrics.stress_test_net_return_proxy, Number.NEGATIVE_INFINITY));
  }
  return Math.min(...values);
}

/**
 * Selects a bounded research candidate. A rejected candidate can never be
 * promoted here; the caller receives the original `rejected` status and must
 * still enforce the separate demo-only execution gates.
 */
export function selectFastScalpDemoCandidate(
  candidates: FastScalpCandidate[],
  policy: FastScalpCandidatePolicy
): FastScalpCandidate | null {
  const eligible = candidates.filter((candidate) => {
    if (candidate.status !== 'rejected') return false;
    if (!candidate.modelVersion || !candidate.artifactPath) return false;
    if (!Array.isArray(candidate.featureSet) || candidate.featureSet.length === 0) return false;
    const metrics = metricsFor(candidate);
    const validationDrawdown = Math.abs(finite(metrics.validation_max_drawdown_proxy, Number.POSITIVE_INFINITY));
    const testDrawdown = Math.abs(finite(metrics.test_max_drawdown_proxy, Number.POSITIVE_INFINITY));
    const testTrades = finite(metrics.test_active_trade_count, 0);
    const hitRate = finite(metrics.test_directional_hit_rate, 0);
    const worstReturn = worstCostAwareReturn(metrics);
    return validationDrawdown <= policy.maxDrawdown
      && testDrawdown <= policy.maxDrawdown
      && testTrades >= policy.minimumTestTrades
      && hitRate >= policy.minimumDirectionalHitRate
      // A rejected candidate is useful for diagnostics, never as an
      // execution fallback.  Exploration must still have positive net
      // return in every available holdout/stress slice.
      && Number.isFinite(worstReturn)
      && worstReturn > 0;
  });

  return eligible.sort((left, right) => {
    const leftMetrics = metricsFor(left);
    const rightMetrics = metricsFor(right);
    const returnDifference = worstCostAwareReturn(rightMetrics) - worstCostAwareReturn(leftMetrics);
    if (returnDifference !== 0) return returnDifference;
    const hitRateDifference = finite(rightMetrics.test_directional_hit_rate, 0) - finite(leftMetrics.test_directional_hit_rate, 0);
    if (hitRateDifference !== 0) return hitRateDifference;
    return new Date(right.createdAt ?? 0).getTime() - new Date(left.createdAt ?? 0).getTime();
  })[0] ?? null;
}

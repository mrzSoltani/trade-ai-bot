import 'server-only';

import type {
  ModelRecent,
  RlPolicy,
  UnifiedRlShadowFeedback,
  UnifiedRlShadowOverview
} from './api';
import { dashboardInternalApiGet } from './server-control';

const validSymbol = (value: unknown): string | null => {
  if (typeof value !== 'string') return null;
  const symbol = value.trim().toUpperCase();
  return symbol && symbol.length <= 24 && /^[A-Z0-9._-]+$/.test(symbol) ? symbol : null;
};

function policySymbol(policy: RlPolicy): string | null {
  const configured = validSymbol(policy.trainingConfig?.symbol);
  if (configured) return configured;
  const match = /^rl-(?:ppo|dqn)-([A-Z0-9._-]+)-M1-/i.exec(policy.policyVersion);
  return validSymbol(match?.[1]);
}

function latestM1Policies(recent: ModelRecent | null): Array<{ symbol: string; policyVersion: string }> {
  const selected = new Map<string, string>();
  for (const policy of recent?.rlPolicies ?? []) {
    const timeframe = typeof policy.trainingConfig?.timeframe === 'string'
      ? policy.trainingConfig.timeframe.toUpperCase()
      : /-M1-/i.test(policy.policyVersion) ? 'M1' : '';
    const symbol = policySymbol(policy);
    if (timeframe !== 'M1' || !symbol || selected.has(symbol)) continue;
    if (!policy.policyVersion || policy.policyVersion.length > 240) continue;
    selected.set(symbol, policy.policyVersion);
  }
  return [...selected.entries()].map(([symbol, policyVersion]) => ({ symbol, policyVersion }));
}

async function loadFeedback(
  item: { symbol: string; policyVersion: string }
): Promise<UnifiedRlShadowFeedback | null> {
  const query = new URLSearchParams({
    symbol: item.symbol,
    policyVersion: item.policyVersion,
    limit: '240'
  });
  return dashboardInternalApiGet<UnifiedRlShadowFeedback>(`/models/rl/shadow-feedback?${query.toString()}`);
}

/**
 * Fetches independent matured RL rewards in small batches. This deliberately
 * runs after the normal overview reads so the four aggregation queries cannot
 * starve health and execution status during a dashboard refresh.
 */
export async function getUnifiedRlShadowOverview(
  recent: ModelRecent | null
): Promise<UnifiedRlShadowOverview | null> {
  if (recent === null) return null;
  const policies = latestM1Policies(recent);
  const feedback: UnifiedRlShadowFeedback[] = [];
  for (let index = 0; index < policies.length; index += 2) {
    const batch = await Promise.all(policies.slice(index, index + 2).map(loadFeedback));
    feedback.push(...batch.filter((item): item is UnifiedRlShadowFeedback => item !== null));
  }
  return {
    generatedAt: new Date().toISOString(),
    requestedPolicies: policies.length,
    availablePolicies: feedback.length,
    feedback
  };
}


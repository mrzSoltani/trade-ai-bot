export const MOMENTUM_THESIS_EXIT_SHADOW_CONTRACT_VERSION =
  'momentum-thesis-exit-shadow-v2' as const;

export type MomentumThesisExitSummary = {
  rowsEvaluated: number;
  distinctPositions: number;
  independentDays: number;
  evidenceAvailableRows: number;
  actionCounts: { hold: number; tighten: number; close: number };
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

export type MomentumThesisExitShadowReport = {
  ready: boolean;
  contractVersion: typeof MOMENTUM_THESIS_EXIT_SHADOW_CONTRACT_VERSION;
  generatedAt?: string;
  overall: MomentumThesisExitSummary;
  bySymbol: Record<string, MomentumThesisExitSummary>;
  live: Array<{
    positionId: string;
    symbol: string;
    direction: 'buy' | 'sell';
    openedAt: string;
    currentR: number;
    maxFavorableR: number;
    givebackR: number;
    observedAt: string | null;
    decision: Record<string, unknown> | null;
  }>;
  researchOnly: true;
  executionAllowed: false;
  automaticActivationAllowed: false;
  reasons: string[];
};

type ApiEnvelope = {
  success?: boolean;
  data?: unknown;
  error?: string | null;
};

const apiBase = (): string =>
  (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const internalSecret = (): string =>
  process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const integer = (value: unknown): number | null =>
  typeof value === 'number' && Number.isInteger(value) && value >= 0
    ? value
    : null;
const rate = (value: unknown): number | null | undefined => {
  if (value === null) return null;
  return typeof value === 'number' && Number.isFinite(value)
    && value >= 0 && value <= 1
    ? value
    : undefined;
};
const optionalFinite = (value: unknown): number | null | undefined => {
  if (value === null) return null;
  return typeof value === 'number' && Number.isFinite(value)
    ? value
    : undefined;
};

function parseSummary(value: unknown): MomentumThesisExitSummary | null {
  if (!value || typeof value !== 'object') return null;
  const row = value as Record<string, unknown>;
  const counts = row.actionCounts && typeof row.actionCounts === 'object'
    ? row.actionCounts as Record<string, unknown>
    : null;
  const rowsEvaluated = integer(row.rowsEvaluated);
  const distinctPositions = integer(row.distinctPositions);
  const independentDays = integer(row.independentDays);
  const evidenceAvailableRows = integer(row.evidenceAvailableRows);
  const hold = integer(counts?.hold);
  const tighten = integer(counts?.tighten);
  const close = integer(counts?.close);
  const firstCloseRecommendations = integer(row.firstCloseRecommendations);
  const firstCloseIndependentDays = integer(row.firstCloseIndependentDays);
  const beneficial = integer(row.beneficialCloseRecommendations);
  const harmful = integer(row.harmfulCloseRecommendations);
  const neutral = integer(row.neutralCloseRecommendations);
  const precision = rate(row.recommendationPrecision);
  const harmfulRate = rate(row.harmfulRecommendationRate);
  const meanAdvantage = optionalFinite(row.meanExitAdvantageR);
  const lower95 = optionalFinite(row.meanExitAdvantageRLower95);
  if (
    rowsEvaluated === null
    || distinctPositions === null
    || independentDays === null
    || evidenceAvailableRows === null
    || hold === null
    || tighten === null
    || close === null
    || firstCloseRecommendations === null
    || firstCloseIndependentDays === null
    || beneficial === null
    || harmful === null
    || neutral === null
    || precision === undefined
    || harmfulRate === undefined
    || meanAdvantage === undefined
    || lower95 === undefined
    || hold + tighten + close !== rowsEvaluated
    || evidenceAvailableRows > rowsEvaluated
    || firstCloseRecommendations > distinctPositions
    || firstCloseIndependentDays > independentDays
    || beneficial + harmful + neutral !== firstCloseRecommendations
    || row.researchOnly !== true
    || row.executionAllowed !== false
    || row.automaticActivationAllowed !== false
    || typeof row.researchGatePassed !== 'boolean'
    || !Array.isArray(row.researchGateReasons)
    || !row.researchGateReasons.every((reason) => typeof reason === 'string')
  ) return null;
  return {
    rowsEvaluated,
    distinctPositions,
    independentDays,
    evidenceAvailableRows,
    actionCounts: { hold, tighten, close },
    firstCloseRecommendations,
    firstCloseIndependentDays,
    beneficialCloseRecommendations: beneficial,
    harmfulCloseRecommendations: harmful,
    neutralCloseRecommendations: neutral,
    recommendationPrecision: precision,
    harmfulRecommendationRate: harmfulRate,
    meanExitAdvantageR: meanAdvantage,
    meanExitAdvantageRLower95: lower95,
    researchGatePassed: row.researchGatePassed,
    researchGateReasons: row.researchGateReasons as string[],
    researchOnly: true,
    executionAllowed: false,
    automaticActivationAllowed: false
  };
}

export function parseMomentumThesisExitShadowReport(
  value: unknown
): MomentumThesisExitShadowReport {
  if (!value || typeof value !== 'object') {
    throw new Error('MOMENTUM_THESIS_EXIT_SHADOW_REPORT_INVALID');
  }
  const row = value as Record<string, unknown>;
  const overall = parseSummary(row.overall);
  const bySymbolRaw = row.bySymbol && typeof row.bySymbol === 'object'
    ? row.bySymbol as Record<string, unknown>
    : null;
  if (
    row.contractVersion !== MOMENTUM_THESIS_EXIT_SHADOW_CONTRACT_VERSION
    || row.researchOnly !== true
    || row.executionAllowed !== false
    || row.automaticActivationAllowed !== false
    || typeof row.ready !== 'boolean'
    || !overall
    || !bySymbolRaw
    || !Array.isArray(row.live)
    || !Array.isArray(row.reasons)
  ) throw new Error('MOMENTUM_THESIS_EXIT_SHADOW_REPORT_INVALID');
  const bySymbol: Record<string, MomentumThesisExitSummary> = {};
  for (const [symbol, summaryValue] of Object.entries(bySymbolRaw)) {
    if (!/^[A-Z0-9._-]{1,24}$/.test(symbol)) {
      throw new Error('MOMENTUM_THESIS_EXIT_SHADOW_SYMBOL_INVALID');
    }
    const summary = parseSummary(summaryValue);
    if (!summary) throw new Error('MOMENTUM_THESIS_EXIT_SHADOW_SUMMARY_INVALID');
    bySymbol[symbol] = summary;
  }
  const live = row.live.flatMap((value): MomentumThesisExitShadowReport['live'] => {
    if (!value || typeof value !== 'object') return [];
    const item = value as Record<string, unknown>;
    if (
      typeof item.positionId !== 'string'
      || typeof item.symbol !== 'string'
      || (item.direction !== 'buy' && item.direction !== 'sell')
      || typeof item.openedAt !== 'string'
      || !Number.isFinite(new Date(item.openedAt).getTime())
      || typeof item.currentR !== 'number' || !Number.isFinite(item.currentR)
      || typeof item.maxFavorableR !== 'number' || !Number.isFinite(item.maxFavorableR)
      || typeof item.givebackR !== 'number' || !Number.isFinite(item.givebackR)
      || (item.observedAt !== null && typeof item.observedAt !== 'string')
      || (item.decision !== null && (typeof item.decision !== 'object' || Array.isArray(item.decision)))
    ) return [];
    return [{
      positionId: item.positionId,
      symbol: item.symbol,
      direction: item.direction,
      openedAt: item.openedAt,
      currentR: item.currentR,
      maxFavorableR: item.maxFavorableR,
      givebackR: item.givebackR,
      observedAt: item.observedAt as string | null,
      decision: item.decision as Record<string, unknown> | null
    }];
  });
  return {
    ready: row.ready,
    contractVersion: MOMENTUM_THESIS_EXIT_SHADOW_CONTRACT_VERSION,
    ...(typeof row.generatedAt === 'string' ? { generatedAt: row.generatedAt } : {}),
    overall,
    bySymbol,
    live,
    researchOnly: true,
    executionAllowed: false,
    automaticActivationAllowed: false,
    reasons: row.reasons.filter((reason): reason is string => typeof reason === 'string')
  };
}

export async function fetchMomentumThesisExitShadowReport(
  limit = 50_000
): Promise<MomentumThesisExitShadowReport> {
  const boundedLimit = Math.max(1_000, Math.min(100_000, Math.trunc(limit)));
  const response = await fetch(
    `${apiBase()}/v1/paper/exit-learning/momentum-thesis-shadow?limit=${boundedLimit}`,
    {
      headers: { 'x-internal-secret': internalSecret() },
      signal: AbortSignal.timeout(120_000)
    }
  );
  const envelope = await response.json().catch(() => null) as ApiEnvelope | null;
  if (!response.ok || envelope?.success !== true || envelope.data === undefined) {
    throw new Error(envelope?.error ?? `MOMENTUM_THESIS_EXIT_SHADOW_HTTP_${response.status}`);
  }
  return parseMomentumThesisExitShadowReport(envelope.data);
}

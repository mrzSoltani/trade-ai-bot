export type ResearchReadinessCounts = {
  candles: number;
  technicalFeatures: number;
  datasetManifests: number;
  brokerMetadataVersions: number;
  newsClusters: number;
  newsReactions: number;
};

export type ResearchReadinessThresholds = {
  minimumCandles: number;
  minimumTechnicalFeatures: number;
  minimumDatasetManifests: number;
  minimumBrokerMetadataVersions: number;
  minimumNewsClusters: number;
  minimumNewsReactions: number;
};

export type ResearchFreshnessThresholds = {
  maximumM1AgeSeconds: number;
  maximumTickAgeSeconds: number;
  maximumTickBehindM1Seconds: number;
};

export type MarketFreshnessObservation = {
  symbol: string;
  latestM1CandleAt: Date | string | null;
  latestTickAt: Date | string | null;
};

export type MarketFreshnessBySymbol = {
  latestM1CandleAt: string | null;
  latestM1AvailableAt: string | null;
  latestTickAt: string | null;
  m1AgeSeconds: number | null;
  tickAgeSeconds: number | null;
  tickBehindLatestM1Seconds: number | null;
  m1Fresh: boolean;
  tickFresh: boolean;
  tickM1GapWithinSlo: boolean;
  ready: boolean;
  reasons: string[];
};

export type MarketFreshnessResult = {
  marketFreshnessReady: boolean;
  marketFreshnessState: 'ready' | 'degraded' | 'missing';
  marketFreshnessReasons: string[];
  marketFreshnessBySymbol: Record<string, MarketFreshnessBySymbol>;
  freshnessThresholds: ResearchFreshnessThresholds;
};

const positiveInteger = (value: string | undefined, fallback: number): number => {
  const parsed = Number.parseInt(value ?? '', 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
};

export function researchReadinessThresholds(
  environment: NodeJS.ProcessEnv = process.env
): ResearchReadinessThresholds {
  return {
    minimumCandles: positiveInteger(environment.RESEARCH_MIN_MARKET_CANDLES, 20_000),
    minimumTechnicalFeatures: positiveInteger(environment.RESEARCH_MIN_TECHNICAL_FEATURES, 10_000),
    minimumDatasetManifests: positiveInteger(environment.RESEARCH_MIN_DATASET_MANIFESTS, 1),
    minimumBrokerMetadataVersions: positiveInteger(environment.RESEARCH_MIN_BROKER_METADATA_VERSIONS, 1),
    minimumNewsClusters: positiveInteger(environment.RESEARCH_MIN_NEWS_CLUSTERS, 1),
    minimumNewsReactions: positiveInteger(environment.RESEARCH_MIN_NEWS_REACTIONS, 1_000)
  };
}

export function researchFreshnessThresholds(
  environment: NodeJS.ProcessEnv = process.env
): ResearchFreshnessThresholds {
  return {
    maximumM1AgeSeconds: positiveInteger(environment.RESEARCH_MAX_M1_AGE_SECONDS, 180),
    maximumTickAgeSeconds: positiveInteger(environment.RESEARCH_MAX_TICK_AGE_SECONDS, 120),
    maximumTickBehindM1Seconds: positiveInteger(environment.RESEARCH_MAX_TICK_BEHIND_M1_SECONDS, 90)
  };
}

const timestampMilliseconds = (value: Date | string | null): number | null => {
  if (value === null) return null;
  const milliseconds = value instanceof Date ? value.getTime() : new Date(value).getTime();
  return Number.isFinite(milliseconds) ? milliseconds : null;
};

const roundedSeconds = (milliseconds: number): number => Math.round((milliseconds / 1_000) * 1_000) / 1_000;

/**
 * Operational freshness is evaluated per symbol so one healthy feed cannot
 * hide a stalled tick stream on another. `latestM1CandleAt` is the candle-open
 * clock, therefore its freshness age begins when that M1 candle closes.
 */
export function evaluateMarketFreshness(
  observations: MarketFreshnessObservation[],
  thresholds = researchFreshnessThresholds(),
  now = new Date()
): MarketFreshnessResult {
  const nowMs = now.getTime();
  const bySymbol: Record<string, MarketFreshnessBySymbol> = {};
  const allReasons: string[] = [];
  let hasMissing = observations.length === 0;

  for (const observation of observations) {
    const symbol = observation.symbol.trim().toUpperCase();
    if (!symbol) continue;
    const m1Ms = timestampMilliseconds(observation.latestM1CandleAt);
    const tickMs = timestampMilliseconds(observation.latestTickAt);
    const m1AvailableMs = m1Ms === null ? null : m1Ms + 60_000;
    const m1AgeSeconds = m1AvailableMs === null ? null : roundedSeconds(nowMs - m1AvailableMs);
    const tickAgeSeconds = tickMs === null ? null : roundedSeconds(nowMs - tickMs);
    const tickBehindLatestM1Seconds = m1Ms === null || tickMs === null
      ? null
      : roundedSeconds(Math.max(0, m1Ms - tickMs));
    const m1Fresh = m1AgeSeconds !== null
      && m1AgeSeconds >= -60
      && m1AgeSeconds <= thresholds.maximumM1AgeSeconds;
    const tickFresh = tickAgeSeconds !== null
      && tickAgeSeconds >= -60
      && tickAgeSeconds <= thresholds.maximumTickAgeSeconds;
    const tickM1GapWithinSlo = tickBehindLatestM1Seconds !== null
      && tickBehindLatestM1Seconds <= thresholds.maximumTickBehindM1Seconds;
    const reasons: string[] = [];
    if (m1Ms === null) reasons.push('LATEST_M1_MISSING');
    else if (!m1Fresh) reasons.push('LATEST_M1_STALE');
    if (tickMs === null) reasons.push('LATEST_TICK_MISSING');
    else if (!tickFresh) reasons.push('LATEST_TICK_STALE');
    if (m1Ms !== null && tickMs !== null && !tickM1GapWithinSlo) reasons.push('LATEST_TICK_BEHIND_LATEST_M1');
    if (m1Ms === null || tickMs === null) hasMissing = true;
    allReasons.push(...reasons.map((reason) => `${symbol}:${reason}`));
    bySymbol[symbol] = {
      latestM1CandleAt: m1Ms === null ? null : new Date(m1Ms).toISOString(),
      latestM1AvailableAt: m1AvailableMs === null ? null : new Date(m1AvailableMs).toISOString(),
      latestTickAt: tickMs === null ? null : new Date(tickMs).toISOString(),
      m1AgeSeconds,
      tickAgeSeconds,
      tickBehindLatestM1Seconds,
      m1Fresh,
      tickFresh,
      tickM1GapWithinSlo,
      ready: m1Fresh && tickFresh && tickM1GapWithinSlo,
      reasons
    };
  }

  const marketFreshnessReady = observations.length > 0
    && Object.keys(bySymbol).length === observations.length
    && Object.values(bySymbol).every((value) => value.ready);
  return {
    marketFreshnessReady,
    marketFreshnessState: marketFreshnessReady ? 'ready' : hasMissing ? 'missing' : 'degraded',
    marketFreshnessReasons: [...new Set(allReasons)],
    marketFreshnessBySymbol: bySymbol,
    freshnessThresholds: thresholds
  };
}

/**
 * Data-contract readiness is deliberately separate from model approval.
 * Enough causal observations means training may run; it never means a trained
 * model passed walk-forward, cost, stress, or deployment gates.
 */
export function evaluateResearchReadiness(
  counts: ResearchReadinessCounts,
  thresholds = researchReadinessThresholds(),
  freshness?: MarketFreshnessResult
): {
  historicalMarketDatasetReady: boolean;
  historicalUnifiedTrainingDataReady: boolean;
  marketDatasetReady: boolean;
  unifiedTrainingDataReady: boolean;
  newsContextReady: boolean;
  newsReactionDatasetReady: boolean;
  datasetReady: boolean;
  thresholds: ResearchReadinessThresholds;
  marketFreshnessReady: boolean | null;
  marketFreshnessState: MarketFreshnessResult['marketFreshnessState'] | 'not_evaluated';
} {
  const historicalMarketDatasetReady = counts.candles >= thresholds.minimumCandles
    && counts.technicalFeatures >= thresholds.minimumTechnicalFeatures
    && counts.brokerMetadataVersions >= thresholds.minimumBrokerMetadataVersions;
  const historicalUnifiedTrainingDataReady = historicalMarketDatasetReady
    && counts.datasetManifests >= thresholds.minimumDatasetManifests;
  const freshnessReady = freshness?.marketFreshnessReady ?? true;
  const marketDatasetReady = historicalMarketDatasetReady && freshnessReady;
  const unifiedTrainingDataReady = historicalUnifiedTrainingDataReady && freshnessReady;
  const newsContextReady = counts.newsClusters >= thresholds.minimumNewsClusters;
  const newsReactionDatasetReady = counts.newsReactions >= thresholds.minimumNewsReactions;

  return {
    historicalMarketDatasetReady,
    historicalUnifiedTrainingDataReady,
    marketDatasetReady,
    unifiedTrainingDataReady,
    newsContextReady,
    newsReactionDatasetReady,
    // Compatibility field for clients that only know `datasetReady`. It now
    // describes the unified market data contract, not the optional news corpus.
    datasetReady: unifiedTrainingDataReady,
    thresholds,
    marketFreshnessReady: freshness?.marketFreshnessReady ?? null,
    marketFreshnessState: freshness?.marketFreshnessState ?? 'not_evaluated'
  };
}

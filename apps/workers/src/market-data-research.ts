import { BROKER_METADATA_VERSION, MARKET_SYMBOLS, normalizeMt5Candles, normalizeMt5Ticks, syncMt5BrokerMetadata } from './mt5-market-data';

export type MarketResearchResult = {
  source: string;
  symbol?: string;
  timeframe?: string;
  fetched: number;
  stored: number;
  features: number;
  errors: string[];
  pages?: number;
  persistedCursor?: string | null;
  catchupFrom?: string;
  catchupThrough?: string | null;
  catchupPending?: boolean;
};

type ApiEnvelope = { success?: boolean; data?: Record<string, unknown>; error?: string | null };

export type TickCatchupInput = {
  symbol: string;
  apiBase: string;
  engineBase: string;
  internalSecret: string;
  requestTimeout: number;
  lookbackSeconds: number;
  tickLimit: number;
  maxPages: number;
  overlapMilliseconds: number;
  nowMs?: number;
  fetcher?: typeof fetch;
};

export type CurrentTickSyncInput = {
  symbol: string;
  apiBase: string;
  engineBase: string;
  internalSecret: string;
  requestTimeout: number;
  nowMs?: number;
  maximumAgeSeconds?: number;
  fetcher?: typeof fetch;
};

const truthy = (name: string, fallback = false): boolean => (process.env[name] ?? String(fallback)).toLowerCase() === 'true';
const list = (name: string, fallback: string[]): string[] => (process.env[name] ?? fallback.join(',')).split(',').map((value) => value.trim().toUpperCase()).filter(Boolean);
const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const engineBase = (): string => (process.env.TRADING_ENGINE_URL ?? 'http://localhost:5002').replace(/\/$/, '');
const internalSecret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const count = (value: unknown): number => typeof value === 'number' && Number.isFinite(value) ? value : 0;

const timeframeMilliseconds: Record<string, number> = {
  M1: 60_000,
  M5: 5 * 60_000,
  M15: 15 * 60_000,
  H1: 60 * 60_000,
  H4: 4 * 60 * 60_000,
  D1: 24 * 60 * 60_000
};
const lastCandleBoundaryByStream = new Map<string, number>();

export function marketTimeframeBoundaryMs(
  timeframe: string,
  nowMs: number
): number {
  const cadence = timeframeMilliseconds[timeframe.toUpperCase()];
  if (!cadence || !Number.isFinite(nowMs)) return Number.NaN;
  return Math.floor(nowMs / cadence) * cadence;
}

export function isMarketTimeframeSyncDue(
  timeframe: string,
  nowMs: number,
  lastCompletedBoundaryMs: number | null
): boolean {
  const boundary = marketTimeframeBoundaryMs(timeframe, nowMs);
  if (!Number.isFinite(boundary)) return false;
  return lastCompletedBoundaryMs === null
    || !Number.isFinite(lastCompletedBoundaryMs)
    || lastCompletedBoundaryMs < boundary;
}

const validTimestamp = (value: unknown): string | null => {
  if (typeof value !== 'string') return null;
  const milliseconds = new Date(value).getTime();
  return Number.isFinite(milliseconds) ? new Date(milliseconds).toISOString() : null;
};

/**
 * Resume from durable API state, with a small overlap for ticks sharing a
 * millisecond boundary. The API deduplicates the replay by `tickKey`.
 */
export function tickCatchupStart(
  persistedCursor: string | null,
  nowMs: number,
  lookbackSeconds: number,
  overlapMilliseconds: number
): string {
  const persistedMs = persistedCursor === null ? Number.NaN : new Date(persistedCursor).getTime();
  const fallbackMs = nowMs - Math.max(60, lookbackSeconds) * 1_000;
  const startMs = Number.isFinite(persistedMs)
    ? persistedMs - Math.max(0, overlapMilliseconds)
    : fallbackMs;
  return new Date(Math.min(nowMs, startMs)).toISOString();
}

/**
 * Incrementally drain MT5 tick history. Each successfully ingested page moves
 * the durable cursor because the next cycle reads it back from MongoDB. A
 * bounded page budget keeps one scheduler cycle finite without sacrificing
 * continuity after a long outage.
 */
export async function syncMarketTicksForSymbol(input: TickCatchupInput): Promise<MarketResearchResult> {
  const fetcher = input.fetcher ?? fetch;
  const result: MarketResearchResult = {
    source: 'MT5_TICK_DATA',
    symbol: input.symbol,
    timeframe: 'TICK',
    fetched: 0,
    stored: 0,
    features: 0,
    errors: [],
    pages: 0,
    persistedCursor: null,
    catchupPending: false
  };

  try {
    const cursorResponse = await fetcher(
      `${input.apiBase}/v1/research/market/ticks/cursor?symbol=${encodeURIComponent(input.symbol)}`,
      {
        headers: { 'x-internal-secret': input.internalSecret },
        signal: AbortSignal.timeout(input.requestTimeout)
      }
    );
    const cursorPayload = await cursorResponse.json().catch(() => null) as ApiEnvelope | null;
    if (!cursorResponse.ok || cursorPayload?.success !== true || !cursorPayload.data) {
      throw new Error(cursorPayload?.error ?? `TICK_CURSOR_HTTP_${cursorResponse.status}`);
    }
    const persistedCursor = validTimestamp(cursorPayload.data.latestTickAt);
    result.persistedCursor = persistedCursor;
    let cursor = tickCatchupStart(
      persistedCursor,
      input.nowMs ?? Date.now(),
      input.lookbackSeconds,
      input.overlapMilliseconds
    );
    result.catchupFrom = cursor;

    const pageLimit = Math.max(1, Math.min(50_000, Math.trunc(input.tickLimit)));
    const maxPages = Math.max(1, Math.min(64, Math.trunc(input.maxPages)));
    for (let page = 0; page < maxPages; page += 1) {
      const query = new URLSearchParams({
        symbol: input.symbol,
        from_timestamp: cursor,
        limit: String(pageLimit)
      });
      const sourceResponse = await fetcher(`${input.engineBase}/ticks/history?${query.toString()}`, {
        headers: { 'x-execution-secret': input.internalSecret },
        signal: AbortSignal.timeout(input.requestTimeout)
      });
      if (!sourceResponse.ok) throw new Error(`MT5_TICKS_HTTP_${sourceResponse.status}`);
      const ticks = normalizeMt5Ticks(await sourceResponse.json())
        .sort((left, right) => new Date(left.timestamp).getTime() - new Date(right.timestamp).getTime());
      result.pages = (result.pages ?? 0) + 1;
      result.fetched += ticks.length;
      if (!ticks.length) {
        result.catchupPending = false;
        break;
      }

      const stored = await fetcher(`${input.apiBase}/v1/research/market/ticks`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-internal-secret': input.internalSecret },
        body: JSON.stringify({
          symbol: input.symbol,
          captureMode: 'history',
          brokerMetadataVersion: BROKER_METADATA_VERSION,
          ticks
        }),
        signal: AbortSignal.timeout(input.requestTimeout)
      });
      const payload = await stored.json().catch(() => null) as ApiEnvelope | null;
      if (!stored.ok || payload?.success !== true || !payload.data) {
        throw new Error(payload?.error ?? `TICK_INGEST_HTTP_${stored.status}`);
      }
      result.stored += count(payload.data.ticksInserted);

      const lastTimestamp = ticks.at(-1)?.timestamp ?? null;
      const lastMs = lastTimestamp === null ? Number.NaN : new Date(lastTimestamp).getTime();
      const cursorMs = new Date(cursor).getTime();
      if (!Number.isFinite(lastMs) || lastMs < cursorMs) throw new Error('TICK_CURSOR_STALLED');
      result.catchupThrough = new Date(lastMs).toISOString();
      result.catchupPending = ticks.length >= pageLimit;
      if (!result.catchupPending) break;

      // `copy_ticks_from` is inclusive. Advancing one millisecond prevents a
      // full page from being replayed forever. The persisted-cycle overlap
      // still protects normal same-boundary arrivals between scheduler runs.
      cursor = new Date(lastMs + 1).toISOString();
    }
  } catch (error) {
    result.errors.push(error instanceof Error ? error.message : 'MARKET_TICK_SYNC_ERROR');
  }
  return result;
}

/**
 * Persist one broker-current quote for the decision freshness gate without
 * advancing the durable archival cursor. Historical catch-up continues from
 * its own rows and therefore cannot silently skip an outage window.
 */
export async function syncCurrentMarketTickForSymbol(
  input: CurrentTickSyncInput
): Promise<MarketResearchResult> {
  const fetcher = input.fetcher ?? fetch;
  const result: MarketResearchResult = {
    source: 'MT5_DECISION_TICK',
    symbol: input.symbol,
    timeframe: 'TICK',
    fetched: 0,
    stored: 0,
    features: 0,
    errors: []
  };
  try {
    const source = await fetcher(
      `${input.engineBase}/tick?symbol=${encodeURIComponent(input.symbol)}`,
      {
        headers: { 'x-execution-secret': input.internalSecret },
        signal: AbortSignal.timeout(input.requestTimeout)
      }
    );
    if (!source.ok) throw new Error(`MT5_CURRENT_TICK_HTTP_${source.status}`);
    const payload = await source.json().catch(() => null) as unknown;
    const ticks = normalizeMt5Ticks([payload]);
    if (ticks.length !== 1) throw new Error('MT5_CURRENT_TICK_INVALID');
    const timestampMs = new Date(ticks[0]!.timestamp).getTime();
    const nowMs = input.nowMs ?? Date.now();
    const maximumAgeMs = Math.max(
      30,
      Math.min(600, input.maximumAgeSeconds ?? 180)
    ) * 1_000;
    if (
      !Number.isFinite(timestampMs)
      || timestampMs > nowMs + 5_000
      || nowMs - timestampMs > maximumAgeMs
    ) throw new Error('MT5_CURRENT_TICK_STALE_OR_FUTURE');
    result.fetched = 1;
    const stored = await fetcher(`${input.apiBase}/v1/research/market/ticks`, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'x-internal-secret': input.internalSecret
      },
      body: JSON.stringify({
        symbol: input.symbol,
        captureMode: 'live_snapshot',
        brokerMetadataVersion: BROKER_METADATA_VERSION,
        ticks
      }),
      signal: AbortSignal.timeout(input.requestTimeout)
    });
    const storedPayload = await stored.json().catch(() => null) as ApiEnvelope | null;
    if (!stored.ok || storedPayload?.success !== true || !storedPayload.data) {
      throw new Error(
        storedPayload?.error ?? `CURRENT_TICK_INGEST_HTTP_${stored.status}`
      );
    }
    result.stored = count(storedPayload.data.ticksInserted);
  } catch (error) {
    result.errors.push(
      error instanceof Error ? error.message : 'CURRENT_MARKET_TICK_SYNC_ERROR'
    );
  }
  return result;
}

/**
 * Refresh only the four decision-critical M1 streams.
 *
 * The full research sync also drains tick history and labels news/economic
 * reactions. Those archival jobs are useful, but a Demo entry must not wait
 * behind them or evaluate a candle that is already stale. This bounded lane
 * deliberately reuses the same durable candle ingestion endpoint and feature
 * calculation, while leaving every tick/reaction job to ``syncMarketResearch``.
 */
export async function syncDecisionMarketCandles(): Promise<MarketResearchResult[]> {
  if (!truthy('MARKET_DATA_SYNC_ENABLED', true)) {
    return [{
      source: 'MT5_DECISION_M1',
      timeframe: 'M1',
      fetched: 0,
      stored: 0,
      features: 0,
      errors: ['MARKET_DATA_SYNC_DISABLED']
    }];
  }
  const symbols = list('MARKET_DATA_SYMBOLS', [...MARKET_SYMBOLS])
    .filter((symbol) => MARKET_SYMBOLS.includes(symbol as typeof MARKET_SYMBOLS[number]));
  const requestedBars = Math.max(
    300,
    Math.min(
      1_000,
      Number.parseInt(process.env.MARKET_DATA_DECISION_BARS ?? '300', 10) || 300
    )
  );
  const requestTimeout = Math.max(
    5_000,
    Math.min(
      60_000,
      Number.parseInt(process.env.MARKET_DATA_REQUEST_TIMEOUT_MS ?? '30000', 10) || 30_000
    )
  );
  const syncStartedAt = Date.now();
  const results: MarketResearchResult[] = [];
  for (const symbol of symbols) {
    if (truthy('MARKET_TICK_SYNC_ENABLED', true)) {
      results.push(await syncCurrentMarketTickForSymbol({
        symbol,
        apiBase: apiBase(),
        engineBase: engineBase(),
        internalSecret: internalSecret(),
        requestTimeout,
        nowMs: syncStartedAt,
        maximumAgeSeconds: Number.parseInt(
          process.env.MARKET_DATA_MAX_CURRENT_TICK_AGE_SECONDS ?? '180',
          10
        ) || 180
      }));
    }
    const timeframe = 'M1';
    const streamKey = `${symbol}:${timeframe}`;
    const priorBoundary = lastCandleBoundaryByStream.get(streamKey) ?? null;
    if (!isMarketTimeframeSyncDue(timeframe, syncStartedAt, priorBoundary)) continue;
    const result: MarketResearchResult = {
      source: 'MT5_DECISION_M1',
      symbol,
      timeframe,
      fetched: 0,
      stored: 0,
      features: 0,
      errors: []
    };
    try {
      const sourceResponse = await fetch(
        `${engineBase()}/candles?symbol=${encodeURIComponent(symbol)}&timeframe=M1&limit=${requestedBars}`,
        { signal: AbortSignal.timeout(requestTimeout) }
      );
      if (!sourceResponse.ok) {
        const failure = await sourceResponse.json().catch(() => null) as { detail?: unknown } | null;
        throw new Error(
          `MT5_DECISION_CANDLES_HTTP_${sourceResponse.status}:${String(failure?.detail ?? 'UNKNOWN')}`
        );
      }
      const candles = normalizeMt5Candles(await sourceResponse.json());
      result.fetched = candles.length;
      if (!candles.length) throw new Error('MT5_DECISION_NO_CANDLES');
      const stored = await fetch(`${apiBase()}/v1/research/market/candles`, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'x-internal-secret': internalSecret()
        },
        body: JSON.stringify({
          symbol,
          timeframe,
          brokerMetadataVersion: BROKER_METADATA_VERSION,
          candles
        }),
        signal: AbortSignal.timeout(60_000)
      });
      const payload = await stored.json().catch(() => null) as {
        success?: boolean;
        data?: Record<string, unknown>;
        error?: string;
      } | null;
      if (!stored.ok || !payload?.success || !payload.data) {
        throw new Error(payload?.error ?? `DECISION_MARKET_INGEST_HTTP_${stored.status}`);
      }
      result.stored = count(payload.data.candlesUpserted)
        + count(payload.data.candlesUpdated);
      result.features = count(payload.data.featureRows);
      lastCandleBoundaryByStream.set(
        streamKey,
        marketTimeframeBoundaryMs(timeframe, syncStartedAt)
      );
    } catch (error) {
      result.errors.push(
        error instanceof Error ? error.message : 'DECISION_MARKET_SYNC_ERROR'
      );
    }
    results.push(result);
  }
  return results;
}

export async function syncMarketResearch(): Promise<MarketResearchResult[]> {
  if (!truthy('MARKET_DATA_SYNC_ENABLED', true)) return [{ source: 'MT5_MARKET_DATA', fetched: 0, stored: 0, features: 0, errors: ['MARKET_DATA_SYNC_DISABLED'] }];
  const symbols = list('MARKET_DATA_SYMBOLS', [...MARKET_SYMBOLS]).filter((symbol) => MARKET_SYMBOLS.includes(symbol as typeof MARKET_SYMBOLS[number]));
  const allowedTimeframes = ['M1', 'M5', 'M15', 'H1', 'H4', 'D1'];
  const timeframes = list('MARKET_DATA_TIMEFRAMES', allowedTimeframes).filter((timeframe) => allowedTimeframes.includes(timeframe));
  const requestedBars = Math.max(300, Math.min(5000, Number.parseInt(process.env.MARKET_DATA_HISTORY_BARS ?? '5000', 10) || 5000));
  const requestTimeout = Math.max(5_000, Math.min(120_000, Number.parseInt(process.env.MARKET_DATA_REQUEST_TIMEOUT_MS ?? '30000', 10) || 30_000));
  const syncStartedAt = Date.now();
  const results: MarketResearchResult[] = [];
  const metadata = await syncMt5BrokerMetadata({
    engineBase: engineBase(),
    apiBase: apiBase(),
    internalSecret: internalSecret(),
    timeoutMs: requestTimeout
  });
  results.push({
    source: 'MT5_BROKER_METADATA',
    fetched: symbols.length,
    stored: metadata.inserted,
    features: 0,
    errors: metadata.error ? [metadata.error] : []
  });
  // Refresh every candle stream before draining historical tick backlogs.
  // Tick catch-up can legitimately take minutes after downtime; putting it
  // first left later symbols with stale M1 candles and blocked the guarded
  // Demo lane even though current broker candles were immediately available.
  for (const symbol of symbols) {
    for (const timeframe of timeframes) {
      const streamKey = `${symbol}:${timeframe}`;
      const priorBoundary = lastCandleBoundaryByStream.get(streamKey) ?? null;
      if (!isMarketTimeframeSyncDue(timeframe, syncStartedAt, priorBoundary)) {
        continue;
      }
      const result: MarketResearchResult = { source: 'MT5_MARKET_DATA', symbol, timeframe, fetched: 0, stored: 0, features: 0, errors: [] };
      try {
        const sourceResponse = await fetch(`${engineBase()}/candles?symbol=${encodeURIComponent(symbol)}&timeframe=${encodeURIComponent(timeframe)}&limit=${requestedBars}`, { signal: AbortSignal.timeout(requestTimeout) });
        if (!sourceResponse.ok) {
          const failure = await sourceResponse.json().catch(() => null) as { detail?: unknown } | null;
          throw new Error(`MT5_CANDLES_HTTP_${sourceResponse.status}:${String(failure?.detail ?? 'UNKNOWN')}`);
        }
        const candles = normalizeMt5Candles(await sourceResponse.json());
        result.fetched = candles.length;
        if (!candles.length) { result.errors.push('MT5_NO_CANDLES'); results.push(result); continue; }
        const stored = await fetch(`${apiBase()}/v1/research/market/candles`, { method: 'POST', headers: { 'content-type': 'application/json', 'x-internal-secret': internalSecret() }, body: JSON.stringify({ symbol, timeframe, brokerMetadataVersion: BROKER_METADATA_VERSION, candles }), signal: AbortSignal.timeout(120_000) });
        const payload = await stored.json().catch(() => null) as { success?: boolean; data?: Record<string, unknown>; error?: string } | null;
        if (!stored.ok || !payload?.success || !payload.data) throw new Error(payload?.error ?? `MARKET_INGEST_HTTP_${stored.status}`);
        result.stored = count(payload.data.candlesUpserted) + count(payload.data.candlesUpdated);
        result.features = count(payload.data.featureRows);
        lastCandleBoundaryByStream.set(
          streamKey,
          marketTimeframeBoundaryMs(timeframe, syncStartedAt)
        );
      } catch (error) {
        result.errors.push(error instanceof Error ? error.message : 'MARKET_DATA_SYNC_ERROR');
      }
      results.push(result);
    }
  }
  if (truthy('MARKET_TICK_SYNC_ENABLED', true)) {
    const lookbackSeconds = Math.max(60, Math.min(86_400, Number.parseInt(process.env.MARKET_TICK_LOOKBACK_SECONDS ?? '300', 10) || 300));
    const tickLimit = Math.max(100, Math.min(50_000, Number.parseInt(process.env.MARKET_TICK_SYNC_LIMIT ?? '20000', 10) || 20_000));
    for (const symbol of symbols) {
      const tickResult = await syncMarketTicksForSymbol({
        symbol,
        apiBase: apiBase(),
        engineBase: engineBase(),
        internalSecret: internalSecret(),
        requestTimeout,
        lookbackSeconds,
        tickLimit,
        maxPages: Math.max(1, Math.min(64, Number.parseInt(process.env.MARKET_TICK_CATCHUP_MAX_PAGES ?? '4', 10) || 4)),
        overlapMilliseconds: Math.max(0, Math.min(60_000, Number.parseInt(process.env.MARKET_TICK_CURSOR_OVERLAP_MS ?? '2000', 10) || 2_000))
      });
      results.push(tickResult);
    }
  }
  try {
    const labelLimit = Math.max(50, Math.min(500, Number.parseInt(process.env.NEWS_REACTION_LABEL_LIMIT ?? '200', 10) || 200));
    const response = await fetch(`${apiBase()}/v1/research/news-reactions/label?limit=${labelLimit}`, { method: 'POST', headers: { 'x-internal-secret': internalSecret() }, signal: AbortSignal.timeout(90_000) });
    if (!response.ok) results.push({ source: 'NEWS_REACTION_LABELER', fetched: 0, stored: 0, features: 0, errors: [`LABEL_HTTP_${response.status}`] });
  } catch (error) {
    results.push({ source: 'NEWS_REACTION_LABELER', fetched: 0, stored: 0, features: 0, errors: [error instanceof Error ? error.message : 'LABEL_ERROR'] });
  }
  if (truthy('ECONOMIC_EVENT_REACTION_LABEL_ENABLED', true)) {
    try {
      const limit = Math.max(20, Math.min(500, Number.parseInt(process.env.ECONOMIC_EVENT_REACTION_LABEL_LIMIT ?? '200', 10) || 200));
      const response = await fetch(`${apiBase()}/v1/research/economic-reactions/label?limit=${limit}`, { method: 'POST', headers: { 'x-internal-secret': internalSecret() }, signal: AbortSignal.timeout(120_000) });
      const payload = await response.json().catch(() => null) as { success?: boolean; data?: Record<string, unknown>; error?: string } | null;
      if (!response.ok || !payload?.success) results.push({ source: 'ECONOMIC_EVENT_REACTION_LABELER', fetched: 0, stored: 0, features: 0, errors: [payload?.error ?? `ECONOMIC_REACTION_LABEL_HTTP_${response.status}`] });
      else results.push({ source: 'ECONOMIC_EVENT_REACTION_LABELER', fetched: Number(payload.data?.eventsReviewed ?? 0), stored: Number(payload.data?.labeled ?? 0), features: 0, errors: [] });
    } catch (error) {
      results.push({ source: 'ECONOMIC_EVENT_REACTION_LABELER', fetched: 0, stored: 0, features: 0, errors: [error instanceof Error ? error.message : 'ECONOMIC_REACTION_LABEL_ERROR'] });
    }
  }
  return results;
}

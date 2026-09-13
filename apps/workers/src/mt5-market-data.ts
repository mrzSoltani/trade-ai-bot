export const MARKET_SYMBOLS = ['EURUSD', 'GBPUSD', 'USDJPY', 'XAUUSD', 'DJIUSD'] as const;
export const BROKER_METADATA_VERSION = 'broker-symbol-v1';

export type NormalizedMt5Candle = {
  timestamp: string;
  sourceTimestamp?: string;
  brokerTimestamp?: string;
  brokerTimeOffsetSeconds?: number;
  brokerSymbol?: string;
  open: number;
  high: number;
  low: number;
  close: number;
  tickVolume: number;
  realVolume?: number;
  spread: number;
  qualityFlags: string[];
};

export type NormalizedMt5Tick = {
  timestamp: string;
  sourceTimestamp?: string;
  brokerTimestamp?: string;
  brokerTimeOffsetSeconds?: number;
  brokerSymbol?: string;
  bid: number;
  ask: number;
  last?: number;
  volume?: number;
  volumeReal?: number;
  flags?: number;
};

type ApiEnvelope = { success?: boolean; data?: Record<string, unknown>; error?: string | null };

const finite = (value: unknown): number | undefined => {
  if (value === null || value === undefined || value === '') return undefined;
  const parsed = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(parsed) ? parsed : undefined;
};

const text = (value: unknown): string | undefined => typeof value === 'string' && value.length > 0 ? value : undefined;

export function normalizeMt5Candles(payload: unknown): NormalizedMt5Candle[] {
  if (!Array.isArray(payload)) return [];
  return payload.flatMap((value): NormalizedMt5Candle[] => {
    if (!value || typeof value !== 'object') return [];
    const item = value as Record<string, unknown>;
    const rawTimestamp = item.timestamp;
    const timestamp = typeof rawTimestamp === 'number' ? new Date(rawTimestamp * 1_000) : new Date(String(rawTimestamp));
    const open = finite(item.open); const high = finite(item.high); const low = finite(item.low); const close = finite(item.close);
    const tickVolume = finite(item.tickVolume); const spread = finite(item.spread);
    if (
      !Number.isFinite(timestamp.getTime())
      || open === undefined
      || high === undefined
      || low === undefined
      || close === undefined
      || tickVolume === undefined
      || spread === undefined
      || open <= 0
      || high <= 0
      || low <= 0
      || close <= 0
      || low > Math.min(open, close)
      || high < Math.max(open, close)
      || high < low
      || tickVolume < 0
      || spread < 0
      || (finite(item.realVolume) !== undefined && finite(item.realVolume)! < 0)
    ) return [];
    return [{
      timestamp: timestamp.toISOString(),
      sourceTimestamp: text(item.sourceTimestamp),
      brokerTimestamp: text(item.brokerTimestamp),
      brokerTimeOffsetSeconds: finite(item.brokerTimeOffsetSeconds),
      brokerSymbol: text(item.brokerSymbol),
      open,
      high,
      low,
      close,
      tickVolume,
      realVolume: finite(item.realVolume),
      spread,
      qualityFlags: Array.isArray(item.qualityFlags)
        ? item.qualityFlags.filter((flag): flag is string => typeof flag === 'string').slice(0, 16)
        : []
    }];
  });
}

export function normalizeMt5Ticks(payload: unknown): NormalizedMt5Tick[] {
  if (!Array.isArray(payload)) return [];
  return payload.flatMap((value): NormalizedMt5Tick[] => {
    if (!value || typeof value !== 'object') return [];
    const item = value as Record<string, unknown>;
    const timestamp = new Date(String(item.timestamp ?? ''));
    const bid = finite(item.bid); const ask = finite(item.ask);
    const rawLast = finite(item.last);
    // OTC Forex quote ticks commonly carry MT5's `last=0` sentinel because
    // there is no exchange last-trade price. Bid/ask are the executable quote
    // and must remain ingestible; only a negative last value is malformed.
    const last = rawLast !== undefined && rawLast > 0 ? rawLast : undefined;
    const volume = finite(item.volume);
    const volumeReal = finite(item.volumeReal);
    const flags = finite(item.flags);
    if (
      !Number.isFinite(timestamp.getTime())
      || bid === undefined
      || ask === undefined
      || !(bid > 0)
      || ask < bid
      || (rawLast !== undefined && rawLast < 0)
      || (volume !== undefined && volume < 0)
      || (volumeReal !== undefined && volumeReal < 0)
      || (flags !== undefined && (!Number.isInteger(flags) || flags < 0))
    ) return [];
    return [{
      timestamp: timestamp.toISOString(),
      sourceTimestamp: text(item.sourceTimestamp),
      brokerTimestamp: text(item.brokerTimestamp),
      brokerTimeOffsetSeconds: finite(item.brokerTimeOffsetSeconds),
      brokerSymbol: text(item.brokerSymbol),
      bid,
      ask,
      last,
      volume,
      volumeReal,
      flags
    }];
  });
}

export async function syncMt5BrokerMetadata(input: {
  engineBase: string;
  apiBase: string;
  internalSecret: string;
  timeoutMs: number;
}): Promise<{ inserted: number; matched: number; error?: string }> {
  try {
    const source = await fetch(`${input.engineBase.replace(/\/$/, '')}/symbols`, {
      signal: AbortSignal.timeout(input.timeoutMs)
    });
    if (!source.ok) throw new Error(`MT5_SYMBOLS_HTTP_${source.status}`);
    const raw = await source.json() as unknown;
    if (!Array.isArray(raw)) throw new Error('MT5_SYMBOLS_PAYLOAD_INVALID');
    const requiredNumbers = [
      'digits', 'point', 'tickSize', 'tickValue', 'contractSize', 'volumeMin',
      'volumeMax', 'volumeStep', 'stopsLevel', 'freezeLevel', 'tradeMode',
      'fillingMode', 'brokerTimeOffsetSeconds'
    ] as const;
    const symbols = raw.flatMap((value): Record<string, unknown>[] => {
      if (!value || typeof value !== 'object') return [];
      const item = value as Record<string, unknown>;
      if (
        typeof item.symbol !== 'string'
        || !MARKET_SYMBOLS.includes(item.symbol as typeof MARKET_SYMBOLS[number])
        || typeof item.brokerSymbol !== 'string'
        || typeof item.accountServer !== 'string'
        || typeof item.observedAt !== 'string'
        || requiredNumbers.some((field) => finite(item[field]) === undefined)
      ) return [];
      return [{
        symbol: item.symbol,
        brokerSymbol: item.brokerSymbol,
        accountServer: item.accountServer,
        observedAt: item.observedAt,
        ...Object.fromEntries(requiredNumbers.map((field) => [field, finite(item[field])])),
        tickValueProfit: finite(item.tickValueProfit),
        tickValueLoss: finite(item.tickValueLoss),
        currencyBase: text(item.currencyBase),
        currencyProfit: text(item.currencyProfit),
        currencyMargin: text(item.currencyMargin),
        swapLong: finite(item.swapLong),
        swapShort: finite(item.swapShort),
        swapMode: finite(item.swapMode)
      }];
    });
    if (!symbols.length) throw new Error('BROKER_METADATA_FIELDS_MISSING');
    const stored = await fetch(`${input.apiBase.replace(/\/$/, '')}/v1/research/market/broker-symbols`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-internal-secret': input.internalSecret },
      body: JSON.stringify({ metadataVersion: BROKER_METADATA_VERSION, symbols }),
      signal: AbortSignal.timeout(input.timeoutMs)
    });
    const payload = await stored.json().catch(() => null) as ApiEnvelope | null;
    if (!stored.ok || payload?.success !== true || !payload.data) {
      throw new Error(payload?.error ?? `BROKER_METADATA_API_HTTP_${stored.status}`);
    }
    const inserted = finite(payload.data.metadataInserted) ?? 0;
    const matched = finite(payload.data.metadataMatched) ?? 0;
    return { inserted, matched };
  } catch (error) {
    return {
      inserted: 0,
      matched: 0,
      error: error instanceof Error ? error.message : 'BROKER_METADATA_SYNC_ERROR'
    };
  }
}

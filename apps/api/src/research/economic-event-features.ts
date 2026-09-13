export type EconomicEventLike = {
  source?: unknown;
  currency?: unknown;
  scheduledAt?: unknown;
  impactLevel?: unknown;
  actual?: unknown;
  forecast?: unknown;
  previous?: unknown;
};

export const FOREX_FACTORY_FEATURE_NAMES = [
  'ff_upcoming_high_15m',
  'ff_upcoming_high_60m',
  'ff_upcoming_medium_60m',
  'ff_upcoming_event_count_4h_norm',
  'ff_next_high_imminence_4h',
  'ff_post_high_15m',
  'ff_post_high_60m',
  'ff_released_event_count_4h_norm',
  'ff_latest_surprise_directional',
  'ff_latest_surprise_magnitude',
  'ff_latest_forecast_revision_directional'
] as const;

export type ForexFactoryFeatureContext = {
  features: number[];
  blackout: boolean;
  relevantEventCount: number;
  nextHighMinutes: number | null;
  latestReleasedAt: string | null;
};

const symbolCurrencies: Record<string, Array<{ currency: string; sign: number }>> = {
  EURUSD: [{ currency: 'EUR', sign: 1 }, { currency: 'USD', sign: -1 }],
  GBPUSD: [{ currency: 'GBP', sign: 1 }, { currency: 'USD', sign: -1 }],
  USDJPY: [{ currency: 'USD', sign: 1 }, { currency: 'JPY', sign: -1 }],
  XAUUSD: [{ currency: 'USD', sign: -1 }],
  // US releases matter for the index, but their price direction is regime
  // dependent. A zero orientation preserves surprise magnitude/blackouts
  // without hard-coding "good USD news = bullish stocks".
  DJIUSD: [{ currency: 'USD', sign: 0 }]
};

const clip = (value: number, minimum: number, maximum: number): number =>
  Math.max(minimum, Math.min(maximum, value));

const timestamp = (value: unknown): number => {
  const date = value instanceof Date ? value : new Date(String(value ?? ''));
  const time = date.getTime();
  return Number.isFinite(time) ? time : Number.NaN;
};

export function parseEconomicNumber(value: unknown): number | null {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value !== 'string') return null;
  let normalized = value.trim().replace(/,/g, '');
  if (!normalized || /^(?:n\/?a|na|none|null|--|-)$/i.test(normalized)) return null;
  const negative = /^\(.*\)$/.test(normalized);
  normalized = normalized.replace(/[()]/g, '').replace(/[\s%]/g, '');
  const suffix = normalized.match(/([KMBT])$/i)?.[1]?.toUpperCase();
  if (suffix) normalized = normalized.slice(0, -1);
  normalized = normalized.replace(/^[<>~=]+/, '');
  const numeric = Number.parseFloat(normalized);
  if (!Number.isFinite(numeric)) return null;
  const multiplier = suffix === 'K' ? 1e3 : suffix === 'M' ? 1e6 : suffix === 'B' ? 1e9 : suffix === 'T' ? 1e12 : 1;
  return (negative ? -numeric : numeric) * multiplier;
}

function normalizedDifference(left: number, right: number, anchor: number | null): number {
  const scale = Math.max(Math.abs(right), Math.abs(anchor ?? 0), 1e-9);
  return clip((left - right) / scale, -5, 5) / 5;
}

export function buildForexFactoryFeatures(
  symbol: string,
  decisionAt: Date,
  sourceEvents: EconomicEventLike[]
): ForexFactoryFeatureContext {
  const decisionMs = decisionAt.getTime();
  if (!Number.isFinite(decisionMs)) throw new Error('INVALID_ECONOMIC_FEATURE_TIMESTAMP');
  const exposures = new Map((symbolCurrencies[symbol.toUpperCase()] ?? []).map((item) => [item.currency, item.sign]));
  const fourHoursMs = 4 * 60 * 60 * 1000;
  const relevant = sourceEvents
    .flatMap((event) => {
      const currency = String(event.currency ?? '').toUpperCase();
      const at = timestamp(event.scheduledAt);
      const source = String(event.source ?? 'FOREX_FACTORY').toUpperCase();
      if (!exposures.has(currency) || !Number.isFinite(at) || source !== 'FOREX_FACTORY' || Math.abs(at - decisionMs) > fourHoursMs) return [];
      return [{ event, currency, at, deltaMinutes: (at - decisionMs) / 60_000, exposure: exposures.get(currency) ?? 0 }];
    })
    .sort((left, right) => left.at - right.at);

  const upcoming = relevant.filter((item) => item.deltaMinutes >= 0);
  const released = relevant.filter((item) => item.deltaMinutes < 0);
  const high = (item: typeof relevant[number]): boolean => String(item.event.impactLevel ?? '').toLowerCase() === 'high';
  const medium = (item: typeof relevant[number]): boolean => String(item.event.impactLevel ?? '').toLowerCase() === 'medium';
  const nextHigh = upcoming.find(high);
  const latestReleased = released.at(-1) ?? null;
  const latestWithActual = [...released].reverse().find((item) => parseEconomicNumber(item.event.actual) !== null && parseEconomicNumber(item.event.forecast) !== null) ?? null;

  let surpriseDirectional = 0;
  let surpriseMagnitude = 0;
  let revisionDirectional = 0;
  if (latestWithActual) {
    const actual = parseEconomicNumber(latestWithActual.event.actual);
    const forecast = parseEconomicNumber(latestWithActual.event.forecast);
    const previous = parseEconomicNumber(latestWithActual.event.previous);
    if (actual !== null && forecast !== null) {
      const surprise = normalizedDifference(actual, forecast, previous);
      surpriseDirectional = surprise * latestWithActual.exposure;
      surpriseMagnitude = Math.abs(surprise);
      if (previous !== null) revisionDirectional = normalizedDifference(forecast, previous, actual) * latestWithActual.exposure;
    }
  }

  const countNorm = (count: number): number => clip(count / 8, 0, 1);
  const nextHighMinutes = nextHigh ? nextHigh.deltaMinutes : null;
  const features = [
    upcoming.some((item) => high(item) && item.deltaMinutes <= 15) ? 1 : 0,
    upcoming.some((item) => high(item) && item.deltaMinutes <= 60) ? 1 : 0,
    upcoming.some((item) => medium(item) && item.deltaMinutes <= 60) ? 1 : 0,
    countNorm(upcoming.length),
    nextHighMinutes === null ? 0 : clip(1 - (nextHighMinutes / 240), 0, 1),
    released.some((item) => high(item) && item.deltaMinutes >= -15) ? 1 : 0,
    released.some((item) => high(item) && item.deltaMinutes >= -60) ? 1 : 0,
    countNorm(released.length),
    surpriseDirectional,
    surpriseMagnitude,
    revisionDirectional
  ];
  return {
    features,
    blackout: relevant.some((item) => high(item) && item.deltaMinutes >= -15 && item.deltaMinutes <= 15),
    relevantEventCount: relevant.length,
    nextHighMinutes,
    latestReleasedAt: latestReleased ? new Date(latestReleased.at).toISOString() : null
  };
}

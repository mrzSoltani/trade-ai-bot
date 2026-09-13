import { classifyEconomicEvent, type EconomicEventFamily, type EconomicEventPolarity } from './economic-event-taxonomy';

export type PointInTimeEconomicEvent = {
  observationKey?: unknown;
  source?: unknown;
  sourceEventKey?: unknown;
  sourceEventId?: unknown;
  eventTypeId?: unknown;
  eventName?: unknown;
  country?: unknown;
  currency?: unknown;
  scheduledAt?: unknown;
  availableAt?: unknown;
  actualAvailableAt?: unknown;
  observedAt?: unknown;
  firstSeenAt?: unknown;
  impactLevel?: unknown;
  actual?: unknown;
  firstActual?: unknown;
  firstActualAvailableAt?: unknown;
  lastObservedAt?: unknown;
  revisionObservedAt?: unknown;
  forecast?: unknown;
  forecastAtRelease?: unknown;
  firstForecastAtRelease?: unknown;
  previous?: unknown;
  initialPrevious?: unknown;
  revisedPrevious?: unknown;
  firstRevisedPrevious?: unknown;
  revision?: unknown;
  firstRevision?: unknown;
  eventFamily?: unknown;
  polarity?: unknown;
  canonicalReleaseKey?: unknown;
  knowledgeMode?: unknown;
};

export const CALENDAR_SNAPSHOT_FEATURE_NAMES = [
  'cal_upcoming_high_5m', 'cal_upcoming_high_15m', 'cal_upcoming_high_60m',
  'cal_upcoming_medium_60m', 'cal_upcoming_count_4h', 'cal_next_high_imminence',
  'cal_post_high_5m', 'cal_post_high_15m', 'cal_post_high_60m',
  'cal_last_actual_known', 'cal_last_minutes_since_release',
  'cal_last_surprise_z_oriented', 'cal_last_surprise_z_abs', 'cal_last_revision_z',
  'cal_last_event_importance', 'cal_last_source_conflict', 'cal_last_data_quality',
  'cal_family_central_bank', 'cal_family_labor', 'cal_family_prices',
  'cal_family_growth', 'cal_family_activity', 'cal_family_trade',
  'cal_family_housing', 'cal_family_other', 'cal_missing_actual_mask',
  'cal_hist_mean_move_5m', 'cal_hist_hit_rate_5m', 'cal_hist_abs_move_5m',
  'cal_hist_sample_confidence', 'cal_hist_mean_move_15m', 'cal_hist_hit_rate_15m',
  'cal_last_actual_revision_delta'
] as const;

export type HistoricalReactionProfile = { eventTypeId: string; symbol: string; horizonMinutes: number; sampleCount: number; meanReturn: number; meanAbsReturn: number; hitRate: number; asOf?: string };

/** Prefix aggregates for causal event-reaction priors. */
export type HistoricalReactionSeries = {
  releaseTimes: number[];
  prefixReturn: number[];
  prefixAbsReturn: number[];
  prefixHits: number[];
};
export type HistoricalReactionIndex = Map<string, HistoricalReactionSeries>;

const reactionKey = (eventTypeId: string, symbol: string, horizonMinutes: number, surpriseDirection = 0): string => {
  const bucket = surpriseDirection > 0 ? '|SURPRISE_POS' : surpriseDirection < 0 ? '|SURPRISE_NEG' : '';
  return `${eventTypeId}|${symbol.toUpperCase()}|${horizonMinutes}${bucket}`;
};

/** Build a deduplicated, release-time ordered reaction index. */
export function buildHistoricalReactionIndex(rows: Array<Record<string, unknown>>): HistoricalReactionIndex {
  const grouped = new Map<string, Map<string, { releaseMs: number; value: number }>>();
  for (const row of rows) {
    const eventTypeId = String(row.eventTypeId ?? row.canonicalReleaseKey ?? '').trim();
    const symbol = String(row.symbol ?? '').trim().toUpperCase();
    const releaseMs = timestamp(row.releaseAt ?? row.tradableDecisionAt);
    if (!eventTypeId || !symbol || !Number.isFinite(releaseMs)) continue;
    for (const horizon of [5, 15]) {
      const value = numberValue(row[`return${horizon}m`]);
      if (value === null || !Number.isFinite(value)) continue;
      const identity = String(row.reactionKey ?? `${eventTypeId}|${symbol}|${releaseMs}`);
      const surpriseZ = numberValue(row.surpriseZ) ?? 0;
      const keys = [reactionKey(eventTypeId, symbol, horizon)];
      if (Math.abs(surpriseZ) >= .05) keys.push(reactionKey(eventTypeId, symbol, horizon, Math.sign(surpriseZ)));
      for (const key of keys) {
        const bucket = grouped.get(key) ?? new Map<string, { releaseMs: number; value: number }>();
        const existing = bucket.get(identity);
        if (!existing || releaseMs < existing.releaseMs) bucket.set(identity, { releaseMs, value });
        grouped.set(key, bucket);
      }
    }
  }
  const output: HistoricalReactionIndex = new Map();
  for (const [key, bucket] of grouped) {
    const values = [...bucket.values()].sort((left, right) => left.releaseMs - right.releaseMs);
    const releaseTimes = values.map((item) => item.releaseMs);
    const prefixReturn = [0]; const prefixAbsReturn = [0]; const prefixHits = [0];
    for (const item of values) {
      prefixReturn.push(prefixReturn.at(-1)! + item.value);
      prefixAbsReturn.push(prefixAbsReturn.at(-1)! + Math.abs(item.value));
      prefixHits.push(prefixHits.at(-1)! + (item.value > 0 ? 1 : 0));
    }
    output.set(key, { releaseTimes, prefixReturn, prefixAbsReturn, prefixHits });
  }
  return output;
}

function reactionProfileFromIndex(index: HistoricalReactionIndex, eventTypeId: string, symbol: string, horizonMinutes: number, beforeMs: number, surpriseDirection = 0): HistoricalReactionProfile | null {
  const directional = surpriseDirection === 0 ? undefined : index.get(reactionKey(eventTypeId, symbol, horizonMinutes, surpriseDirection));
  const directionalCount = directional ? lowerBound(directional.releaseTimes, beforeMs) : 0;
  // Prefer a same-sign surprise prior only after enough history exists;
  // otherwise fall back to the broader event-type prior.
  const series = directional && directionalCount >= 8 ? directional : index.get(reactionKey(eventTypeId, symbol, horizonMinutes));
  if (!series) return null;
  const end = lowerBound(series.releaseTimes, beforeMs);
  if (end <= 0) return null;
  return {
    eventTypeId,
    symbol: symbol.toUpperCase(),
    horizonMinutes,
    sampleCount: end,
    meanReturn: series.prefixReturn[end] / end,
    meanAbsReturn: series.prefixAbsReturn[end] / end,
    hitRate: series.prefixHits[end] / end,
    asOf: new Date(series.releaseTimes[end - 1]).toISOString()
  };
}

/**
 * Prefix statistics for release surprises.  The index is built once for a
 * dataset and queried with a strict `releaseAt < decisionAt` boundary.  This
 * keeps the calendar z-score causal while avoiding an O(rows * events) scan.
 */
export type HistoricalSurpriseSeries = {
  releaseTimes: number[];
  prefixSum: number[];
  prefixSquareSum: number[];
};
export type HistoricalSurpriseIndex = Map<string, HistoricalSurpriseSeries>;

export type CalendarSnapshot = {
  features: number[];
  blackout: boolean;
  relevantEventCount: number;
  nextHighMinutes: number | null;
  latestReleasedAt: string | null;
  latestEventTypeId: string | null;
  quality: 'observed' | 'reconstructed' | 'empty' | 'missing';
};

const symbolCurrencies: Record<string, Array<{ currency: string; sign: number }>> = {
  EURUSD: [{ currency: 'EUR', sign: 1 }, { currency: 'USD', sign: -1 }],
  GBPUSD: [{ currency: 'GBP', sign: 1 }, { currency: 'USD', sign: -1 }],
  USDJPY: [{ currency: 'USD', sign: 1 }, { currency: 'JPY', sign: -1 }],
  XAUUSD: [{ currency: 'XAU', sign: 1 }, { currency: 'USD', sign: -1 }],
  DJIUSD: [{ currency: 'USD', sign: 0 }]
};

const finite = (value: unknown, fallback = 0): number => typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const timestamp = (value: unknown): number => {
  const parsed = value instanceof Date ? value.getTime() : new Date(String(value ?? '')).getTime();
  return Number.isFinite(parsed) ? parsed : Number.NaN;
};
const numberValue = (value: unknown): number | null => {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value !== 'string') return null;
  const normalized = value.trim().replace(/,/g, '').replace(/[%\s]/g, '');
  if (!normalized || /^(?:N\/?A|NA|NONE|NULL|--|-)$/i.test(normalized)) return null;
  const match = normalized.match(/^([(<>=~+-]*)([0-9]*\.?[0-9]+)([KMBT]?)$/i);
  if (!match) return null;
  const sign = match[1].includes('(') || match[1].includes('-') ? -1 : 1;
  const scale = ({ K: 1e3, M: 1e6, B: 1e9, T: 1e12 } as Record<string, number>)[match[3].toUpperCase()] ?? 1;
  return sign * Number(match[2]) * scale;
};
const clip = (value: number, minimum: number, maximum: number): number => Math.max(minimum, Math.min(maximum, value));
const impact = (value: unknown): number => value === 'high' ? 1 : value === 'medium' ? .6 : .25;
const eventPolarity = (event: PointInTimeEconomicEvent): EconomicEventPolarity => {
  const value = String(event.polarity ?? '').toLowerCase();
  if (value === 'higher_positive' || value === 'lower_positive' || value === 'contextual' || value === 'none') return value;
  return classifyEconomicEvent(String(event.eventName ?? ''), String(event.country ?? ''), String(event.currency ?? '')).polarity;
};
const eventFamily = (event: PointInTimeEconomicEvent): EconomicEventFamily => {
  const value = String(event.eventFamily ?? '').toLowerCase();
  if (['central_bank', 'labor', 'prices', 'growth', 'activity', 'trade', 'housing', 'other'].includes(value)) return value as EconomicEventFamily;
  return classifyEconomicEvent(String(event.eventName ?? ''), String(event.country ?? ''), String(event.currency ?? '')).family;
};

function releasedAt(event: PointInTimeEconomicEvent): number {
  // A numeric actual without an observation/availability timestamp is not
  // safe for point-in-time training.  Treat it as unknown instead of
  // pretending it was visible exactly at the scheduled time.
  const actualKnown = numberValue(event.firstActual ?? event.actual) !== null;
  const observationVintage = String(event.observationKey ?? '').trim().length > 0;
  const observationAvailability = [
    event.actualAvailableAt,
    event.availableAt,
    event.observedAt
  ].map(timestamp).filter(Number.isFinite);
  if (actualKnown && observationVintage && observationAvailability.length) {
    return Math.max(...observationAvailability);
  }
  const availability = [event.firstActualAvailableAt, event.actualAvailableAt, event.observedAt, event.lastObservedAt]
    .map(timestamp)
    .find(Number.isFinite);
  if (actualKnown && availability === undefined) return Number.NaN;
  for (const candidate of [event.firstActualAvailableAt, event.actualAvailableAt, event.observedAt, event.lastObservedAt, event.scheduledAt]) {
    const value = timestamp(candidate);
    if (Number.isFinite(value)) return value;
  }
  return Number.NaN;
}

function eventKnowledgeTime(event: PointInTimeEconomicEvent): number {
  const clocks = [
    event.availableAt,
    event.observedAt,
    event.firstSeenAt,
    event.lastObservedAt
  ].map(timestamp).filter(Number.isFinite);
  // Hand-built research/test fixtures without provenance remain supported.
  // Persisted records always carry at least one of these clocks.
  return clocks.length ? Math.max(...clocks) : Number.NEGATIVE_INFINITY;
}

function visibleEventVintages(
  sourceEvents: PointInTimeEconomicEvent[],
  decisionMs: number
): PointInTimeEconomicEvent[] {
  const output: PointInTimeEconomicEvent[] = [];
  const latestBySourceKey = new Map<
    string,
    { event: PointInTimeEconomicEvent; knowledgeMs: number }
  >();
  sourceEvents.forEach((event, index) => {
    const knowledgeMs = eventKnowledgeTime(event);
    if (knowledgeMs > decisionMs) return;
    const sourceKey = String(event.sourceEventKey ?? '').trim();
    if (!sourceKey) {
      output.push(event);
      return;
    }
    const existing = latestBySourceKey.get(sourceKey);
    if (
      !existing
      || knowledgeMs > existing.knowledgeMs
      || (
        knowledgeMs === existing.knowledgeMs
        && String(event.observationKey ?? index)
          > String(existing.event.observationKey ?? '')
      )
    ) {
      latestBySourceKey.set(sourceKey, { event, knowledgeMs });
    }
  });
  return [...output, ...[...latestBySourceKey.values()].map((item) => item.event)];
}

/** Stable event identity used for prior-release statistics.  Currency is part
 * of the key so identically named releases in different economies do not get
 * mixed accidentally. */
export function economicEventTypeKey(event: PointInTimeEconomicEvent): string {
  const currency = String(event.currency ?? '').trim().toUpperCase();
  const explicit = String(event.eventTypeId ?? '').trim();
  const taxonomy = classifyEconomicEvent(String(event.eventName ?? ''), String(event.country ?? ''), currency);
  return `${(explicit || taxonomy.eventTypeId).toUpperCase()}|${currency || 'GLOBAL'}`;
}

function releaseIdentity(event: PointInTimeEconomicEvent, releaseMs: number): string {
  const canonical = String(event.canonicalReleaseKey ?? event.sourceEventKey ?? event.sourceEventId ?? '').trim();
  // A minute bucket is only a fallback; a supplied canonical key is preferred
  // and lets multiple calendar providers be deduplicated for one release.
  return `${economicEventTypeKey(event)}|${canonical || new Date(releaseMs).toISOString().slice(0, 16)}`;
}

export type SurpriseComponents = {
  rawOriented: number;
  rawMagnitude: number;
  oriented: number;
  magnitude: number;
  revision: number;
  actualRevision: number;
  known: boolean;
};

function surpriseRaw(event: PointInTimeEconomicEvent, asOfMs = Number.POSITIVE_INFINITY): { rawOriented: number; rawMagnitude: number; revision: number; actualRevision: number; known: boolean } {
  // Prefer immutable first-observed values.  Falling back to the legacy live
  // fields keeps old records usable, but new revised observations cannot alter
  // a previously generated training row.
  const firstActual = numberValue(event.firstActual);
  const currentActual = numberValue(event.actual);
  const actual = firstActual ?? currentActual;
  const forecast = numberValue(event.firstForecastAtRelease ?? event.forecastAtRelease ?? event.forecast);
  const previous = numberValue(event.initialPrevious ?? event.previous);
  const revised = numberValue(event.firstRevisedPrevious ?? event.revisedPrevious);
  if (actual === null || forecast === null) return { rawOriented: 0, rawMagnitude: 0, revision: 0, actualRevision: 0, known: false };
  const scale = Math.max(Math.abs(forecast), Math.abs(previous ?? 0), 1e-9);
  const raw = clip((actual - forecast) / scale, -5, 5);
  const polarity = eventPolarity(event);
  const oriented = polarity === 'lower_positive' ? -raw : raw;
  const observedAt = timestamp(event.revisionObservedAt ?? event.lastObservedAt ?? event.observedAt);
  // Unknown revision availability is not permission to expose it. Point-in-
  // time reconstruction must fail closed when a vintage timestamp is absent.
  const revisionWasVisible = Number.isFinite(observedAt) && observedAt <= asOfMs;
  const revisionScale = Math.max(Math.abs(previous ?? 0), Math.abs(revised ?? 0), 1e-9);
  const revision = revisionWasVisible && previous !== null && revised !== null
    ? clip((revised - previous) / revisionScale, -5, 5) / 5
    : 0;
  // A current document may contain a revision observed after this training
  // row.  Only expose the delta when its observation timestamp is known to be
  // at or before the row's decision boundary; otherwise return zero.
  const actualRevisionScale = Math.max(Math.abs(actual), Math.abs(currentActual ?? actual), Math.abs(forecast), 1e-9);
  const actualRevision = revisionWasVisible && firstActual !== null && currentActual !== null
    ? clip((currentActual - firstActual) / actualRevisionScale, -5, 5) / 5
    : 0;
  return { rawOriented: oriented, rawMagnitude: Math.abs(raw), revision, actualRevision, known: true };
}

function lowerBound(values: number[], target: number): number {
  let low = 0; let high = values.length;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (values[middle] < target) low = middle + 1;
    else high = middle;
  }
  return low;
}

/** Build a deduplicated, point-in-time surprise index from canonical events. */
export function buildHistoricalSurpriseIndex(events: PointInTimeEconomicEvent[]): HistoricalSurpriseIndex {
  const grouped = new Map<string, Map<string, { releaseMs: number; value: number }>>();
  for (const event of events) {
    const releaseMs = releasedAt(event);
    const result = surpriseRaw(event);
    if (!Number.isFinite(releaseMs) || !result.known) continue;
    const key = economicEventTypeKey(event);
    const identity = releaseIdentity(event, releaseMs);
    const bucket = grouped.get(key) ?? new Map<string, { releaseMs: number; value: number }>();
    const previous = bucket.get(identity);
    // If providers duplicate a release, retain the first usable observation;
    // a missing forecast must never replace a known one (unknowns are already
    // filtered above).
    if (!previous || releaseMs < previous.releaseMs) bucket.set(identity, { releaseMs, value: result.rawOriented });
    grouped.set(key, bucket);
  }
  const index: HistoricalSurpriseIndex = new Map();
  for (const [key, bucket] of grouped) {
    const observations = [...bucket.values()].sort((left, right) => left.releaseMs - right.releaseMs);
    const releaseTimes = observations.map((item) => item.releaseMs);
    const prefixSum = [0];
    const prefixSquareSum = [0];
    for (const observation of observations) {
      prefixSum.push(prefixSum[prefixSum.length - 1] + observation.value);
      prefixSquareSum.push(prefixSquareSum[prefixSquareSum.length - 1] + observation.value ** 2);
    }
    index.set(key, { releaseTimes, prefixSum, prefixSquareSum });
  }
  return index;
}

function historicalStd(index: HistoricalSurpriseIndex, key: string, beforeMs: number): { standardDeviation: number; sampleCount: number } | null {
  const series = index.get(key);
  if (!series || !series.releaseTimes.length) return null;
  // lowerBound makes the cutoff strict: a release at the decision timestamp
  // (or a later revision) cannot contribute to its own feature.
  const end = lowerBound(series.releaseTimes, beforeMs);
  if (end < 2) return null;
  const count = end;
  const sum = series.prefixSum[end];
  const squareSum = series.prefixSquareSum[end];
  const variance = Math.max(0, (squareSum - ((sum * sum) / count)) / Math.max(1, count - 1));
  const standardDeviation = Math.sqrt(variance);
  return Number.isFinite(standardDeviation) ? { standardDeviation, sampleCount: count } : null;
}

function surprise(event: PointInTimeEconomicEvent, index: HistoricalSurpriseIndex, historyBeforeMs: number, visibilityAsOfMs = historyBeforeMs): SurpriseComponents {
  const raw = surpriseRaw(event, visibilityAsOfMs);
  if (!raw.known) return { ...raw, oriented: 0, magnitude: 0 };
  const stats = historicalStd(index, economicEventTypeKey(event), historyBeforeMs);
  // With no prior sample variance there is no defensible z-score.  Preserve a
  // bounded normalized surprise as a cold-start fallback; once two prior
  // releases exist the same feature is a true (clipped) historical z-score.
  if (!stats || stats.standardDeviation < 1e-6) {
    return { ...raw, oriented: clip(raw.rawOriented, -5, 5) / 5, magnitude: clip(raw.rawMagnitude, 0, 5) / 5 };
  }
  const z = clip(raw.rawOriented / stats.standardDeviation, -5, 5);
  return { ...raw, oriented: z / 5, magnitude: Math.abs(z) / 5 };
}

/** Public point-in-time surprise calculation used by the reaction labeler. */
export function economicSurpriseAt(
  event: PointInTimeEconomicEvent,
  historicalEvents: PointInTimeEconomicEvent[] | HistoricalSurpriseIndex,
  historyBeforeMs: number,
  visibilityAsOfMs = historyBeforeMs
): SurpriseComponents {
  const index = historicalEvents instanceof Map ? historicalEvents : buildHistoricalSurpriseIndex(historicalEvents);
  return surprise(event, index, historyBeforeMs, visibilityAsOfMs);
}

/**
 * Point-in-time calendar vector.  An actual is usable only after
 * `actualAvailableAt`; a later revised value cannot leak into an earlier row.
 * The function accepts both legacy FF records and the canonical fields, which
 * lets the migration run without changing every caller at once.
 */
export function buildCalendarSnapshot(
  symbol: string,
  decisionAt: Date,
  sourceEvents: PointInTimeEconomicEvent[],
  profiles: HistoricalReactionProfile[] = [],
  historicalEvents: PointInTimeEconomicEvent[] | HistoricalSurpriseIndex = sourceEvents,
  reactionHistory?: HistoricalReactionIndex
): CalendarSnapshot {
  const decisionMs = decisionAt.getTime();
  if (!Number.isFinite(decisionMs)) throw new Error('INVALID_CALENDAR_DECISION_TIMESTAMP');
  const historicalIndex = historicalEvents instanceof Map ? historicalEvents : buildHistoricalSurpriseIndex(historicalEvents);
  const visibleEvents = visibleEventVintages(sourceEvents, decisionMs);
  const exposures = new Map((symbolCurrencies[symbol.toUpperCase()] ?? []).map((item) => [item.currency, item.sign]));
  const relevant = visibleEvents.flatMap((event) => {
    const currency = String(event.currency ?? '').toUpperCase();
    const scheduledMs = timestamp(event.scheduledAt);
    if (!exposures.has(currency) || !Number.isFinite(scheduledMs)) return [];
    const availableMs = releasedAt(event);
    // Keep scheduled events and a bounded post-release window.  Actual fields
    // from a future observation are deliberately not considered released.
    const boundedAnchorMs = Number.isFinite(availableMs) ? availableMs : scheduledMs;
    if (scheduledMs > decisionMs + 4 * 60 * 60 * 1000 || boundedAnchorMs < decisionMs - 4 * 60 * 60 * 1000) return [];
    return [{ event, currency, exposure: exposures.get(currency) ?? 0, scheduledMs, availableMs, deltaMinutes: (scheduledMs - decisionMs) / 60_000 }];
  }).sort((left, right) => left.scheduledMs - right.scheduledMs);
  const upcoming = relevant.filter((item) => item.scheduledMs >= decisionMs);
  const released = relevant.filter((item) => item.scheduledMs < decisionMs && item.availableMs <= decisionMs);
  const high = (item: typeof relevant[number]): boolean => String(item.event.impactLevel ?? '').toLowerCase() === 'high';
  const medium = (item: typeof relevant[number]): boolean => String(item.event.impactLevel ?? '').toLowerCase() === 'medium';
  const nextHigh = upcoming.find(high);
  const latest = [...released].sort((left, right) => left.availableMs - right.availableMs).at(-1) ?? null;
  const latestSurprise = latest
    ? surprise(latest.event, historicalIndex, Math.min(decisionMs, latest.availableMs), decisionMs)
    : { oriented: 0, magnitude: 0, revision: 0, actualRevision: 0, known: false };
  const latestMinutes = latest ? Math.max(0, (decisionMs - latest.availableMs) / 60_000) : 0;
  const family = latest ? eventFamily(latest.event) : 'other';
  const latestTypeId = latest ? String(latest.event.eventTypeId ?? latest.event.eventName ?? '') : '';
  const latestSurpriseDirection = Math.sign(latestSurprise.oriented);
  const indexedProfile = reactionHistory && latest
    ? reactionProfileFromIndex(reactionHistory, latestTypeId, symbol, 5, Math.min(decisionMs, latest.availableMs), latestSurpriseDirection)
    : null;
  const indexedProfile15 = reactionHistory && latest
    ? reactionProfileFromIndex(reactionHistory, latestTypeId, symbol, 15, Math.min(decisionMs, latest.availableMs), latestSurpriseDirection)
    : null;
  const profile = indexedProfile ?? profiles
    .filter((item) => item.symbol.toUpperCase() === symbol.toUpperCase() && item.eventTypeId === latestTypeId && item.horizonMinutes === 5 && (!item.asOf || new Date(item.asOf).getTime() < decisionMs))
    .sort((left, right) => (right.sampleCount || 0) - (left.sampleCount || 0))[0];
  const profile15 = indexedProfile15 ?? profiles
    .filter((item) => item.symbol.toUpperCase() === symbol.toUpperCase() && item.eventTypeId === latestTypeId && item.horizonMinutes === 15 && (!item.asOf || new Date(item.asOf).getTime() < decisionMs))
    .sort((left, right) => (right.sampleCount || 0) - (left.sampleCount || 0))[0];
  // A tiny prior is an unstable anecdote, not a usable model feature.  Keep
  // its sample-confidence mask visible but do not feed its mean/hit-rate into
  // the directional vector until eight prior releases exist.
  const reliableProfile = (profile && profile.sampleCount >= 8) ? profile : null;
  const reliableProfile15 = (profile15 && profile15.sampleCount >= 8) ? profile15 : null;
  const sourceSet = latest ? new Set(relevant.filter((item) => Math.abs(item.scheduledMs - latest.scheduledMs) <= 60_000).map((item) => String(item.event.source ?? 'unknown'))) : new Set<string>();
  const reconstructed = relevant.some((item) => String(item.event.knowledgeMode ?? '').toLowerCase() === 'reconstructed_backfill'
    || (numberValue(item.event.firstActual ?? item.event.actual) !== null && !Number.isFinite(item.availableMs)));
  // A healthy feed with no event for this symbol/window is not a missing
  // feed. `sourceEvents` is the point-in-time observation universe supplied
  // by the caller; only a genuinely empty visible universe is fail-closed.
  const quality: CalendarSnapshot['quality'] = !visibleEvents.length
    ? 'missing'
    : !relevant.length
      ? 'empty'
      : reconstructed
        ? 'reconstructed'
        : 'observed';
  const nextHighMinutes = nextHigh ? Math.max(0, nextHigh.deltaMinutes) : null;
  const features = [
    upcoming.some((item) => high(item) && item.deltaMinutes <= 5) ? 1 : 0,
    upcoming.some((item) => high(item) && item.deltaMinutes <= 15) ? 1 : 0,
    upcoming.some((item) => high(item) && item.deltaMinutes <= 60) ? 1 : 0,
    upcoming.some((item) => medium(item) && item.deltaMinutes <= 60) ? 1 : 0,
    clip(upcoming.length / 8, 0, 1),
    nextHighMinutes === null ? 0 : clip(1 - nextHighMinutes / 240, 0, 1),
    released.some((item) => high(item) && item.scheduledMs >= decisionMs - 5 * 60_000) ? 1 : 0,
    released.some((item) => high(item) && item.scheduledMs >= decisionMs - 15 * 60_000) ? 1 : 0,
    released.some((item) => high(item) && item.scheduledMs >= decisionMs - 60 * 60_000) ? 1 : 0,
    latestSurprise.known ? 1 : 0,
    clip(latestMinutes / 240, 0, 1),
    clip(latestSurprise.oriented * (latest?.exposure ?? 0), -1, 1),
    latestSurprise.magnitude,
    latestSurprise.revision * (latest?.exposure ?? 0),
    latest ? impact(latest.event.impactLevel) : 0,
    sourceSet.size > 1 ? 1 : 0,
    quality === 'observed' || quality === 'empty' ? 1 : quality === 'reconstructed' ? .5 : 0,
    family === 'central_bank' ? 1 : 0,
    family === 'labor' ? 1 : 0,
    family === 'prices' ? 1 : 0,
    family === 'growth' ? 1 : 0,
    family === 'activity' ? 1 : 0,
    family === 'trade' ? 1 : 0,
    family === 'housing' ? 1 : 0,
    family === 'other' ? 1 : 0,
    latest && !latestSurprise.known ? 1 : 0,
    clip(finite(reliableProfile?.meanReturn) * 100, -1, 1),
    clip(finite(reliableProfile?.hitRate), 0, 1),
    clip(finite(reliableProfile?.meanAbsReturn) * 100, 0, 1),
    clip(finite(profile?.sampleCount) / 30, 0, 1),
    clip(finite(reliableProfile15?.meanReturn) * 100, -1, 1),
    clip(finite(reliableProfile15?.hitRate), 0, 1),
    (() => {
      const value = latestSurprise.actualRevision * (latest?.exposure ?? 0);
      return Object.is(value, -0) ? 0 : value;
    })()
  ];
  return {
    features,
    blackout: relevant.some((item) => high(item) && item.scheduledMs >= decisionMs - 15 * 60_000 && item.scheduledMs <= decisionMs + 15 * 60_000),
    relevantEventCount: relevant.length,
    nextHighMinutes,
    latestReleasedAt: latest ? new Date(latest.availableMs).toISOString() : null,
    latestEventTypeId: latest ? latestTypeId : null,
    quality
  };
}

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';

type CalendarItem = { id?: unknown; eventId?: unknown; title?: unknown; country?: unknown; date?: unknown; impact?: unknown; actual?: unknown; forecast?: unknown; previous?: unknown; revisedPrevious?: unknown; revision?: unknown; unit?: unknown; period?: unknown };
type CalendarResult = { source: string; fetched: number; inserted: number; duplicates: number; aiAnalyzed: number; errors: string[] };

const statePath = (): string => resolve(process.cwd(), '..', '..', 'storage', 'runtime', 'forex-factory-calendar.json');
const readLastAttempt = (): number => {
  try {
    const value = JSON.parse(readFileSync(statePath(), 'utf8')) as { lastAttemptAt?: unknown };
    return typeof value.lastAttemptAt === 'number' && Number.isFinite(value.lastAttemptAt) ? value.lastAttemptAt : 0;
  } catch { return 0; }
};
const writeLastAttempt = (value: number): void => {
  try {
    mkdirSync(resolve(process.cwd(), '..', '..', 'storage', 'runtime'), { recursive: true });
    writeFileSync(statePath(), JSON.stringify({ lastAttemptAt: value }), 'utf8');
  } catch { /* A failed local cache must not stop the collector. */ }
};

let lastFetchedAt = readLastAttempt();
const asText = (value: unknown): string => typeof value === 'string' || typeof value === 'number' ? String(value).trim() : '';
const relevantCurrencies = (): Set<string> => new Set((process.env.FOREX_FACTORY_CURRENCIES ?? 'USD,EUR,GBP,JPY').split(',').map((value) => value.trim().toUpperCase()).filter(Boolean));
const countryFor = (currency: string): string => ({ USD: 'United States', EUR: 'Euro Area', GBP: 'United Kingdom', JPY: 'Japan', CAD: 'Canada', AUD: 'Australia', NZD: 'New Zealand', CHF: 'Switzerland' }[currency] ?? 'Unknown');
const currencyFor = (value: string): string => ({ 'UNITED STATES': 'USD', 'EURO AREA': 'EUR', 'EUROPEAN UNION': 'EUR', 'UNITED KINGDOM': 'GBP', JAPAN: 'JPY', CANADA: 'CAD', AUSTRALIA: 'AUD', 'NEW ZEALAND': 'NZD', SWITZERLAND: 'CHF' }[value.toUpperCase()] ?? value.toUpperCase());
const impactFor = (value: unknown): 'low' | 'medium' | 'high' => { const normalized = asText(value).toLowerCase(); return normalized === 'high' ? 'high' : normalized === 'medium' ? 'medium' : 'low'; };
const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');

export function calendarIngestSecret(
  environment: NodeJS.ProcessEnv = process.env
): string {
  // The economic-event endpoint may deliberately use a credential distinct
  // from the general API service secret.  Mirror the API's precedence exactly
  // so a configured CALENDAR_INGEST_SECRET never causes a false 403 loop.
  return (
    environment.CALENDAR_INGEST_SECRET
    ?? environment.API_INTERNAL_SECRET
    ?? ''
  ).trim();
}

export function classifyForexFactoryError(scope: 'fetch' | 'internal_ingest', error: unknown): string {
  const prefix = scope === 'fetch' ? 'FOREX_FACTORY_FETCH' : 'FOREX_FACTORY_INTERNAL_INGEST';
  const name = error instanceof Error ? error.name.toUpperCase() : '';
  const message = error instanceof Error ? error.message : String(error ?? 'UNKNOWN_ERROR');
  if (name.includes('TIMEOUT') || /timeout|timed out|aborted due to timeout/i.test(message)) return `${prefix}_TIMEOUT`;
  if (/^FOREX_FACTORY_HTTP_\d+$/.test(message)) return message;
  if (/^EVENT_INGEST_HTTP_\d+$/.test(message)) return `${prefix}_${message}`;
  return `${prefix}_ERROR:${message}`;
}

function addUniqueError(result: CalendarResult, error: string): void {
  if (!result.errors.includes(error)) result.errors.push(error);
}

export async function collectForexFactoryCalendar(): Promise<CalendarResult> {
  const result: CalendarResult = { source: 'FOREX_FACTORY', fetched: 0, inserted: 0, duplicates: 0, aiAnalyzed: 0, errors: [] };
  if ((process.env.FOREX_FACTORY_ENABLED ?? 'false').toLowerCase() !== 'true') return result;
  if ((process.env.FOREX_FACTORY_PERMISSION_CONFIRMED ?? 'false').toLowerCase() !== 'true' || !(process.env.FOREX_FACTORY_PERMISSION_REFERENCE ?? '').trim()) { result.errors.push('FOREX_FACTORY_PERMISSION_NOT_RECORDED'); return result; }
  const ingestSecret = calendarIngestSecret();
  if (!ingestSecret) {
    result.errors.push('FOREX_FACTORY_INTERNAL_INGEST_SECRET_MISSING');
    return result;
  }
  const interval = Math.max(30, Number.parseInt(process.env.FOREX_FACTORY_POLL_INTERVAL_SECONDS ?? '60', 10) || 60) * 1_000;
  if (lastFetchedAt + interval > Date.now()) return result;
  const url = process.env.FOREX_FACTORY_CALENDAR_URL ?? 'https://nfs.faireconomy.media/ff_calendar_thisweek.json';
  const userAgent = process.env.FOREX_FACTORY_USER_AGENT ?? 'forex-ai-trader-authorized-calendar-client/0.1';
  lastFetchedAt = Date.now();
  writeLastAttempt(lastFetchedAt);
  let payload: unknown;
  try {
    const response = await fetch(url, { headers: { accept: 'application/json', 'user-agent': userAgent }, signal: AbortSignal.timeout(25_000) });
    if (!response.ok) throw new Error(`FOREX_FACTORY_HTTP_${response.status}`);
    payload = await response.json() as unknown;
    if (!Array.isArray(payload)) throw new Error('FOREX_FACTORY_INVALID_PAYLOAD');
  } catch (error) {
    addUniqueError(result, classifyForexFactoryError('fetch', error));
    return result;
  }
  const currencies = relevantCurrencies();
  const events = (payload as CalendarItem[]).flatMap((item) => {
      const eventName = asText(item.title); const rawCountry = asText(item.country); const currency = currencyFor(rawCountry); const scheduledAt = new Date(asText(item.date));
      if (!eventName || !currencies.has(currency) || Number.isNaN(scheduledAt.getTime())) return [];
      const actual = asText(item.actual) || null;
      const sourceEventId = asText(item.id ?? item.eventId) || undefined;
      const reportingPeriod = asText(item.period) || scheduledAt.toISOString().slice(0, 16);
      // FF ids identify a recurring series in many feeds.  Include the
      // scheduled occurrence in the explicit key so each weekly release is
      // append-only while resends of the same release remain idempotent.
      const sourceEventKey = `${sourceEventId ?? eventName}|${reportingPeriod}`;
      return [{ eventName, country: rawCountry.length > 3 ? rawCountry : countryFor(currency), currency, scheduledAt: scheduledAt.toISOString(), reportingPeriod, actual, forecast: asText(item.forecast) || null, previous: asText(item.previous) || null, revisedPrevious: asText(item.revisedPrevious) || null, revision: Number.isFinite(Number(item.revision)) ? Number(item.revision) : undefined, unit: asText(item.unit) || undefined, sourceEventId, sourceEventKey, observedAt: new Date().toISOString(), actualAvailableAt: actual ? new Date().toISOString() : undefined, knowledgeMode: 'live_observed', impactLevel: impactFor(item.impact), source: 'FOREX_FACTORY', rawPayload: { ...item, permissionReference: process.env.FOREX_FACTORY_PERMISSION_REFERENCE } }];
  });
  result.fetched = events.length;
  for (const event of events) {
    try {
      const stored = await fetch(`${apiBase()}/v1/economic-events/ingest`, { method: 'POST', headers: { 'content-type': 'application/json', 'x-internal-secret': ingestSecret }, body: JSON.stringify(event), signal: AbortSignal.timeout(20_000) });
      const body = await stored.json().catch(() => null) as { success?: boolean; data?: { created?: boolean }; error?: string } | null;
      if (!stored.ok || !body?.success || !body.data) {
        addUniqueError(result, classifyForexFactoryError('internal_ingest', new Error(body?.error ?? `EVENT_INGEST_HTTP_${stored.status}`)));
        if ([401, 403, 429].includes(stored.status) || stored.status >= 500) break;
        continue;
      }
      if (body.data.created) result.inserted += 1; else result.duplicates += 1;
    } catch (error) {
      addUniqueError(result, classifyForexFactoryError('internal_ingest', error));
      // A transport timeout/failure normally affects the API, not one event.
      // Retry the remaining idempotent events on the next calendar cycle.
      break;
    }
  }
  return result;
}

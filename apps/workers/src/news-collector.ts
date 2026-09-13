import { XMLParser } from 'fast-xml-parser';
import { collectApprovedWebSources } from './web-scraper';

type NewsSourceType = 'GDELT' | 'FED_RSS' | 'BOE_RSS' | 'ECB_RSS' | 'OTHER';
type IngestNews = { source: string; sourceType: NewsSourceType; title: string; body?: string; url: string; language?: string; publishedAt: string; rawPayload: Record<string, unknown> };
export type CollectorResult = { source: string; fetched: number; inserted: number; duplicates: number; aiAnalyzed: number; errors: string[]; skipped?: string };
type PersistResult = CollectorResult & { createdItems: IngestNews[] };
type CollectedItems = { items: IngestNews[]; skipped?: string };
type GdeltBackoffState = { consecutiveFailures: number; nextAttemptAt: number };
const parser = new XMLParser({ ignoreAttributes: false, attributeNamePrefix: '@_', cdataPropName: '#cdata', trimValues: true });
let farsiBackfillAttempted = false;
let gdeltBackoff: GdeltBackoffState = { consecutiveFailures: 0, nextAttemptAt: 0 };
const bool = (name: string, fallback: boolean): boolean => (process.env[name] ?? String(fallback)).toLowerCase() === 'true';
const array = <T>(value: T | T[] | undefined): T[] => value === undefined ? [] : Array.isArray(value) ? value : [value];
const scalar = (value: unknown): string => {
  if (typeof value === 'string' || typeof value === 'number') return String(value).trim();
  if (value && typeof value === 'object') { const record = value as Record<string, unknown>; return scalar(record['#cdata'] ?? record['#text'] ?? record['_'] ?? ''); }
  return '';
};
const validDate = (value: unknown): string | null => { const date = new Date(scalar(value)); return Number.isNaN(date.getTime()) ? null : date.toISOString(); };
const getApiUrl = (): string => `${(process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '')}/v1/news/ingest`;
const internalSecret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';

export const newsAnalysisEnabled = (
  environment: NodeJS.ProcessEnv = process.env
): boolean =>
  (environment.AI_NEWS_ANALYSIS_ENABLED ?? 'true').toLowerCase() === 'true';

export function newsSourceSkipReason(enabled: boolean, url?: string): string | undefined {
  if (!enabled) return 'SOURCE_DISABLED';
  if (url !== undefined && !url.trim()) return 'SOURCE_NOT_CONFIGURED';
  return undefined;
}

export function parseRetryAfterMs(value: string | null, now = Date.now()): number | null {
  if (!value?.trim()) return null;
  const seconds = Number(value);
  if (Number.isFinite(seconds) && seconds >= 0) return Math.ceil(seconds * 1_000);
  const at = Date.parse(value);
  return Number.isFinite(at) ? Math.max(0, at - now) : null;
}

export function gdeltBackoffDelayMs(
  consecutiveFailures: number,
  retryAfterMilliseconds: number | null,
  baseMilliseconds = 300_000,
  maximumMilliseconds = 3_600_000,
  random = Math.random
): number {
  const exponent = Math.max(0, Math.min(10, consecutiveFailures - 1));
  const exponential = Math.min(maximumMilliseconds, baseMilliseconds * (2 ** exponent));
  const serverMinimum = Math.max(0, retryAfterMilliseconds ?? 0);
  const floor = Math.max(exponential, serverMinimum);
  const jitter = Math.max(0, Math.min(0.2, random() * 0.2)) * Math.min(floor, baseMilliseconds);
  return Math.ceil(floor + jitter);
}

function scheduleGdeltBackoff(retryAfter: string | null, now = Date.now()): number {
  gdeltBackoff.consecutiveFailures += 1;
  const baseSeconds = Math.max(60, Number.parseInt(process.env.GDELT_BACKOFF_BASE_SECONDS ?? '300', 10) || 300);
  const maximumSeconds = Math.max(baseSeconds, Number.parseInt(process.env.GDELT_BACKOFF_MAX_SECONDS ?? '3600', 10) || 3_600);
  const delay = gdeltBackoffDelayMs(
    gdeltBackoff.consecutiveFailures,
    parseRetryAfterMs(retryAfter, now),
    baseSeconds * 1_000,
    maximumSeconds * 1_000
  );
  gdeltBackoff.nextAttemptAt = now + delay;
  return gdeltBackoff.nextAttemptAt;
}

function resetGdeltBackoff(): void {
  gdeltBackoff = { consecutiveFailures: 0, nextAttemptAt: 0 };
}

async function ingest(item: IngestNews): Promise<{ status: 'created' | 'duplicate'; newsId?: string }> {
  const response = await fetch(getApiUrl(), { method: 'POST', headers: { 'content-type': 'application/json', 'x-internal-secret': internalSecret() }, body: JSON.stringify(item), signal: AbortSignal.timeout(20_000) });
  const payload = await response.json().catch(() => null) as { success?: boolean; data?: { created?: boolean }; error?: string } | null;
  if (!response.ok || !payload?.success || !payload.data) throw new Error(payload?.error ?? `INGEST_HTTP_${response.status}`);
  return { status: payload.data.created ? 'created' : 'duplicate' };
}

async function analyze(item: IngestNews): Promise<void> {
  const response = await fetch(`${(process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '')}/v1/ai/news/analyze`, { method: 'POST', headers: { 'content-type': 'application/json', 'x-internal-secret': internalSecret() }, body: JSON.stringify({ title: item.title, body: item.body ?? '', source: item.source, url: item.url, publishedAt: item.publishedAt, collectedAt: new Date().toISOString() }), signal: AbortSignal.timeout(45_000) });
  if (!response.ok) {
    const body = await response.json().catch(() => null) as { error?: string } | null;
    throw new Error(body?.error ?? `AI_ANALYSIS_HTTP_${response.status}`);
  }
}

function parseRss(xml: string, source: string, sourceType: Exclude<NewsSourceType, 'GDELT'>): IngestNews[] {
  const document = parser.parse(xml) as Record<string, any>;
  const rssItems = array(document.rss?.channel?.item);
  const atomEntries = array(document.feed?.entry);
  const entries = rssItems.length ? rssItems : atomEntries;
  return entries.flatMap((entry: Record<string, unknown>) => {
    const title = scalar(entry.title);
    const linkValue = entry.link;
    const link = typeof linkValue === 'object' && linkValue !== null ? scalar((Array.isArray(linkValue) ? linkValue[0] : linkValue as Record<string, unknown>)['@_href']) : scalar(linkValue);
    const publishedAt = validDate(entry.pubDate ?? entry.published ?? entry.updated);
    if (!title || !link || !publishedAt) return [];
    return [{ source, sourceType, title, body: scalar(entry.description ?? entry.summary ?? entry.content), url: link, language: scalar(entry.language) || 'en', publishedAt, rawPayload: entry }];
  });
}

function gdeltDate(value: unknown): string | null {
  const raw = scalar(value);
  const match = /^(\d{4})(\d{2})(\d{2})T?(\d{2})(\d{2})(\d{2})?Z?$/.exec(raw);
  if (match) return new Date(`${match[1]}-${match[2]}-${match[3]}T${match[4]}:${match[5]}:${match[6] ?? '00'}Z`).toISOString();
  return validDate(raw);
}

async function collectGdelt(): Promise<CollectedItems> {
  const disabled = newsSourceSkipReason(bool('GDELT_ENABLED', true));
  if (disabled) return { items: [], skipped: disabled };
  if (gdeltBackoff.nextAttemptAt > Date.now()) return { items: [], skipped: `SOURCE_BACKOFF_UNTIL_${new Date(gdeltBackoff.nextAttemptAt).toISOString()}` };
  const query = process.env.GDELT_QUERY ?? '(dollar OR USD OR euro OR EUR OR "Federal Reserve" OR ECB OR inflation OR "interest rates" OR gold OR "geopolitical risk" OR war OR "central bank")';
  const url = `https://api.gdeltproject.org/api/v2/doc/doc?query=${encodeURIComponent(query)}&mode=artlist&format=json&maxrecords=50&timespan=1h`;
  let backoffScheduled = false;
  try {
    const response = await fetch(url, { headers: { accept: 'application/json' }, signal: AbortSignal.timeout(25_000) });
    if (!response.ok) {
      const retryAt = scheduleGdeltBackoff(response.headers.get('retry-after'));
      backoffScheduled = true;
      throw new Error(`GDELT_HTTP_${response.status}_BACKOFF_UNTIL_${new Date(retryAt).toISOString()}`);
    }
    const payload = await response.json() as { articles?: Array<Record<string, unknown>> };
    resetGdeltBackoff();
    return { items: (payload.articles ?? []).flatMap((article) => {
      const title = scalar(article.title); const itemUrl = scalar(article.url); const publishedAt = gdeltDate(article.seendate);
      if (!title || !itemUrl || !publishedAt) return [];
      return [{ source: scalar(article.domain) || 'GDELT', sourceType: 'GDELT' as const, title, body: scalar(article.socialimage ? '' : article.excerpt), url: itemUrl, language: scalar(article.language) || 'und', publishedAt, rawPayload: article }];
    }) };
  } catch (error) {
    if (!backoffScheduled) scheduleGdeltBackoff(null);
    throw error;
  }
}

async function collectRss(url: string, source: string, sourceType: Exclude<NewsSourceType, 'GDELT'>, enabled: boolean): Promise<CollectedItems> {
  const skipped = newsSourceSkipReason(enabled, url);
  if (skipped) return { items: [], skipped };
  const response = await fetch(url, { headers: { accept: 'application/rss+xml, application/atom+xml, application/xml, text/xml' }, signal: AbortSignal.timeout(25_000) });
  if (!response.ok) throw new Error(`${sourceType}_HTTP_${response.status}`);
  return { items: parseRss(await response.text(), source, sourceType) };
}

async function persist(source: string, items: IngestNews[], skipped?: string): Promise<PersistResult> {
  const result: PersistResult = { source, fetched: items.length, inserted: 0, duplicates: 0, aiAnalyzed: 0, errors: [], createdItems: [], ...(skipped ? { skipped } : {}) };
  for (const item of items) {
    try { const outcome = await ingest(item); if (outcome.status === 'created') { result.inserted += 1; result.createdItems.push(item); } else result.duplicates += 1; }
    catch (error) { result.errors.push(error instanceof Error ? error.message : 'INGEST_ERROR'); }
  }
  return result;
}

export async function collectNews(): Promise<CollectorResult[]> {
  const jobs: Array<Promise<PersistResult>> = [
    collectGdelt().then((result) => persist('GDELT', result.items, result.skipped)),
    collectRss(process.env.FED_RSS_URL ?? 'https://www.federalreserve.gov/feeds/press_all.xml', 'Federal Reserve', 'FED_RSS', bool('FED_RSS_ENABLED', true)).then((result) => persist('FED_RSS', result.items, result.skipped)),
    collectRss(process.env.BOE_RSS_URL ?? '', 'Bank of England', 'BOE_RSS', bool('BOE_RSS_ENABLED', true)).then((result) => persist('BOE_RSS', result.items, result.skipped)),
    collectRss(process.env.ECB_RSS_URL ?? '', 'European Central Bank', 'ECB_RSS', bool('ECB_RSS_ENABLED', true)).then((result) => persist('ECB_RSS', result.items, result.skipped))
  ];
  const settled = await Promise.allSettled(jobs);
  const results = settled.map((entry, index): PersistResult => entry.status === 'fulfilled' ? entry.value : ({ source: ['GDELT', 'FED_RSS', 'BOE_RSS', 'ECB_RSS'][index], fetched: 0, inserted: 0, duplicates: 0, aiAnalyzed: 0, errors: [entry.reason instanceof Error ? entry.reason.message : 'COLLECTOR_ERROR'], createdItems: [] }));
  const scraped = await collectApprovedWebSources();
  for (const result of scraped) {
    const persisted = await persist(result.source, result.items.map((item) => ({ ...item, sourceType: 'OTHER' as const })));
    persisted.errors.push(...result.errors);
    if (result.skipped) persisted.skipped = result.skipped;
    results.push(persisted);
  }
  // The API owns provider selection. It can use the configured external
  // provider, the local multilingual model, or conservative local rules.
  // Requiring an external key here used to bypass both local fallbacks.
  if (newsAnalysisEnabled()) {
    const configuredMaximum = Number.parseInt(process.env.AI_NEWS_ANALYSIS_MAX_PER_CYCLE ?? '10', 10);
    const maximum = Number.isFinite(configuredMaximum) ? Math.max(0, configuredMaximum) : 10;
    for (const item of results.flatMap((result) => result.createdItems).slice(0, maximum)) {
      const owner = results.find((result) => result.createdItems.includes(item));
      try { await analyze(item); if (owner) owner.aiAnalyzed += 1; }
      catch (error) { if (owner) owner.errors.push(error instanceof Error ? error.message : 'AI_ANALYSIS_ERROR'); }
    }

    const backfillLimit = Math.max(0, Math.min(100, Number.parseInt(process.env.AI_NEWS_BACKFILL_LIMIT ?? '0', 10) || 0));
    const recurringBackfill = bool('AI_NEWS_BACKFILL_EVERY_CYCLE', true);
    if ((recurringBackfill || !farsiBackfillAttempted) && backfillLimit > 0) {
      farsiBackfillAttempted = true;
      try {
        const response = await fetch(`${(process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '')}/v1/ai/news/backfill?limit=${backfillLimit}`, { method: 'POST', headers: { 'x-internal-secret': internalSecret() }, signal: AbortSignal.timeout(Math.max(60_000, backfillLimit * 20_000)) });
        if (!response.ok) throw new Error(`AI_BACKFILL_HTTP_${response.status}`);
        console.info(JSON.stringify({ service: 'workers', event: 'farsi_news_backfill_completed', result: await response.json().catch(() => null) }));
      } catch (error) {
        console.error(JSON.stringify({ service: 'workers', event: 'farsi_news_backfill_failed', error: error instanceof Error ? error.message : 'AI_BACKFILL_ERROR' }));
      }
    }
  }
  return results.map(({ createdItems: _createdItems, ...result }) => result);
}

import 'server-only';

import { readFile } from 'node:fs/promises';
import { isAbsolute, resolve } from 'node:path';
import {
  buildBoundedFastOpportunityTelemetry,
  parseHistoricalFastOpportunitySnapshot,
  type BoundedFastOpportunityPage,
  type HistoricalFastOpportunityTelemetry
} from './historical-fast-opportunity';
import { internalApiConnection } from './server-control';

type ApiEnvelope<T> = { success?: boolean; data?: T; error?: string | null };

type CacheEntry = {
  expiresAt: number;
  value: HistoricalFastOpportunityTelemetry | null;
};

let cache: CacheEntry | null = null;
const CACHE_TTL_MS = 60_000;
const FALLBACK_NULL_TTL_MS = 15_000;

const integer = (value: string | undefined, fallback: number, minimum: number, maximum: number): number => {
  const parsed = Number.parseInt(value ?? '', 10);
  return Math.max(minimum, Math.min(maximum, Number.isFinite(parsed) ? parsed : fallback));
};

const snapshotCandidates = (): string[] => {
  const configured = process.env.FAST_OPPORTUNITY_CENSUS_SNAPSHOT_PATH
    ?? 'storage/runtime/fast-opportunity-census.snapshot.json';
  if (isAbsolute(configured)) return [resolve(configured)];
  return [...new Set([
    resolve(process.cwd(), configured),
    resolve(process.cwd(), '..', configured),
    resolve(process.cwd(), '..', '..', configured),
    resolve(__dirname, '../../..', configured)
  ])];
};

async function readDurableSnapshot(): Promise<HistoricalFastOpportunityTelemetry | null> {
  for (const path of snapshotCandidates()) {
    try {
      const parsed = JSON.parse(await readFile(path, 'utf8')) as unknown;
      const telemetry = parseHistoricalFastOpportunitySnapshot(parsed, 'worker_snapshot');
      if (telemetry) return telemetry;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') continue;
      // A torn or invalid snapshot is never partially trusted. The bounded API
      // collector below is the safe fallback for this refresh.
    }
  }
  return null;
}

async function fetchBoundedFallback(): Promise<HistoricalFastOpportunityTelemetry | null> {
  const { baseUrl, secret } = internalApiConnection();
  if (!secret) return null;
  const pageLimit = integer(process.env.DASHBOARD_FAST_CENSUS_PAGE_LIMIT, 500, 100, 1_000);
  const maximumPages = integer(process.env.DASHBOARD_FAST_CENSUS_MAX_PAGES, 2, 1, 5);
  const symbol = (process.env.DASHBOARD_FAST_CENSUS_SYMBOL ?? 'XAUUSD').trim().toUpperCase();
  const asOf = new Date().toISOString();
  const pages: BoundedFastOpportunityPage[] = [];
  let cursor: string | null = null;
  for (let index = 0; index < maximumPages; index += 1) {
    const query = new URLSearchParams({ symbol, limit: String(pageLimit), asOf });
    if (cursor) query.set('cursor', cursor);
    let response: Response;
    try {
      response = await fetch(`${baseUrl}/v1/research/datasets/fast-opportunity-census?${query.toString()}`, {
        headers: { accept: 'application/json', 'x-internal-secret': secret },
        cache: 'no-store',
        signal: AbortSignal.timeout(15_000)
      });
    } catch {
      break;
    }
    const envelope = await response.json().catch(() => null) as ApiEnvelope<BoundedFastOpportunityPage> | null;
    if (!response.ok || envelope?.success !== true || !envelope.data) break;
    const page = envelope.data;
    pages.push(page);
    const pageMeta = page.page && typeof page.page === 'object'
      ? page.page as Record<string, unknown>
      : {};
    if (pageMeta.hasMore !== true) break;
    const nextCursor = typeof pageMeta.nextCursor === 'string' ? pageMeta.nextCursor : null;
    if (!nextCursor || nextCursor === cursor) break;
    cursor = nextCursor;
  }
  return buildBoundedFastOpportunityTelemetry(pages);
}

/**
 * Reads the durable aggregate-only census first. HTTP fallback is deliberately
 * bounded, fixed-asOf and cached so a 30-second UI poll never scans history.
 */
export async function getHistoricalFastOpportunityTelemetry(): Promise<HistoricalFastOpportunityTelemetry | null> {
  const now = Date.now();
  if (cache && cache.expiresAt > now) return cache.value;
  const value = await readDurableSnapshot() ?? await fetchBoundedFallback();
  cache = { value, expiresAt: now + (value ? CACHE_TTL_MS : FALLBACK_NULL_TTL_MS) };
  return value;
}


import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';

export type ScrapedNewsItem = { source: string; title: string; body?: string; url: string; language?: string; publishedAt: string; rawPayload: Record<string, unknown> };
export type ScrapeResult = { source: string; items: ScrapedNewsItem[]; errors: string[]; skipped?: string };

type ScrapeSource = {
  id: string;
  enabled: boolean;
  ownerPermissionConfirmed: boolean;
  termsApprovalReference: string;
  source: string;
  url: string;
  itemSelector: string;
  titleSelector?: string;
  urlSelector?: string;
  dateSelector: string;
  bodySelector?: string;
  language?: string;
};
type ScrapeManifest = { sources: ScrapeSource[] };
type RobotsPolicy = { fetchedAt: number; allowAll: boolean; disallow: string[] };

const robotsCache = new Map<string, RobotsPolicy>();
const lastFetchedAt = new Map<string, number>();
const hardBlockedDomains = new Set(['forexfactory.com']);
const truthy = (name: string): boolean => (process.env[name] ?? 'false').toLowerCase() === 'true';
const asArray = (value: string | undefined): string[] => (value ?? '').split(',').map((item) => item.trim().toLowerCase()).filter(Boolean);
const hostMatches = (host: string, domain: string): boolean => host === domain || host.endsWith(`.${domain}`);
const scalar = (value: string | undefined): string => (value ?? '').replace(/\s+/g, ' ').trim();
const parseDate = (value: string): string | null => { const date = new Date(value); return Number.isNaN(date.getTime()) ? null : date.toISOString(); };
const decodeHtml = (value: string): string => value.replace(/&nbsp;/gi, ' ').replace(/&amp;/gi, '&').replace(/&quot;/gi, '"').replace(/&#39;|&apos;/gi, "'").replace(/&lt;/gi, '<').replace(/&gt;/gi, '>');
const stripTags = (value: string): string => scalar(decodeHtml(value.replace(/<[^>]*>/g, ' ')));

type SimpleSelector = { tag: string; className?: string };
function parseSimpleSelector(value: string): SimpleSelector | null {
  const match = /^(?<tag>[a-z][\w-]*)?(?:\.(?<className>[\w-]+))?$/i.exec(value.trim());
  if (!match?.groups || (!match.groups.tag && !match.groups.className)) return null;
  return { tag: match.groups.tag?.toLowerCase() ?? '[a-z][\\w-]*', className: match.groups.className };
}
function findElements(html: string, selector: string): Array<{ attributes: string; body: string }> {
  const token = selector.trim().split(/\s+/).at(-1);
  const parsed = token ? parseSimpleSelector(token) : null;
  if (!parsed) return [];
  const expression = new RegExp(`<(?<tag>${parsed.tag})\\b(?<attributes>[^>]*)>(?<body>[\\s\\S]*?)<\\/\\k<tag>\\s*>`, 'gi');
  const elements: Array<{ attributes: string; body: string }> = [];
  for (const match of html.matchAll(expression)) {
    const attributes = match.groups?.attributes ?? '';
    if (parsed.className && !new RegExp(`\\b${parsed.className}\\b`, 'i').test((/class=["']([^"']*)["']/i.exec(attributes)?.[1]) ?? '')) continue;
    elements.push({ attributes, body: match.groups?.body ?? '' });
  }
  return elements;
}
function firstElement(html: string, selector: string): { attributes: string; body: string } | null { return findElements(html, selector)[0] ?? null; }
function href(attributes: string): string { return scalar(/href=["']([^"']+)["']/i.exec(attributes)?.[1]); }

function allowedDomain(host: string): boolean {
  const blocked = new Set([...hardBlockedDomains, ...asArray(process.env.WEB_SCRAPE_BLOCKED_DOMAINS)]);
  if ([...blocked].some((domain) => hostMatches(host, domain))) return false;
  const allowed = asArray(process.env.WEB_SCRAPE_ALLOWED_DOMAINS);
  return allowed.length > 0 && allowed.some((domain) => hostMatches(host, domain));
}

async function robotsPolicy(url: URL, userAgent: string): Promise<RobotsPolicy> {
  const origin = url.origin;
  const cached = robotsCache.get(origin);
  if (cached && Date.now() - cached.fetchedAt < 24 * 60 * 60 * 1000) return cached;
  const robotsUrl = new URL('/robots.txt', origin).toString();
  const response = await fetch(robotsUrl, { headers: { 'user-agent': userAgent }, signal: AbortSignal.timeout(15_000) });
  if (response.status === 404) { const policy = { fetchedAt: Date.now(), allowAll: true, disallow: [] }; robotsCache.set(origin, policy); return policy; }
  if (!response.ok) throw new Error(`ROBOTS_HTTP_${response.status}`);
  const lines = (await response.text()).split(/\r?\n/);
  let applies = false;
  let hasSpecificGroup = false;
  const disallow: string[] = [];
  const normalizedAgent = userAgent.toLowerCase();
  for (const original of lines) {
    const line = original.replace(/#.*/, '').trim();
    const separator = line.indexOf(':');
    if (separator < 0) continue;
    const key = line.slice(0, separator).trim().toLowerCase();
    const value = line.slice(separator + 1).trim();
    if (key === 'user-agent') {
      const agent = value.toLowerCase();
      applies = agent === '*' || normalizedAgent.includes(agent);
      if (agent !== '*' && applies) hasSpecificGroup = true;
      continue;
    }
    if (key === 'disallow' && applies && value) disallow.push(value);
  }
  const policy = { fetchedAt: Date.now(), allowAll: !hasSpecificGroup && disallow.length === 0, disallow };
  robotsCache.set(origin, policy);
  return policy;
}

function pathAllowed(path: string, policy: RobotsPolicy): boolean {
  if (policy.allowAll) return true;
  return !policy.disallow.some((rule) => rule === '/' || (rule.endsWith('$') ? path === rule.slice(0, -1) : path.startsWith(rule)));
}

async function loadManifest(): Promise<ScrapeManifest> {
  const configuredPath = process.env.WEB_SCRAPE_MANIFEST_PATH ?? './config/scrape-sources.json';
  const candidates = [resolve(process.cwd(), configuredPath), resolve(process.cwd(), '..', '..', configuredPath)];
  const path = candidates.find((candidate) => existsSync(candidate)) ?? candidates[0];
  const raw = await readFile(path, 'utf8');
  const parsed = JSON.parse(raw) as unknown;
  if (!parsed || typeof parsed !== 'object' || !Array.isArray((parsed as ScrapeManifest).sources)) throw new Error('SCRAPE_MANIFEST_INVALID');
  return parsed as ScrapeManifest;
}

async function scrapeSource(source: ScrapeSource): Promise<ScrapeResult> {
  if (!source.enabled) return { source: source.id, items: [], errors: [], skipped: 'SOURCE_DISABLED' };
  if (!source.ownerPermissionConfirmed || !source.termsApprovalReference.trim()) return { source: source.id, items: [], errors: [], skipped: 'OWNER_PERMISSION_NOT_CONFIRMED' };
  const target = new URL(source.url);
  if (target.protocol !== 'https:' || !allowedDomain(target.hostname.toLowerCase())) return { source: source.id, items: [], errors: [], skipped: 'DOMAIN_NOT_ALLOWLISTED_OR_BLOCKED' };
  const minInterval = Math.max(60, Number.parseInt(process.env.WEB_SCRAPE_MIN_INTERVAL_SECONDS ?? '900', 10) || 900) * 1_000;
  if ((lastFetchedAt.get(source.id) ?? 0) + minInterval > Date.now()) return { source: source.id, items: [], errors: [], skipped: 'RATE_LIMITED' };
  const userAgent = process.env.WEB_SCRAPE_USER_AGENT ?? 'forex-ai-trader-research-bot/0.1 (+contact-required)';
  try {
    const policy = await robotsPolicy(target, userAgent);
    if (!pathAllowed(target.pathname, policy)) return { source: source.id, items: [], errors: [], skipped: 'ROBOTS_DISALLOW' };
    const response = await fetch(target, { headers: { 'user-agent': userAgent, accept: 'text/html,application/xhtml+xml' }, signal: AbortSignal.timeout(25_000) });
    if (!response.ok) return { source: source.id, items: [], errors: [`SCRAPE_HTTP_${response.status}`] };
    lastFetchedAt.set(source.id, Date.now());
    const html = await response.text();
    const maximum = Math.max(1, Math.min(50, Number.parseInt(process.env.WEB_SCRAPE_MAX_ITEMS_PER_SOURCE ?? '20', 10) || 20));
    const items: ScrapedNewsItem[] = [];
    for (const root of findElements(html, source.itemSelector)) {
      if (items.length >= maximum) break;
      const titleElement = source.titleSelector ? firstElement(root.body, source.titleSelector) : null;
      const linkElement = source.urlSelector ? firstElement(root.body, source.urlSelector) : firstElement(root.body, 'a');
      const dateElement = firstElement(root.body, source.dateSelector);
      const title = titleElement ? stripTags(titleElement.body) : stripTags(root.body);
      const itemHref = linkElement ? href(linkElement.attributes) : '';
      const date = dateElement ? parseDate(scalar(/datetime=["']([^"']+)["']/i.exec(dateElement.attributes)?.[1]) || stripTags(dateElement.body)) : null;
      if (!title || !itemHref || !date) continue;
      let articleUrl: string;
      try { articleUrl = new URL(itemHref, target).toString(); } catch { continue; }
      const bodyElement = source.bodySelector ? firstElement(root.body, source.bodySelector) : null;
      const body = bodyElement ? stripTags(bodyElement.body) : undefined;
      items.push({ source: source.source, title, body, url: articleUrl, language: source.language ?? 'und', publishedAt: date, rawPayload: { scraperSourceId: source.id, listingUrl: target.toString(), termsApprovalReference: source.termsApprovalReference } });
    }
    return { source: source.id, items, errors: [] };
  } catch (error) { return { source: source.id, items: [], errors: [error instanceof Error ? error.message : 'SCRAPE_ERROR'] }; }
}

export async function collectApprovedWebSources(): Promise<ScrapeResult[]> {
  if (!truthy('WEB_SCRAPING_ENABLED')) return [];
  try { return Promise.all((await loadManifest()).sources.map(scrapeSource)); }
  catch (error) { return [{ source: 'web-scraper', items: [], errors: [error instanceof Error ? error.message : 'MANIFEST_ERROR'] }]; }
}

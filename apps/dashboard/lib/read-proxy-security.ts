type QueryRule =
  | { kind: 'literal'; value: string }
  | { kind: 'integer'; minimum: number; maximum: number };

type EndpointRule = {
  query: Readonly<Record<string, QueryRule>>;
  required: readonly string[];
};

export type ReadProxyValidation =
  | { ok: true; target: string }
  | { ok: false; status: 400 | 404 | 405; error: string };

const noQuery: EndpointRule = { query: {}, required: [] };
const compactQuery: EndpointRule = {
  query: { compact: { kind: 'literal', value: 'true' } },
  required: ['compact']
};
const limit = (maximum: number): EndpointRule => ({
  query: { limit: { kind: 'integer', minimum: 1, maximum } },
  required: ['limit']
});

/**
 * Browser telemetry is intentionally restricted to the exact public reads the
 * dashboard uses. Adding an API mutation later does not accidentally expose it
 * through the remote dashboard: it must first be reviewed and added here as a
 * GET-only read.
 */
const allowedEndpoints = new Map<string, EndpointRule>([
  ['v1/system/status', noQuery],
  ['v1/models/status', noQuery],
  ['v1/models/recent', {
    query: {
      compact: { kind: 'literal', value: 'true' },
      limit: { kind: 'integer', minimum: 1, maximum: 100 }
    },
    required: ['compact', 'limit']
  }],
  ['v1/models/feedback', compactQuery],
  ['v1/execution/status', noQuery],
  ['v1/execution/viewer', {
    query: { candles: { kind: 'integer', minimum: 60, maximum: 500 } },
    required: ['candles']
  }],
  ['v1/reports/overview', noQuery],
  ['v1/reports/decision-learning', noQuery],
  ['v1/reports/signals', limit(100)],
  ['v1/reports/risk', compactQuery],
  ['v1/reports/paper', noQuery],
  ['v1/reports/news', limit(100)],
  ['v1/reports/news-clusters', limit(100)],
  ['v1/reports/economic-events', limit(100)],
  ['v1/reports/language-learning', limit(100)],
  ['v1/research/status', compactQuery],
  ['v1/health', noQuery],
  ['v1/agents/status', noQuery],
  ['v1/models/fast-scalp/status', noQuery],
  ['v1/models/unified-market/status', compactQuery],
  ['v1/models/unified-market/analytics', limit(240)],
  ['v1/models/unified-market/progress', limit(60)]
]);

const safeSegment = /^[a-z0-9][a-z0-9-]*$/;

export function validateReadProxyRequest(
  method: string,
  pathSegments: readonly string[],
  searchParams: URLSearchParams
): ReadProxyValidation {
  if (method.toUpperCase() !== 'GET') {
    return { ok: false, status: 405, error: 'READ_PROXY_METHOD_NOT_ALLOWED' };
  }
  if (pathSegments.length === 0 || pathSegments.some((segment) => !safeSegment.test(segment))) {
    return { ok: false, status: 400, error: 'READ_PROXY_PATH_INVALID' };
  }

  const endpoint = pathSegments.join('/');
  const rule = allowedEndpoints.get(endpoint);
  if (!rule) return { ok: false, status: 404, error: 'READ_PROXY_ENDPOINT_NOT_ALLOWED' };

  const canonical = new URLSearchParams();
  const seen = new Set<string>();
  for (const [key, value] of searchParams.entries()) {
    if (seen.has(key)) return { ok: false, status: 400, error: 'READ_PROXY_QUERY_DUPLICATED' };
    seen.add(key);
    const queryRule = rule.query[key];
    if (!queryRule) return { ok: false, status: 400, error: 'READ_PROXY_QUERY_NOT_ALLOWED' };
    if (queryRule.kind === 'literal') {
      if (value !== queryRule.value) return { ok: false, status: 400, error: 'READ_PROXY_QUERY_INVALID' };
    } else {
      if (!/^(?:0|[1-9]\d*)$/.test(value)) return { ok: false, status: 400, error: 'READ_PROXY_QUERY_INVALID' };
      const parsed = Number(value);
      if (!Number.isSafeInteger(parsed) || parsed < queryRule.minimum || parsed > queryRule.maximum) {
        return { ok: false, status: 400, error: 'READ_PROXY_QUERY_OUT_OF_RANGE' };
      }
    }
    canonical.append(key, value);
  }
  if (rule.required.some((key) => !seen.has(key))) {
    return { ok: false, status: 400, error: 'READ_PROXY_QUERY_REQUIRED' };
  }

  const query = canonical.toString();
  return { ok: true, target: `/${endpoint}${query ? `?${query}` : ''}` };
}

/** Build from a server-owned base only. The validated relative target can
 * never replace the configured scheme, credentials, host, or port. */
export function buildFixedApiTarget(baseUrl: string, target: string): URL | null {
  try {
    const base = new URL(baseUrl);
    if ((base.protocol !== 'http:' && base.protocol !== 'https:')
      || base.username || base.password || base.search || base.hash) return null;
    if (!target.startsWith('/v1/') || target.startsWith('//')) return null;
    const prefix = base.pathname.replace(/\/+$/, '');
    const result = new URL(`${prefix}${target}`, base.origin);
    return result.origin === base.origin ? result : null;
  } catch {
    return null;
  }
}

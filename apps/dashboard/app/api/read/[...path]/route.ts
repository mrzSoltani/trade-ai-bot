import { NextRequest, NextResponse } from 'next/server';
import { buildFixedApiTarget, validateReadProxyRequest } from '../../../../lib/read-proxy-security';
import { internalApiConnection } from '../../../../lib/server-control';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

type RouteContext = { params: Promise<{ path: string[] }> };

function errorResponse(error: string, status: number): NextResponse {
  return NextResponse.json(
    { success: false, data: null, error },
    {
      status,
      headers: {
        'cache-control': 'no-store, max-age=0',
        'x-content-type-options': 'nosniff'
      }
    }
  );
}

/**
 * Same-origin, GET-only telemetry bridge. Client headers, cookies and request
 * bodies are deliberately not forwarded. The upstream host is server-owned,
 * while path and query are checked against an exact allowlist.
 */
export async function GET(request: NextRequest, context: RouteContext): Promise<NextResponse> {
  const { path } = await context.params;
  const validation = validateReadProxyRequest(request.method, path, request.nextUrl.searchParams);
  if (!validation.ok) return errorResponse(validation.error, validation.status);

  const { baseUrl } = internalApiConnection();
  const upstream = buildFixedApiTarget(baseUrl, validation.target);
  if (!upstream) return errorResponse('READ_PROXY_UPSTREAM_CONFIGURATION_INVALID', 503);

  try {
    const response = await fetch(upstream, {
      method: 'GET',
      headers: { accept: 'application/json' },
      cache: 'no-store',
      redirect: 'error',
      signal: AbortSignal.timeout(30_000)
    });
    const contentType = response.headers.get('content-type')?.toLowerCase() ?? '';
    if (!contentType.startsWith('application/json')) {
      response.body?.cancel().catch(() => undefined);
      return errorResponse('READ_PROXY_UPSTREAM_NOT_JSON', 502);
    }
    return new NextResponse(response.body, {
      status: response.status,
      headers: {
        'content-type': contentType,
        'cache-control': 'no-store, max-age=0',
        'x-content-type-options': 'nosniff',
        'referrer-policy': 'no-referrer'
      }
    });
  } catch {
    return errorResponse('READ_PROXY_UPSTREAM_UNAVAILABLE', 503);
  }
}


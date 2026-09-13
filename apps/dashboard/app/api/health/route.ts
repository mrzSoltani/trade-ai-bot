import { NextResponse } from 'next/server';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

/**
 * Lightweight process-readiness probe. The dashboard page intentionally
 * loads Mongo-backed research telemetry after hydration, so startup must not
 * treat that expensive report as the web server's health signal.
 */
export function GET(): NextResponse {
  return NextResponse.json(
    { status: 'ok', service: 'dashboard', timestamp: new Date().toISOString() },
    { headers: { 'cache-control': 'no-store, max-age=0' } }
  );
}

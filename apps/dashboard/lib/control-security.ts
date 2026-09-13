import { createHmac, randomBytes, timingSafeEqual } from 'node:crypto';
import type { ControlActionName } from './control-contract';

type ActionTokenPayload = {
  action: ControlActionName;
  expiresAt: number;
  nonce: string;
};

function digest(value: string): Buffer {
  return createHmac('sha256', 'forex-ai-dashboard-control-comparison-v1').update(value, 'utf8').digest();
}

export function constantTimeSecretEqual(received: string, expected: string): boolean {
  if (!received || !expected) return false;
  return timingSafeEqual(digest(received), digest(expected));
}

export function isOriginAllowed(origin: string | null, allowedOrigins: Iterable<string>): boolean {
  if (!origin) return false;
  let normalized: string;
  try { normalized = new URL(origin).origin; }
  catch { return false; }
  for (const candidate of allowedOrigins) {
    try {
      if (new URL(candidate).origin === normalized) return true;
    } catch {
      // Ignore malformed server configuration instead of widening access.
    }
  }
  return false;
}

export function createCsrfToken(): string {
  return randomBytes(32).toString('base64url');
}

export function verifyCsrfToken(cookieValue: string | undefined, headerValue: string | null): boolean {
  return Boolean(cookieValue && headerValue && constantTimeSecretEqual(headerValue, cookieValue));
}

function sign(encodedPayload: string, secret: string): string {
  return createHmac('sha256', secret).update(encodedPayload, 'utf8').digest('base64url');
}

export function createActionPreviewToken(
  action: ControlActionName,
  secret: string,
  now = Date.now(),
  lifetimeMs = 2 * 60_000
): { token: string; expiresAt: string } {
  const payload: ActionTokenPayload = {
    action,
    expiresAt: now + lifetimeMs,
    nonce: randomBytes(18).toString('base64url')
  };
  const encoded = Buffer.from(JSON.stringify(payload), 'utf8').toString('base64url');
  return { token: `${encoded}.${sign(encoded, secret)}`, expiresAt: new Date(payload.expiresAt).toISOString() };
}

export function verifyActionPreviewToken(
  token: string,
  expectedAction: ControlActionName,
  secret: string,
  now = Date.now()
): boolean {
  if (!token || !secret) return false;
  const [encoded, signature, extra] = token.split('.');
  if (!encoded || !signature || extra !== undefined) return false;
  const expectedSignature = sign(encoded, secret);
  if (!constantTimeSecretEqual(signature, expectedSignature)) return false;
  try {
    const payload = JSON.parse(Buffer.from(encoded, 'base64url').toString('utf8')) as Partial<ActionTokenPayload>;
    return payload.action === expectedAction
      && typeof payload.expiresAt === 'number'
      && Number.isFinite(payload.expiresAt)
      && payload.expiresAt > now
      && typeof payload.nonce === 'string'
      && payload.nonce.length >= 16;
  } catch {
    return false;
  }
}

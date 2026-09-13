import { NextRequest, NextResponse } from 'next/server';
import type {
  ActionPreview,
  ControlActionName,
  ControlErrorResponse,
  ControlMutationResponse,
  ControlReadResponse
} from '../../../../lib/control-contract';
import {
  constantTimeSecretEqual,
  createActionPreviewToken,
  createCsrfToken,
  isOriginAllowed,
  verifyActionPreviewToken,
  verifyCsrfToken
} from '../../../../lib/control-security';
import {
  cancelSettingIntent,
  confirmSettingIntent,
  configuredDashboardOrigin,
  createSettingIntent,
  dashboardActionSigningSecret,
  dashboardControlState,
  DashboardControlError,
  readSettingsDashboard,
  requestControlAction,
  validateDashboardPin
} from '../../../../lib/server-control';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const csrfCookieName = 'forex_ai_dashboard_csrf';
const actionPreviewCookieName = 'forex_ai_action_preview';
const allowedActions = new Set<ControlActionName>(['standard_training', 'news_language_training', 'fast_scalp_training', 'rl_training', 'feedback_label']);
const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

type MutationBody = {
  operation?: unknown;
  pin?: unknown;
  key?: unknown;
  proposedValue?: unknown;
  reason?: unknown;
  intentId?: unknown;
  action?: unknown;
  previewToken?: unknown;
};

function secureRequest(request: NextRequest): boolean {
  return request.nextUrl.protocol === 'https:' || request.headers.get('x-forwarded-proto') === 'https';
}

function allowedOrigins(request: NextRequest): Set<string> {
  const values = new Set<string>([request.nextUrl.origin]);
  const configured = configuredDashboardOrigin();
  if (configured) values.add(configured);
  const host = request.headers.get('x-forwarded-host') ?? request.headers.get('host');
  const protocol = request.headers.get('x-forwarded-proto') ?? request.nextUrl.protocol.replace(':', '');
  if (host && (protocol === 'http' || protocol === 'https')) values.add(`${protocol}://${host}`);
  return values;
}

function errorResponse(error: string, status: number): NextResponse<ControlErrorResponse> {
  return NextResponse.json({ ok: false, error }, { status });
}

function apiError(error: unknown): NextResponse<ControlErrorResponse> {
  if (error instanceof DashboardControlError) return errorResponse(error.message, Math.max(400, Math.min(599, error.status)));
  return errorResponse('CONTROL_REQUEST_FAILED', 500);
}

function setSecurityCookie(response: NextResponse, name: string, value: string, request: NextRequest, maxAge: number): void {
  response.cookies.set(name, value, {
    httpOnly: true,
    sameSite: 'strict',
    secure: secureRequest(request),
    path: '/api/control/settings',
    maxAge
  });
}

export async function GET(request: NextRequest): Promise<NextResponse<ControlReadResponse | ControlErrorResponse>> {
  try {
    const data = await readSettingsDashboard();
    const csrfToken = createCsrfToken();
    const response = NextResponse.json<ControlReadResponse>({ ok: true, csrfToken, data }, {
      headers: { 'cache-control': 'no-store, max-age=0' }
    });
    setSecurityCookie(response, csrfCookieName, csrfToken, request, 30 * 60);
    return response;
  } catch (error) {
    return apiError(error);
  }
}

export async function POST(request: NextRequest): Promise<NextResponse<ControlMutationResponse | ControlErrorResponse>> {
  const contentLength = Number.parseInt(request.headers.get('content-length') ?? '0', 10);
  if (Number.isFinite(contentLength) && contentLength > 8_192) return errorResponse('REQUEST_TOO_LARGE', 413);
  if (!isOriginAllowed(request.headers.get('origin'), allowedOrigins(request))) return errorResponse('ORIGIN_NOT_ALLOWED', 403);
  if (!verifyCsrfToken(request.cookies.get(csrfCookieName)?.value, request.headers.get('x-csrf-token'))) {
    return errorResponse('CSRF_VALIDATION_FAILED', 403);
  }
  const control = dashboardControlState();
  if (!control.enabled) return errorResponse('DASHBOARD_CONTROL_READ_ONLY', 503);

  let body: MutationBody;
  try { body = await request.json() as MutationBody; }
  catch { return errorResponse('INVALID_JSON_BODY', 400); }
  if (typeof body.pin !== 'string' || body.pin.length > 128 || !validateDashboardPin(body.pin)) {
    return errorResponse('DASHBOARD_PIN_INVALID', 403);
  }
  const operation = typeof body.operation === 'string' ? body.operation : '';
  const reason = typeof body.reason === 'string' ? body.reason.slice(0, 300) : '';

  try {
    if (operation === 'preview_setting') {
      if (typeof body.key !== 'string' || !/^[a-zA-Z][a-zA-Z0-9]{1,79}$/.test(body.key)) return errorResponse('SETTING_KEY_INVALID', 400);
      if (typeof body.proposedValue !== 'boolean' && (typeof body.proposedValue !== 'number' || !Number.isFinite(body.proposedValue))) {
        return errorResponse('SETTING_VALUE_INVALID', 400);
      }
      const result = await createSettingIntent(body.key, body.proposedValue, reason);
      return NextResponse.json({ ok: true, operation, result });
    }

    if (operation === 'confirm_setting' || operation === 'cancel_setting') {
      if (typeof body.intentId !== 'string' || !uuid.test(body.intentId)) return errorResponse('SETTING_INTENT_INVALID', 400);
      const result = operation === 'confirm_setting'
        ? await confirmSettingIntent(body.intentId)
        : await cancelSettingIntent(body.intentId);
      return NextResponse.json({ ok: true, operation, result });
    }

    if (operation === 'preview_action') {
      if (typeof body.action !== 'string' || !allowedActions.has(body.action as ControlActionName)) return errorResponse('CONTROL_ACTION_INVALID', 400);
      const preview = createActionPreviewToken(body.action as ControlActionName, dashboardActionSigningSecret());
      const result: ActionPreview = { action: body.action as ControlActionName, token: preview.token, expiresAt: preview.expiresAt };
      const response = NextResponse.json<ControlMutationResponse>({ ok: true, operation, result });
      setSecurityCookie(response, actionPreviewCookieName, preview.token, request, 2 * 60);
      return response;
    }

    if (operation === 'confirm_action') {
      if (typeof body.action !== 'string' || !allowedActions.has(body.action as ControlActionName)) return errorResponse('CONTROL_ACTION_INVALID', 400);
      if (typeof body.previewToken !== 'string' || body.previewToken.length > 2_048) return errorResponse('ACTION_PREVIEW_INVALID', 400);
      const cookieToken = request.cookies.get(actionPreviewCookieName)?.value;
      if (!cookieToken || !constantTimeSecretEqual(cookieToken, body.previewToken)) return errorResponse('ACTION_PREVIEW_COOKIE_INVALID', 403);
      if (!verifyActionPreviewToken(body.previewToken, body.action as ControlActionName, dashboardActionSigningSecret())) {
        return errorResponse('ACTION_PREVIEW_EXPIRED_OR_INVALID', 409);
      }
      const result = await requestControlAction(body.action as ControlActionName, reason);
      const response = NextResponse.json<ControlMutationResponse>({ ok: true, operation, result });
      response.cookies.set(actionPreviewCookieName, '', { path: '/api/control/settings', maxAge: 0 });
      return response;
    }

    return errorResponse('CONTROL_OPERATION_NOT_ALLOWED', 400);
  } catch (error) {
    return apiError(error);
  }
}

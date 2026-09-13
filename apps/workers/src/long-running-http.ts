import {
  request as httpRequest,
  type ClientRequest,
  type IncomingMessage
} from 'node:http';
import { request as httpsRequest } from 'node:https';

export type LongRunningJsonResponse<T> = {
  statusCode: number;
  body: T;
};

export type LongRunningJsonGetOptions = {
  timeoutMs: number;
  maximumResponseBytes?: number;
  headers?: Record<string, string>;
};

type LongRunningJsonRequestOptions = {
  method: 'GET' | 'POST';
  timeoutMs: number;
  maximumResponseBytes: number;
  headers: Record<string, string | number>;
  requestBody?: string;
};

const codedError = (code: string, cause?: unknown): Error & {
  code: string;
} => Object.assign(
  new Error(code, cause === undefined ? undefined : { cause }),
  { code }
);

/**
 * Node fetch has an internal response-header deadline. A CPU-bound
 * walk-forward fit can exceed it while the server continues working, and a
 * retry would then overlap two training jobs. This client has one explicit
 * end-to-end deadline and no hidden response-header timeout.
 */
function requestLongRunningJson<T>(
  targetUrl: string,
  options: LongRunningJsonRequestOptions
): Promise<LongRunningJsonResponse<T>> {
  const target = new URL(targetUrl);
  if (target.protocol !== 'http:' && target.protocol !== 'https:') {
    return Promise.reject(new Error('LONG_HTTP_PROTOCOL_UNSUPPORTED'));
  }
  const boundedTimeoutMs = Math.max(1_000, Math.floor(options.timeoutMs));
  const boundedResponseBytes = Math.max(
    1_024,
    Math.floor(options.maximumResponseBytes)
  );

  return new Promise((resolve, reject) => {
    let request: ClientRequest | undefined;
    let responseMessage: IncomingMessage | undefined;
    let responseStarted = false;
    let responseEnded = false;
    let settled = false;
    let deadline: NodeJS.Timeout | undefined;
    const finish = (
      error?: Error,
      value?: LongRunningJsonResponse<T>
    ): void => {
      if (settled) return;
      settled = true;
      if (deadline) clearTimeout(deadline);
      if (error) {
        if (responseMessage && !responseMessage.destroyed) responseMessage.destroy();
        if (request && !request.destroyed) request.destroy();
        reject(error);
      }
      else if (value) resolve(value);
      else reject(new Error('LONG_HTTP_RESPONSE_MISSING'));
    };
    const onResponse = (response: IncomingMessage): void => {
      responseStarted = true;
      responseMessage = response;
      const chunks: Buffer[] = [];
      let receivedBytes = 0;
      response.on('data', (chunk: Buffer | string) => {
        const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
        receivedBytes += buffer.length;
        if (receivedBytes > boundedResponseBytes) {
          response.destroy(new Error('LONG_HTTP_RESPONSE_TOO_LARGE'));
          return;
        }
        chunks.push(buffer);
      });
      response.on('error', (error) => finish(error));
      response.on('aborted', () => finish(codedError('LONG_HTTP_RESPONSE_ABORTED')));
      response.on('close', () => {
        if (!responseEnded && !response.complete) {
          finish(codedError('LONG_HTTP_RESPONSE_CLOSED_EARLY'));
        }
      });
      response.on('end', () => {
        if (settled) return;
        responseEnded = true;
        const raw = Buffer.concat(chunks).toString('utf8');
        try {
          finish(undefined, {
            statusCode: response.statusCode ?? 0,
            body: JSON.parse(raw) as T
          });
        } catch (error) {
          finish(codedError('LONG_HTTP_RESPONSE_INVALID_JSON', error));
        }
      });
    };
    const requestOptions = {
      method: options.method,
      headers: options.headers
    };
    request = target.protocol === 'https:'
      ? httpsRequest(target, requestOptions, onResponse)
      : httpRequest(target, requestOptions, onResponse);
    request.on('error', (error) => finish(error));
    request.on('socket', (socket) => {
      // ClientRequest normally forwards transport errors, but the underlying
      // Socket remains an EventEmitter of its own. Keep an explicit listener
      // so a late Windows EOF/reset can never become an unhandled event.
      socket.on('error', (error) => finish(codedError('LONG_HTTP_SOCKET_ERROR', error)));
    });
    request.on('close', () => {
      if (!responseStarted) finish(codedError('LONG_HTTP_REQUEST_CLOSED_EARLY'));
    });
    request.setTimeout(
      boundedTimeoutMs,
      () => request.destroy(codedError('LONG_HTTP_SOCKET_TIMEOUT'))
    );
    deadline = setTimeout(
      () => request.destroy(codedError('LONG_HTTP_TOTAL_TIMEOUT')),
      boundedTimeoutMs
    );
    try {
      request.end(options.requestBody);
    } catch (error) {
      finish(codedError('LONG_HTTP_REQUEST_WRITE_FAILED', error));
    }
  });
}

/**
 * GET a large/slow JSON document without Undici's implicit response-header
 * deadline. The caller owns the explicit end-to-end timeout and response-size
 * budget. This is used for CPU-bound research dataset construction, where the
 * API may legitimately spend several minutes before emitting headers.
 */
export function getLongRunningJson<T>(
  targetUrl: string,
  options: LongRunningJsonGetOptions
): Promise<LongRunningJsonResponse<T>> {
  return requestLongRunningJson<T>(targetUrl, {
    method: 'GET',
    timeoutMs: options.timeoutMs,
    maximumResponseBytes: options.maximumResponseBytes
      ?? 512 * 1024 * 1024,
    headers: {
      ...(options.headers ?? {}),
      accept: 'application/json',
      connection: 'close'
    }
  });
}

export function postLongRunningJson<T>(
  targetUrl: string,
  payload: unknown,
  timeoutMs: number,
  maximumResponseBytes = 16 * 1024 * 1024
): Promise<LongRunningJsonResponse<T>> {
  const requestBody = JSON.stringify(payload);
  return requestLongRunningJson<T>(targetUrl, {
    method: 'POST',
    timeoutMs,
    maximumResponseBytes,
    requestBody,
    headers: {
      'content-type': 'application/json',
      'content-length': Buffer.byteLength(requestBody),
      connection: 'close'
    }
  });
}

import {
  postLongRunningJson,
  type LongRunningJsonResponse
} from './long-running-http';

type TrainingHealth = {
  trainingBusy?: boolean;
};

type TrainingErrorBody = {
  detail?: unknown;
};

export type LongRunningTrainingOptions = {
  timeoutMs: number;
  maximumResponseBytes?: number;
  /**
   * A stable run_id lets the model-training service return its completed
   * cached result after the original client socket was lost.
   */
  idempotent?: boolean;
  transportRetries?: number;
  healthUrl?: string;
  waitForBusy?: boolean;
  busyWaitMs?: number;
  busyPollMs?: number;
  deferResourceGuard?: boolean;
};

/**
 * A busy trainer, temporary memory guard, or lost long-running HTTP socket is
 * scheduling state, not evidence that a model fit failed. Callers map this
 * error to `skipped`/`waiting` and retry on their normal bounded schedule.
 */
export class TrainingDeferredError extends Error {
  readonly deferred = true;

  constructor(readonly reason: string) {
    super(`TRAINING_DEFERRED:${reason}`);
    this.name = 'TrainingDeferredError';
  }
}

export function isTrainingDeferredError(
  error: unknown
): error is TrainingDeferredError {
  return error instanceof TrainingDeferredError
    || (
      error instanceof Error
      && error.message.startsWith('TRAINING_DEFERRED:')
    );
}

export function trainingDeferredDetail(error: unknown): string {
  if (error instanceof Error) return error.message.slice(0, 500);
  return `TRAINING_DEFERRED:${String(error).slice(0, 450)}`;
}

export const trainingErrorDetail = (body: unknown): string => {
  if (!body || typeof body !== 'object') return 'UNKNOWN';
  const detail = (body as TrainingErrorBody).detail;
  if (typeof detail === 'string') return detail.slice(0, 500);
  if (detail === undefined) return 'UNKNOWN';
  return JSON.stringify(detail).slice(0, 500);
};

const errorCode = (error: unknown): string | undefined => {
  if (!error || typeof error !== 'object') return undefined;
  const candidate = error as { code?: unknown; cause?: unknown };
  if (typeof candidate.code === 'string') return candidate.code;
  return errorCode(candidate.cause);
};

export function isRetryableTrainingTransportError(
  error: unknown
): boolean {
  const message = error instanceof Error ? error.message : String(error);
  const code = errorCode(error) ?? '';
  return /ECONNRESET|ECONNREFUSED|EPIPE|UND_ERR|fetch failed|socket hang up|LONG_HTTP_(?:(?:SOCKET|TOTAL)_TIMEOUT|SOCKET_ERROR|REQUEST_CLOSED_EARLY|RESPONSE_(?:ABORTED|CLOSED_EARLY|INVALID_JSON))/i
    .test(`${message} ${code}`);
}

export function isTrainingBusyResponse(
  statusCode: number,
  body: unknown
): boolean {
  return statusCode === 409
    && trainingErrorDetail(body) === 'TRAINING_ALREADY_RUNNING';
}

export function isTrainingResourceGuardResponse(
  statusCode: number,
  body: unknown
): boolean {
  return statusCode === 503
    && trainingErrorDetail(body).startsWith('TRAINING_RESOURCE_GUARD:');
}

const boundedInteger = (
  value: number | undefined,
  fallback: number,
  minimum: number,
  maximum: number
): number => Math.max(
  minimum,
  Math.min(
    maximum,
    Number.isFinite(value) ? Math.floor(value as number) : fallback
  )
);

const sleep = (milliseconds: number): Promise<void> =>
  new Promise((resolve) => setTimeout(resolve, milliseconds));

async function readTrainingHealth(healthUrl: string): Promise<TrainingHealth> {
  try {
    const response = await fetch(healthUrl, {
      signal: AbortSignal.timeout(5_000)
    });
    const body = await response.json().catch(() => null) as
      | TrainingHealth
      | null;
    if (!response.ok || typeof body?.trainingBusy !== 'boolean') {
      throw new TrainingDeferredError(
        `TRAINING_HEALTH_HTTP_${response.status}`
      );
    }
    return body;
  } catch (error) {
    if (isTrainingDeferredError(error)) throw error;
    throw new TrainingDeferredError(
      `TRAINING_HEALTH_UNAVAILABLE:${
        error instanceof Error ? error.message : 'UNKNOWN'
      }`
    );
  }
}

export async function waitForTrainingAvailability(
  healthUrl: string,
  timeoutMs: number,
  pollMs = 2_000
): Promise<void> {
  const deadline = Date.now() + boundedInteger(
    timeoutMs,
    180_000,
    1_000,
    3_600_000
  );
  const interval = boundedInteger(pollMs, 2_000, 100, 10_000);
  let lastReason = 'TRAINING_ALREADY_RUNNING';
  while (Date.now() < deadline) {
    try {
      const health = await readTrainingHealth(healthUrl);
      if (health.trainingBusy === false) return;
      lastReason = 'TRAINING_ALREADY_RUNNING';
    } catch (error) {
      lastReason = trainingDeferredDetail(error)
        .replace(/^TRAINING_DEFERRED:/, '');
    }
    await sleep(Math.min(interval, Math.max(1, deadline - Date.now())));
  }
  throw new TrainingDeferredError(`BUSY_WAIT_EXHAUSTED:${lastReason}`);
}

export async function assertTrainingAvailable(
  healthUrl: string
): Promise<void> {
  const health = await readTrainingHealth(healthUrl);
  if (health.trainingBusy === true) {
    throw new TrainingDeferredError('TRAINING_ALREADY_RUNNING');
  }
}

/**
 * Long-running JSON POST with explicit scheduling semantics.
 *
 * Node's fetch can abort while a CPU-bound service continues fitting. This
 * client avoids the hidden response-header deadline. If a stable run_id is
 * present, one recovery retry is allowed only after the service reports idle;
 * the model service then returns the cached completed result instead of
 * starting a duplicate fit.
 */
export async function postLongRunningTrainingJson<T>(
  targetUrl: string,
  payload: unknown,
  options: LongRunningTrainingOptions
): Promise<LongRunningJsonResponse<T>> {
  const healthUrl = options.healthUrl;
  const waitForBusy = options.waitForBusy === true;
  const busyWaitMs = boundedInteger(
    options.busyWaitMs,
    180_000,
    1_000,
    3_600_000
  );
  const busyPollMs = boundedInteger(
    options.busyPollMs,
    2_000,
    100,
    10_000
  );
  const transportRetries = boundedInteger(
    options.transportRetries,
    options.idempotent ? 1 : 0,
    0,
    3
  );

  if (healthUrl) {
    if (waitForBusy) {
      await waitForTrainingAvailability(
        healthUrl,
        busyWaitMs,
        busyPollMs
      );
    } else {
      await assertTrainingAvailable(healthUrl);
    }
  }

  for (let attempt = 0; ; attempt += 1) {
    try {
      const response = await postLongRunningJson<T>(
        targetUrl,
        payload,
        options.timeoutMs,
        options.maximumResponseBytes
      );
      if (isTrainingBusyResponse(response.statusCode, response.body)) {
        if (waitForBusy && healthUrl && attempt < transportRetries) {
          await waitForTrainingAvailability(
            healthUrl,
            busyWaitMs,
            busyPollMs
          );
          continue;
        }
        throw new TrainingDeferredError('TRAINING_ALREADY_RUNNING');
      }
      if (
        options.deferResourceGuard !== false
        && isTrainingResourceGuardResponse(
          response.statusCode,
          response.body
        )
      ) {
        throw new TrainingDeferredError(trainingErrorDetail(response.body));
      }
      return response;
    } catch (error) {
      if (isTrainingDeferredError(error)) throw error;
      if (!isRetryableTrainingTransportError(error)) throw error;
      if (
        options.idempotent
        && healthUrl
        && attempt < transportRetries
      ) {
        try {
          await waitForTrainingAvailability(
            healthUrl,
            busyWaitMs,
            busyPollMs
          );
          continue;
        } catch (availabilityError) {
          throw new TrainingDeferredError(
            `RESULT_PENDING_AFTER_TRANSPORT:${
              availabilityError instanceof Error
                ? availabilityError.message
                : 'BUSY_WAIT_EXHAUSTED'
            }`
          );
        }
      }
      throw new TrainingDeferredError(
        `TRANSPORT_RESULT_UNKNOWN:${
          error instanceof Error ? error.message : 'UNKNOWN'
        }`
      );
    }
  }
}

export function postModelTrainingJson<T>(
  targetUrl: string,
  payload: unknown,
  options: Omit<LongRunningTrainingOptions, 'healthUrl'> & {
    healthUrl?: string;
  }
): Promise<LongRunningJsonResponse<T>> {
  const target = new URL(targetUrl);
  return postLongRunningTrainingJson<T>(targetUrl, payload, {
    ...options,
    healthUrl: options.healthUrl
      ?? `${target.protocol}//${target.host}/health`
  });
}

import {
  spawn,
  type ChildProcessWithoutNullStreams
} from 'node:child_process';

export type JsonChildProcessOptions = {
  command: string;
  args: string[];
  payload: unknown;
  cwd?: string;
  env?: NodeJS.ProcessEnv;
  timeoutMs: number;
  maximumStdoutBytes?: number;
  maximumStderrBytes?: number;
  windowsHide?: boolean;
};

export type JsonChildProcessResult = {
  code: number | null;
  signal: NodeJS.Signals | null;
  stdout: string;
  stderr: string;
  timedOut: boolean;
};

export type JsonChildProcessFailurePhase =
  | 'serialize'
  | 'spawn'
  | 'stdin'
  | 'stdout'
  | 'stderr';

export class JsonChildProcessError extends Error {
  readonly phase: JsonChildProcessFailurePhase;
  readonly transportCode: string;

  constructor(phase: JsonChildProcessFailurePhase, cause: unknown) {
    const rawCode = cause && typeof cause === 'object' && 'code' in cause
      ? String((cause as NodeJS.ErrnoException).code ?? '')
      : '';
    const rawMessage = cause instanceof Error ? cause.message : String(cause);
    const transportCode = rawCode.trim().toUpperCase()
      || (/\bEOF\b/i.test(rawMessage) ? 'EOF' : 'UNKNOWN');
    super(
      `JSON_CHILD_PROCESS_${phase.toUpperCase()}_${transportCode}`,
      { cause }
    );
    this.name = 'JsonChildProcessError';
    this.phase = phase;
    this.transportCode = transportCode;
  }
}

const positiveInteger = (value: number | undefined, fallback: number): number =>
  Number.isFinite(value) && Number(value) > 0
    ? Math.floor(Number(value))
    : fallback;

/**
 * Runs a JSON-over-stdio child process without allowing an error emitted by a
 * pipe to escape the owning promise. In particular, Windows reports a child
 * that closes stdin early as either EPIPE or `write EOF` on the stdin Socket.
 * Every process and stdio error listener is installed before the first write.
 */
export function runJsonChildProcess(
  options: JsonChildProcessOptions
): Promise<JsonChildProcessResult> {
  let requestBody: string;
  try {
    const serialized = JSON.stringify(options.payload);
    if (serialized === undefined) throw new Error('PAYLOAD_NOT_JSON_SERIALIZABLE');
    requestBody = serialized;
  } catch (error) {
    return Promise.reject(new JsonChildProcessError('serialize', error));
  }

  const timeoutMs = positiveInteger(options.timeoutMs, 1);
  const maximumStdoutBytes = positiveInteger(
    options.maximumStdoutBytes,
    32 * 1024 * 1024
  );
  const maximumStderrBytes = positiveInteger(
    options.maximumStderrBytes,
    4 * 1024 * 1024
  );

  return new Promise((resolve, reject) => {
    let child: ChildProcessWithoutNullStreams;
    try {
      child = spawn(options.command, options.args, {
        cwd: options.cwd,
        windowsHide: options.windowsHide ?? true,
        env: options.env,
        stdio: ['pipe', 'pipe', 'pipe']
      });
    } catch (error) {
      reject(new JsonChildProcessError('spawn', error));
      return;
    }

    let stdout = '';
    let stderr = '';
    let stdoutBytes = 0;
    let stderrBytes = 0;
    let settled = false;
    let timedOut = false;
    let terminalError: Error | undefined;
    let terminationStarted = false;
    let deadline: NodeJS.Timeout | undefined;
    let forceKillDeadline: NodeJS.Timeout | undefined;
    let forceSettleDeadline: NodeJS.Timeout | undefined;

    const finish = (
      error?: Error,
      value?: JsonChildProcessResult
    ): void => {
      if (settled) return;
      settled = true;
      if (deadline) clearTimeout(deadline);
      if (forceKillDeadline) clearTimeout(forceKillDeadline);
      if (forceSettleDeadline) clearTimeout(forceSettleDeadline);
      if (error) reject(error);
      else if (value) resolve(value);
      else reject(new Error('JSON_CHILD_PROCESS_RESULT_MISSING'));
    };
    const settleAfterTermination = (
      code: number | null,
      signal: NodeJS.Signals | null
    ): void => {
      if (terminalError) {
        finish(terminalError);
        return;
      }
      finish(undefined, { code, signal, stdout, stderr, timedOut });
    };
    const beginTermination = (): void => {
      if (terminationStarted) return;
      terminationStarted = true;
      if (child.exitCode === null && child.signalCode === null) {
        try { child.kill('SIGTERM'); } catch { /* Retry with SIGKILL below. */ }
      }
      // Do not let the owner start another expensive job while the old child
      // is still alive. Wait for close, then escalate once if termination is
      // slow. The final fallback bounds a broken platform/process handle.
      forceKillDeadline = setTimeout(() => {
        if (settled) return;
        try { child.kill('SIGKILL'); } catch { /* The close/fallback path owns settlement. */ }
        forceSettleDeadline = setTimeout(() => {
          settleAfterTermination(child.exitCode, child.signalCode);
        }, 1_000);
      }, 1_000);
    };
    const fail = (
      phase: Exclude<JsonChildProcessFailurePhase, 'serialize' | 'spawn'>,
      error: unknown
    ): void => {
      // Keep all error listeners installed after settlement: a destroyed pipe
      // can emit another error while the child is closing. `settled` makes all
      // those terminal events harmless and exactly-once.
      if (!timedOut) terminalError ??= new JsonChildProcessError(phase, error);
      beginTermination();
    };
    const append = (
      phase: 'stdout' | 'stderr',
      chunk: string,
      maximumBytes: number
    ): void => {
      const chunkBytes = Buffer.byteLength(chunk);
      if (phase === 'stdout') stdoutBytes += chunkBytes;
      else stderrBytes += chunkBytes;
      const totalBytes = phase === 'stdout' ? stdoutBytes : stderrBytes;
      if (totalBytes > maximumBytes) {
        const error = Object.assign(
          new Error(`${phase.toUpperCase()}_LIMIT_EXCEEDED`),
          { code: 'OUTPUT_LIMIT' }
        );
        fail(phase, error);
        return;
      }
      if (phase === 'stdout') stdout += chunk;
      else stderr += chunk;
    };

    // ChildProcess errors do not cover errors emitted by its three stdio
    // streams. Each emitter must have its own listener before stdin.end().
    child.on('error', (error) => {
      if (!timedOut) terminalError ??= new JsonChildProcessError('spawn', error);
      beginTermination();
    });
    child.stdin.on('error', (error) => fail('stdin', error));
    child.stdout.on('error', (error) => fail('stdout', error));
    child.stderr.on('error', (error) => fail('stderr', error));

    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stdout.on('data', (chunk: string) => {
      if (!settled) append('stdout', chunk, maximumStdoutBytes);
    });
    child.stderr.on('data', (chunk: string) => {
      if (!settled) append('stderr', chunk, maximumStderrBytes);
    });
    child.on('close', (code, signal) => settleAfterTermination(code, signal));

    deadline = setTimeout(() => {
      timedOut = true;
      beginTermination();
    }, timeoutMs);

    try {
      child.stdin.end(requestBody);
    } catch (error) {
      fail('stdin', error);
    }
  });
}

export type SerialTaskPriority = 0 | 10 | 20 | 30 | 40 | 50 | 60 | 80;

export type SerialTaskContext = {
  readonly taskName: string;
  readonly enqueuedAt: number;
  readonly startedAt: number;
  readonly signal: AbortSignal;
  heartbeat: () => void;
};

export type SerialTask = (context: SerialTaskContext) => Promise<void>;

/**
 * Adapt legacy/no-argument callbacks to the serial scheduler without leaking
 * its context object into an optional first parameter. Several training
 * callbacks use `(force = false)`; passing SerialTaskContext there turns it
 * into a truthy non-boolean and can violate downstream request contracts.
 */
export function withoutSerialTaskContext(
  task: () => Promise<void>
): SerialTask {
  return async () => task();
}

export type SerialTaskLimits = {
  priority: SerialTaskPriority;
  maxQueueDelayMs: number;
  maxRuntimeMs: number;
  /**
   * Opt in only when the callback passes `context.signal` through every
   * blocking operation and unwinds safely after abort. An abort request never
   * releases the serial lane by itself: the callback must actually settle.
   */
  cooperativeAbort: boolean;
};

export type SerialTaskOptions = Partial<SerialTaskLimits>;

export type SerialTaskView = {
  name: string;
  state: 'running' | 'queued';
  priority: SerialTaskPriority;
  enqueuedAt: string;
  enqueuedAtMs: number;
  startedAt: string | null;
  startedAtMs: number | null;
  lastHeartbeat: string | null;
  lastHeartbeatMs: number | null;
  queueAgeMs: number;
  runtimeMs: number;
  lastHeartbeatAgeMs: number;
  maxQueueDelayMs: number;
  maxRuntimeMs: number;
  overdueQueue: boolean;
  overdueRuntime: boolean;
  cooperativeAbort: boolean;
  abortRequested: boolean;
  coalescedCount: number;
};

export type SerialTaskSchedulerSnapshot = {
  generatedAt: string;
  generatedAtMs: number;
  serial: true;
  active: SerialTaskView | null;
  pending: SerialTaskView[];
  totals: {
    running: number;
    pending: number;
    overdueQueue: number;
    overdueRuntime: number;
    coalesced: number;
  };
};

export type SerialTaskSchedulerEvent = {
  type:
    | 'queued'
    | 'coalesced'
    | 'started'
    | 'completed'
    | 'failed'
    | 'queue_overdue'
    | 'runtime_overdue'
    | 'abort_requested';
  task: string;
  at: number;
  error?: string;
  snapshot: SerialTaskSchedulerSnapshot;
};

export type SerialTaskSubmission = {
  disposition: 'started' | 'queued' | 'coalesced';
  completion: Promise<void>;
};

type PendingTask = SerialTaskLimits & {
  name: string;
  task: SerialTask;
  enqueuedAt: number;
  sequence: number;
  startedAt: number | null;
  lastHeartbeat: number | null;
  coalescedCount: number;
  abortRequested: boolean;
  queueOverdueReported: boolean;
  runtimeOverdueReported: boolean;
  abortController: AbortController;
  completion: Promise<void>;
  resolve: () => void;
  reject: (error: unknown) => void;
};

const MINUTE = 60_000;
const HOUR = 60 * MINUTE;

/**
 * Operational priority only; it does not grant execution authority. Tasks at
 * the same priority remain FIFO. Repeated timer submissions coalesce by name.
 */
export function serialTaskLimits(name: string): SerialTaskLimits {
  if (name.startsWith('control:')) {
    return { priority: 0, maxQueueDelayMs: 30 * MINUTE, maxRuntimeMs: 12 * HOUR, cooperativeAbort: false };
  }
  if (name === 'research_training' || name === 'rl_training') {
    return { priority: 10, maxQueueDelayMs: 90 * MINUTE, maxRuntimeMs: 12 * HOUR, cooperativeAbort: false };
  }
  if (name === 'exit_policy_training' || name === 'news_language_training') {
    return { priority: 10, maxQueueDelayMs: 90 * MINUTE, maxRuntimeMs: 6 * HOUR, cooperativeAbort: false };
  }
  if (
    name === 'impulse_precursor_training'
    || name === 'fast_scalp_training'
    || name === 'market_data_deep_backfill'
  ) {
    return {
      priority: 20,
      maxQueueDelayMs: name === 'market_data_deep_backfill' ? 90 * MINUTE : 2 * HOUR,
      maxRuntimeMs: 8 * HOUR,
      cooperativeAbort: false
    };
  }
  if (name === 'market_data_gap_repair') {
    return { priority: 30, maxQueueDelayMs: 4 * HOUR, maxRuntimeMs: 6 * HOUR, cooperativeAbort: false };
  }
  if (
    name === 'neural_challenger_training'
    || name === 'sequence_challenger_training'
    || name.startsWith('neural_')
  ) {
    return { priority: 50, maxQueueDelayMs: 6 * HOUR, maxRuntimeMs: 18 * HOUR, cooperativeAbort: false };
  }
  if (
    name === 'foundation_inference'
    || name === 'foundation_historical_evaluation'
    || name === 'specialist_shadow'
  ) {
    return { priority: 60, maxQueueDelayMs: 8 * HOUR, maxRuntimeMs: 12 * HOUR, cooperativeAbort: false };
  }
  if (name === 'fast_opportunity_census') {
    return { priority: 80, maxQueueDelayMs: 12 * HOUR, maxRuntimeMs: 6 * HOUR, cooperativeAbort: false };
  }
  return { priority: 40, maxQueueDelayMs: 4 * HOUR, maxRuntimeMs: 12 * HOUR, cooperativeAbort: false };
}

function finitePositive(value: number | undefined, fallback: number): number {
  return Number.isFinite(value) && Number(value) > 0 ? Number(value) : fallback;
}

function iso(value: number | null): string | null {
  return value === null ? null : new Date(value).toISOString();
}

export class SerialHeavyTaskScheduler {
  private readonly pending = new Map<string, PendingTask>();
  private active: PendingTask | null = null;
  private sequence = 0;
  private watchdog: NodeJS.Timeout | undefined;

  constructor(private readonly config: {
    clock?: () => number;
    watchdogIntervalMs?: number;
    onEvent?: (event: SerialTaskSchedulerEvent) => void;
  } = {}) {
    const interval = finitePositive(config.watchdogIntervalMs, 15_000);
    this.watchdog = setInterval(() => this.checkDeadlines(), interval);
    this.watchdog.unref?.();
  }

  submit(
    name: string,
    task: SerialTask,
    options: SerialTaskOptions = {}
  ): SerialTaskSubmission {
    const now = this.now();
    const existing = this.pending.get(name);
    if (existing) {
      // Keep the oldest enqueue timestamp and FIFO sequence. The newest timer
      // callback replaces the stale closure, while every waiter observes the
      // same eventual completion.
      existing.task = task;
      existing.coalescedCount += 1;
      const defaults = serialTaskLimits(name);
      existing.priority = options.priority ?? existing.priority ?? defaults.priority;
      existing.maxQueueDelayMs = finitePositive(options.maxQueueDelayMs, existing.maxQueueDelayMs);
      existing.maxRuntimeMs = finitePositive(options.maxRuntimeMs, existing.maxRuntimeMs);
      existing.cooperativeAbort = options.cooperativeAbort ?? existing.cooperativeAbort;
      this.emit('coalesced', existing, now);
      return {
        disposition: 'coalesced',
        completion: existing.completion
      };
    }

    const entry = this.createEntry(name, task, now, options);
    if (this.active) {
      this.pending.set(name, entry);
      this.emit('queued', entry, now);
      return { disposition: 'queued', completion: entry.completion };
    }

    this.start(entry);
    return { disposition: 'started', completion: entry.completion };
  }

  snapshot(now = this.now()): SerialTaskSchedulerSnapshot {
    const pending = this.sortedPending(now).map((entry) => this.view(entry, now));
    const active = this.active ? this.view(this.active, now) : null;
    const all = active ? [active, ...pending] : pending;
    return {
      generatedAt: new Date(now).toISOString(),
      generatedAtMs: now,
      serial: true,
      active,
      pending,
      totals: {
        running: active ? 1 : 0,
        pending: pending.length,
        overdueQueue: all.filter((entry) => entry.overdueQueue).length,
        overdueRuntime: all.filter((entry) => entry.overdueRuntime).length,
        coalesced: all.reduce((sum, entry) => sum + entry.coalescedCount, 0)
      }
    };
  }

  /** Public for deterministic health checks and tests; the watchdog calls it. */
  checkDeadlines(now = this.now()): SerialTaskSchedulerSnapshot {
    for (const entry of this.pending.values()) {
      if (
        !entry.queueOverdueReported
        && now - entry.enqueuedAt > entry.maxQueueDelayMs
      ) {
        entry.queueOverdueReported = true;
        this.emit('queue_overdue', entry, now);
      }
    }
    if (
      this.active
      && this.active.startedAt !== null
      && now - this.active.startedAt > this.active.maxRuntimeMs
      && !this.active.runtimeOverdueReported
    ) {
      this.active.runtimeOverdueReported = true;
      this.emit('runtime_overdue', this.active, now);
      if (this.active.cooperativeAbort && !this.active.abortRequested) {
        this.active.abortRequested = true;
        this.active.abortController.abort(new Error('SERIAL_TASK_RUNTIME_EXCEEDED'));
        this.emit('abort_requested', this.active, now);
      }
      // Fail-safe: never clear `active` here. Even after a cooperative abort
      // request, the next heavy task starts only after the callback settles.
    }
    return this.snapshot(now);
  }

  dispose(): void {
    if (this.watchdog) clearInterval(this.watchdog);
    this.watchdog = undefined;
  }

  private now(): number {
    return this.config.clock?.() ?? Date.now();
  }

  private createEntry(
    name: string,
    task: SerialTask,
    enqueuedAt: number,
    options: SerialTaskOptions
  ): PendingTask {
    const defaults = serialTaskLimits(name);
    let resolve!: () => void;
    let reject!: (error: unknown) => void;
    const completion = new Promise<void>((onResolve, onReject) => {
      resolve = onResolve;
      reject = onReject;
    });
    // Automatic timer callers often do not await queued work. Mark the
    // promise as observed without changing what an explicit waiter receives.
    void completion.catch(() => undefined);
    return {
      name,
      task,
      enqueuedAt,
      sequence: this.sequence++,
      startedAt: null,
      lastHeartbeat: null,
      priority: options.priority ?? defaults.priority,
      maxQueueDelayMs: finitePositive(options.maxQueueDelayMs, defaults.maxQueueDelayMs),
      maxRuntimeMs: finitePositive(options.maxRuntimeMs, defaults.maxRuntimeMs),
      cooperativeAbort: options.cooperativeAbort ?? defaults.cooperativeAbort,
      coalescedCount: 0,
      abortRequested: false,
      queueOverdueReported: false,
      runtimeOverdueReported: false,
      abortController: new AbortController(),
      completion,
      resolve,
      reject
    };
  }

  private start(entry: PendingTask): void {
    const startedAt = this.now();
    entry.startedAt = startedAt;
    entry.lastHeartbeat = startedAt;
    this.active = entry;
    this.emit('started', entry, startedAt);
    const context: SerialTaskContext = {
      taskName: entry.name,
      enqueuedAt: entry.enqueuedAt,
      startedAt,
      signal: entry.abortController.signal,
      heartbeat: () => {
        // Ignore stale heartbeats after the task has settled.
        if (this.active === entry) entry.lastHeartbeat = this.now();
      }
    };
    void (async () => {
      let terminalType: 'completed' | 'failed' = 'completed';
      let terminalError: string | undefined;
      try {
        await entry.task(context);
        entry.resolve();
      } catch (error) {
        terminalType = 'failed';
        terminalError = error instanceof Error ? error.message : 'SERIAL_TASK_FAILED';
        entry.reject(error);
      } finally {
        if (this.active === entry) this.active = null;
        this.emit(terminalType, entry, this.now(), terminalError);
        queueMicrotask(() => this.drain());
      }
    })();
  }

  private drain(): void {
    if (this.active) return;
    const next = this.sortedPending(this.now())[0];
    if (!next) return;
    this.pending.delete(next.name);
    this.start(next);
  }

  private sortedPending(now: number): PendingTask[] {
    return [...this.pending.values()].sort((left, right) => {
      const leftOverdue = now - left.enqueuedAt > left.maxQueueDelayMs;
      const rightOverdue = now - right.enqueuedAt > right.maxQueueDelayMs;
      // The priority table controls normal operation. Once a task has waited
      // beyond its declared maximum, real aging takes over: the oldest
      // overdue task must eventually run even if higher-priority timers keep
      // arriving. This changes order only between queued tasks and never
      // preempts or overlaps the active fit.
      if (leftOverdue !== rightOverdue) return leftOverdue ? -1 : 1;
      if (leftOverdue && rightOverdue) {
        return left.enqueuedAt - right.enqueuedAt || left.sequence - right.sequence;
      }
      return left.priority - right.priority
        || left.enqueuedAt - right.enqueuedAt
        || left.sequence - right.sequence;
    });
  }

  private view(entry: PendingTask, now: number): SerialTaskView {
    const startedAt = entry.startedAt;
    const queueEnd = startedAt ?? now;
    const queueAgeMs = Math.max(0, queueEnd - entry.enqueuedAt);
    const runtimeMs = startedAt === null ? 0 : Math.max(0, now - startedAt);
    const heartbeatAgeMs = entry.lastHeartbeat === null
      ? 0
      : Math.max(0, now - entry.lastHeartbeat);
    return {
      name: entry.name,
      state: startedAt === null ? 'queued' : 'running',
      priority: entry.priority,
      enqueuedAt: iso(entry.enqueuedAt)!,
      enqueuedAtMs: entry.enqueuedAt,
      startedAt: iso(startedAt),
      startedAtMs: startedAt,
      lastHeartbeat: iso(entry.lastHeartbeat),
      lastHeartbeatMs: entry.lastHeartbeat,
      queueAgeMs,
      runtimeMs,
      lastHeartbeatAgeMs: heartbeatAgeMs,
      maxQueueDelayMs: entry.maxQueueDelayMs,
      maxRuntimeMs: entry.maxRuntimeMs,
      overdueQueue: startedAt === null && queueAgeMs > entry.maxQueueDelayMs,
      overdueRuntime: startedAt !== null && runtimeMs > entry.maxRuntimeMs,
      cooperativeAbort: entry.cooperativeAbort,
      abortRequested: entry.abortRequested,
      coalescedCount: entry.coalescedCount
    };
  }

  private emit(
    type: SerialTaskSchedulerEvent['type'],
    entry: PendingTask,
    at: number,
    error?: string
  ): void {
    this.config.onEvent?.({
      type,
      task: entry.name,
      at,
      ...(error ? { error } : {}),
      snapshot: this.snapshot(at)
    });
  }
}

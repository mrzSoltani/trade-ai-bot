export type SingleFlightTtlCacheOptions = {
  ttlMs: number;
  maxEntries: number;
  now?: () => number;
};

type CompletedEntry<Value> = {
  expiresAt: number;
  value: Value;
  expirationTimer?: NodeJS.Timeout;
};

/**
 * Coalesce identical asynchronous work and retain only a small, expiring set
 * of completed values.  The producer promise belongs to this coordinator,
 * not to any one HTTP caller, so a disconnected client cannot cancel the
 * shared build or cause a second identical build to start.
 *
 * Rejections are deliberately never cached.  Completed entries are bounded
 * by both TTL and LRU count so a large research payload cannot grow the API
 * heap without limit.
 */
export class SingleFlightTtlCache<Value> {
  private readonly completed = new Map<string, CompletedEntry<Value>>();
  private readonly inFlight = new Map<string, Promise<Value>>();
  private readonly ttlMs: number;
  private readonly maxEntries: number;
  private readonly now: () => number;

  constructor(options: SingleFlightTtlCacheOptions) {
    this.ttlMs = Math.max(1, Math.floor(options.ttlMs));
    this.maxEntries = Math.max(1, Math.floor(options.maxEntries));
    this.now = options.now ?? Date.now;
  }

  run(key: string, producer: () => Promise<Value>): Promise<Value> {
    this.pruneExpired();
    const cached = this.completed.get(key);
    if (cached) {
      // Map insertion order is the LRU order. Refresh recency without
      // extending the evidence TTL.
      this.completed.delete(key);
      this.completed.set(key, cached);
      return Promise.resolve(cached.value);
    }

    const existing = this.inFlight.get(key);
    if (existing) return existing;

    let shared: Promise<Value>;
    shared = Promise.resolve()
      .then(producer)
      .then((value) => {
        this.remember(key, value);
        return value;
      })
      .finally(() => {
        if (this.inFlight.get(key) === shared) {
          this.inFlight.delete(key);
        }
      });
    this.inFlight.set(key, shared);
    return shared;
  }

  private remember(key: string, value: Value): void {
    this.deleteCompleted(key);
    const entry: CompletedEntry<Value> = {
      expiresAt: this.now() + this.ttlMs,
      value
    };
    entry.expirationTimer = setTimeout(() => {
      if (this.completed.get(key) === entry) {
        this.completed.delete(key);
      }
    }, this.ttlMs);
    entry.expirationTimer.unref?.();
    this.completed.set(key, entry);

    while (this.completed.size > this.maxEntries) {
      const oldestKey = this.completed.keys().next().value as
        | string
        | undefined;
      if (oldestKey === undefined) break;
      this.deleteCompleted(oldestKey);
    }
  }

  private pruneExpired(): void {
    const now = this.now();
    for (const [key, entry] of this.completed) {
      if (entry.expiresAt <= now) this.deleteCompleted(key);
    }
  }

  private deleteCompleted(key: string): void {
    const entry = this.completed.get(key);
    if (!entry) return;
    if (entry.expirationTimer) clearTimeout(entry.expirationTimer);
    this.completed.delete(key);
  }
}

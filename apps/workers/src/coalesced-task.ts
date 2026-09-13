/**
 * Return one shared promise while a poll is in flight. Timer ticks therefore
 * coalesce instead of spawning overlapping HTTP/database work, while the
 * original rejection still reaches every caller and remains observable.
 */
export function createCoalescedAsyncTask<T>(
  task: () => Promise<T>
): () => Promise<T> {
  let inFlight: Promise<T> | null = null;
  return (): Promise<T> => {
    if (inFlight) return inFlight;
    const current = Promise.resolve().then(task);
    inFlight = current;
    current.then(
      () => { if (inFlight === current) inFlight = null; },
      () => { if (inFlight === current) inFlight = null; }
    );
    return current;
  };
}

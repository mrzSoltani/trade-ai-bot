const NEW_YORK_TIME_ZONE = 'America/New_York';
const WEEKEND_BOUNDARY_MINUTES = 17 * 60;

const newYorkClock = new Intl.DateTimeFormat('en-US', {
  timeZone: NEW_YORK_TIME_ZONE,
  weekday: 'short',
  hour: '2-digit',
  minute: '2-digit',
  hourCycle: 'h23'
});

/**
 * Retail Forex weekend in the market's New York clock.
 *
 * The session is treated as closed from Friday 17:00 (inclusive) until
 * Sunday 17:00 (exclusive). Using the IANA time zone keeps the UTC boundary
 * aligned with New York daylight-saving changes.
 */
export function isForexWeekendSessionClosed(nowMs: number): boolean {
  const now = new Date(nowMs);
  if (!Number.isFinite(now.getTime())) return true;

  const parts = newYorkClock.formatToParts(now);
  const weekday = parts.find((part) => part.type === 'weekday')?.value;
  const hour = Number.parseInt(
    parts.find((part) => part.type === 'hour')?.value ?? '',
    10
  );
  const minute = Number.parseInt(
    parts.find((part) => part.type === 'minute')?.value ?? '',
    10
  );
  if (
    !weekday
    || !Number.isInteger(hour)
    || hour < 0
    || hour > 23
    || !Number.isInteger(minute)
    || minute < 0
    || minute > 59
  ) {
    return true;
  }

  const minuteOfDay = hour * 60 + minute;
  return weekday === 'Sat'
    || (weekday === 'Fri' && minuteOfDay >= WEEKEND_BOUNDARY_MINUTES)
    || (weekday === 'Sun' && minuteOfDay < WEEKEND_BOUNDARY_MINUTES);
}

/**
 * Avoid repeatedly downloading every MT5 timeframe while the market cannot
 * produce a new candle. The first call is always due; later calls use the
 * open-session or weekend cadence supplied by the caller.
 */
export function isMarketResearchSyncDue(input: {
  nowMs: number;
  lastCompletedAtMs: number;
  openIntervalMs: number;
  closedIntervalMs: number;
}): boolean {
  if (!Number.isFinite(input.nowMs)) return false;
  if (!Number.isFinite(input.lastCompletedAtMs) || input.lastCompletedAtMs <= 0) {
    return true;
  }
  const interval = isForexWeekendSessionClosed(input.nowMs)
    ? input.closedIntervalMs
    : input.openIntervalMs;
  return input.nowMs - input.lastCompletedAtMs >= Math.max(1_000, interval);
}

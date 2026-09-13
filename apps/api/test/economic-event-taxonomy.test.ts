import assert from 'node:assert/strict';
import test from 'node:test';
import { buildCalendarSnapshot, buildHistoricalReactionIndex, CALENDAR_SNAPSHOT_FEATURE_NAMES } from '../src/research/calendar-snapshot';
import { canonicalReleaseKey, classifyEconomicEvent } from '../src/research/economic-event-taxonomy';
import { EconomicEventsService } from '../src/economic-events/economic-events.module';

test('calendar taxonomy is deterministic and orients inverse labor indicators', () => {
  const claims = classifyEconomicEvent('Initial Jobless Claims', 'United States', 'USD');
  assert.equal(claims.family, 'labor');
  assert.equal(claims.polarity, 'lower_positive');
  assert.equal(classifyEconomicEvent('CPI YoY', 'United States', 'USD').family, 'prices');
  assert.equal(canonicalReleaseKey('US.labor.CLAIMS', new Date('2026-01-01T12:00:00Z')), 'US.labor.CLAIMS|2026-01-01T12:00');
});

test('calendar snapshot cannot leak an actual before its availableAt', () => {
  const decisionAt = new Date('2026-07-22T12:00:00Z');
  const event = {
    eventName: 'Nonfarm Payrolls', country: 'United States', currency: 'USD', source: 'MT5', impactLevel: 'high',
    scheduledAt: '2026-07-22T11:55:00Z', actualAvailableAt: '2026-07-22T12:05:00Z', actual: '250', forecast: '100'
  };
  const before = buildCalendarSnapshot('EURUSD', decisionAt, [event]);
  assert.equal(before.features[9], 0);
  assert.equal(before.features[12], 0);
  const after = buildCalendarSnapshot('EURUSD', new Date('2026-07-22T12:06:00Z'), [event]);
  assert.equal(after.features[9], 1);
  assert.ok(after.features[12] > 0);
  assert.equal(after.features.length, CALENDAR_SNAPSHOT_FEATURE_NAMES.length);
});

test('calendar distinguishes a healthy quiet feed from a missing feed', () => {
  const decisionAt = new Date('2026-07-22T12:00:00Z');
  const missing = buildCalendarSnapshot('EURUSD', decisionAt, []);
  const quiet = buildCalendarSnapshot('EURUSD', decisionAt, [{
    eventName: 'BoC Business Outlook Survey',
    country: 'Canada',
    currency: 'CAD',
    source: 'FOREX_FACTORY',
    impactLevel: 'medium',
    scheduledAt: '2026-07-22T13:00:00Z',
    observedAt: '2026-07-22T10:00:00Z',
    availableAt: '2026-07-22T10:00:00Z'
  }]);

  assert.equal(missing.quality, 'missing');
  assert.equal(quiet.quality, 'empty');
  assert.equal(quiet.relevantEventCount, 0);
  assert.equal(quiet.features[16], 1);
});

test('calendar snapshot selects the latest event vintage known at decision time', () => {
  const sourceEventKey = 'ff-us-cpi-2026-07';
  const first = {
    observationKey: 'observation-1',
    sourceEventKey,
    eventName: 'CPI',
    country: 'United States',
    currency: 'USD',
    source: 'FOREX_FACTORY',
    impactLevel: 'high',
    scheduledAt: '2026-07-22T13:00:00Z',
    observedAt: '2026-07-22T10:00:00Z',
    availableAt: '2026-07-22T10:00:00Z'
  };
  const revised = {
    ...first,
    observationKey: 'observation-2',
    impactLevel: 'low',
    scheduledAt: '2026-07-22T14:00:00Z',
    observedAt: '2026-07-22T12:30:00Z',
    availableAt: '2026-07-22T12:30:00Z'
  };

  const beforeRevision = buildCalendarSnapshot(
    'EURUSD',
    new Date('2026-07-22T12:00:00Z'),
    [first, revised]
  );
  const afterRevision = buildCalendarSnapshot(
    'EURUSD',
    new Date('2026-07-22T12:45:00Z'),
    [first, revised]
  );

  assert.equal(beforeRevision.nextHighMinutes, 60);
  assert.equal(beforeRevision.blackout, false);
  assert.equal(afterRevision.nextHighMinutes, null);
  assert.equal(afterRevision.relevantEventCount, 1);
});

test('numeric actual without an observation timestamp is not assumed visible at schedule time', () => {
  const decisionAt = new Date('2026-07-22T12:01:00Z');
  const snapshot = buildCalendarSnapshot('EURUSD', decisionAt, [{
    eventName: 'CPI', country: 'United States', currency: 'USD', impactLevel: 'high',
    scheduledAt: '2026-07-22T12:00:00Z', actual: '3', forecast: '2'
  }]);
  assert.equal(snapshot.features[9], 0);
  assert.equal(snapshot.quality, 'reconstructed');
});

test('high-impact post-release window remains a blackout and source conflict is visible', () => {
  const snapshot = buildCalendarSnapshot('EURUSD', new Date('2026-07-22T12:05:00Z'), [
    { eventName: 'CPI', country: 'United States', currency: 'USD', source: 'FOREX_FACTORY', impactLevel: 'high', scheduledAt: '2026-07-22T12:00:00Z', actualAvailableAt: '2026-07-22T12:00:01Z', actual: '3', forecast: '2' },
    { eventName: 'CPI', country: 'United States', currency: 'USD', source: 'MT5', impactLevel: 'high', scheduledAt: '2026-07-22T12:00:00Z', actualAvailableAt: '2026-07-22T12:00:02Z', actual: '3', forecast: '2' }
  ]);
  assert.equal(snapshot.blackout, true);
  assert.equal(snapshot.features[15], 1);
});

test('surprise z-score uses only prior releases and ignores future leakage', () => {
  const prior = [
    { eventTypeId: 'US.prices.CPI', eventName: 'CPI YoY', country: 'United States', currency: 'USD', scheduledAt: '2026-05-01T12:00:00Z', actualAvailableAt: '2026-05-01T12:00:01Z', actual: '110', forecastAtRelease: '100' },
    { eventTypeId: 'US.prices.CPI', eventName: 'CPI YoY', country: 'United States', currency: 'USD', scheduledAt: '2026-06-01T12:00:00Z', actualAvailableAt: '2026-06-01T12:00:01Z', actual: '90', forecastAtRelease: '100' },
    { eventTypeId: 'US.prices.CPI', eventName: 'CPI YoY', country: 'United States', currency: 'USD', scheduledAt: '2026-07-01T12:00:00Z', actualAvailableAt: '2026-07-01T12:00:01Z', actual: '105', forecastAtRelease: '100' }
  ];
  const current = { eventTypeId: 'US.prices.CPI', eventName: 'CPI YoY', country: 'United States', currency: 'USD', impactLevel: 'high', scheduledAt: '2026-07-22T12:00:00Z', actualAvailableAt: '2026-07-22T12:00:01Z', actual: '130', forecastAtRelease: '100' };
  const future = { eventTypeId: 'US.prices.CPI', eventName: 'CPI YoY', country: 'United States', currency: 'USD', scheduledAt: '2026-08-01T12:00:00Z', actualAvailableAt: '2026-08-01T12:00:01Z', actual: '1000', forecastAtRelease: '100' };
  const withHistory = buildCalendarSnapshot('EURUSD', new Date('2026-07-22T12:01:00Z'), [current], [], [...prior, current, future]);
  const withoutHistory = buildCalendarSnapshot('EURUSD', new Date('2026-07-22T12:01:00Z'), [current]);
  // Three prior releases make the current surprise a genuine standardized
  // value; the future outlier must not alter it.
  assert.ok(Math.abs(withHistory.features[11]) > Math.abs(withoutHistory.features[11]));
  assert.ok(Math.abs(withHistory.features[11]) > 0.2 && Math.abs(withHistory.features[11]) < 1);
  const withoutFuture = buildCalendarSnapshot('EURUSD', new Date('2026-07-22T12:01:00Z'), [current], [], [...prior, current]);
  assert.equal(withHistory.features[11], withoutFuture.features[11]);
});

test('historical reaction priors use only releases before the decision', () => {
  const rows = Array.from({ length: 8 }, (_, index) => ({
    reactionKey: `r${index}`,
    eventTypeId: 'US.prices.CPI', symbol: 'EURUSD', releaseAt: new Date(Date.UTC(2026, index, 1, 12)).toISOString(),
    return5m: index % 2 === 0 ? .001 : -.0005, return15m: index % 2 === 0 ? .002 : -.001
  }));
  const index = buildHistoricalReactionIndex(rows);
  const current = { eventTypeId: 'US.prices.CPI', eventName: 'CPI', country: 'United States', currency: 'USD', impactLevel: 'high', scheduledAt: '2026-09-10T12:00:00Z', actualAvailableAt: '2026-09-10T12:00:01Z', actual: '3', forecastAtRelease: '2' };
  const snapshot = buildCalendarSnapshot('EURUSD', new Date('2026-09-10T12:01:00Z'), [current], [], [current], index);
  assert.equal(snapshot.features.length, CALENDAR_SNAPSHOT_FEATURE_NAMES.length);
  assert.ok(snapshot.features[29] > 0, 'sample confidence should be visible');
  assert.ok(snapshot.features[26] !== 0, 'reliable 5m historical mean should be available');
});

test('historical reaction priors prefer the same surprise direction without future leakage', () => {
  const start = Date.parse('2025-01-01T12:00:00Z');
  const prior = Array.from({ length: 16 }, (_, index) => {
    const positiveSurprise = index < 8;
    return {
      reactionKey: `directional-${index}`,
      eventTypeId: 'US.prices.CPI',
      symbol: 'EURUSD',
      releaseAt: new Date(start + index * 7 * 24 * 60 * 60 * 1000).toISOString(),
      surpriseZ: positiveSurprise ? 1 : -1,
      return5m: positiveSurprise ? .002 : -.002,
      return15m: positiveSurprise ? .003 : -.003
    };
  });
  const futureOutlier = {
    reactionKey: 'future-outlier', eventTypeId: 'US.prices.CPI', symbol: 'EURUSD',
    releaseAt: '2027-01-01T12:00:00Z', surpriseZ: 1, return5m: -.5, return15m: -.5
  };
  const current = {
    eventTypeId: 'US.prices.CPI', eventName: 'CPI', country: 'United States', currency: 'USD', impactLevel: 'high',
    scheduledAt: '2026-07-22T12:00:00Z', actualAvailableAt: '2026-07-22T12:00:01Z', actual: '3', forecastAtRelease: '2'
  };
  const snapshot = buildCalendarSnapshot(
    'EURUSD',
    new Date('2026-07-22T12:01:00Z'),
    [current],
    [],
    [current],
    buildHistoricalReactionIndex([...prior, futureOutlier])
  );

  // The unconditional mean is zero.  A positive value proves the eight
  // same-sign surprises were selected, while the future outlier stayed out.
  assert.ok(snapshot.features[26] > .15 && snapshot.features[26] < .25);
  assert.ok(snapshot.features[30] > .25 && snapshot.features[30] < .35);
  assert.equal(snapshot.features[29], 8 / 30);
});

test('revised live values cannot replace the immutable first release payload', () => {
  const event = {
    eventTypeId: 'US.prices.CPI', eventName: 'CPI YoY', country: 'United States', currency: 'USD', impactLevel: 'high',
    scheduledAt: '2026-07-22T12:00:00Z', firstActualAvailableAt: '2026-07-22T12:00:01Z', actualAvailableAt: '2026-07-22T13:00:01Z',
    firstActual: '110', actual: '500', firstForecastAtRelease: '100', forecastAtRelease: '100', initialPrevious: '100', previous: '100',
    firstRevisedPrevious: '100', revisedPrevious: '400'
  };
  const snapshot = buildCalendarSnapshot('EURUSD', new Date('2026-07-22T12:05:00Z'), [event]);
  assert.equal(snapshot.features[9], 1);
  // USD is the quote leg of EURUSD, hence the negative orientation.  The
  // first 110-vs-100 release is small; the revised 500-vs-100 value would be
  // a much larger surprise if the immutable fields were ignored.
  assert.ok(Math.abs(snapshot.features[11]) < 0.1);
  assert.ok(snapshot.features[13] === 0);
  const actualRevisionIndex = CALENDAR_SNAPSHOT_FEATURE_NAMES.indexOf('cal_last_actual_revision_delta');
  assert.ok(Math.abs(snapshot.features[actualRevisionIndex]) < Number.EPSILON, 'revision observed after the decision must stay hidden');
  const observedRevision = buildCalendarSnapshot('EURUSD', new Date('2026-07-22T12:05:00Z'), [{ ...event, lastObservedAt: '2026-07-22T12:02:00Z' }]);
  assert.notEqual(observedRevision.features[actualRevisionIndex], 0, 'revision observed before the decision may be exposed');
});

test('economic-event ingest preserves first release fields across provider revisions', async () => {
  let stored: Record<string, any> | null = null;
  const events = {
    findOne: () => ({ lean: async () => stored }),
    updateOne: async (_filter: unknown, update: any) => {
      const overlappingPaths = Object.keys(update.$set ?? {}).filter((key) =>
        Object.prototype.hasOwnProperty.call(update.$setOnInsert ?? {}, key)
      );
      assert.deepEqual(overlappingPaths, [], 'Mongo update operators must not write the same path');
      stored = { ...(stored ?? {}), ...(update.$set ?? {}), ...(update.$setOnInsert ?? {}) };
      return { upsertedCount: 1, modifiedCount: 1 };
    }
  };
  const observations = { updateOne: async () => ({ upsertedCount: 1 }) };
  const service = new EconomicEventsService(events as any, observations as any);
  const base = {
    eventName: 'CPI YoY', country: 'United States', currency: 'USD', scheduledAt: '2026-07-22T12:00:00Z',
    forecast: '100', previous: '100', impactLevel: 'high' as const, source: 'TEST', sourceEventKey: 'cpi-2026-07', rawPayload: {}
  };
  await service.ingest({ ...base, actual: '110', observedAt: '2026-07-22T12:00:01Z' });
  const firstRelease = { firstActual: stored?.firstActual, firstForecastAtRelease: stored?.firstForecastAtRelease, initialPrevious: stored?.initialPrevious, firstActualAvailableAt: stored?.firstActualAvailableAt };
  await service.ingest({ ...base, actual: '500', revisedPrevious: '400', revision: 1, observedAt: '2026-07-22T13:00:01Z' });
  assert.equal(stored?.firstActual, firstRelease.firstActual);
  assert.equal(stored?.firstForecastAtRelease, firstRelease.firstForecastAtRelease);
  assert.equal(stored?.initialPrevious, firstRelease.initialPrevious);
  assert.equal(new Date(stored?.firstActualAvailableAt).toISOString(), new Date(firstRelease.firstActualAvailableAt).toISOString());
  assert.equal(stored?.actual, '500');
  assert.equal(stored?.revisedPrevious, '400');
});

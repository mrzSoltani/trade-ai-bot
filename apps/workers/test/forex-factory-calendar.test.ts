import assert from 'node:assert/strict';
import test from 'node:test';
import { calendarIngestSecret } from '../src/forex-factory-calendar';

test('calendar ingest uses its dedicated secret when configured', () => {
  assert.equal(calendarIngestSecret({
    CALENDAR_INGEST_SECRET: 'calendar-secret-value',
    API_INTERNAL_SECRET: 'general-api-secret-value'
  }), 'calendar-secret-value');
});

test('calendar ingest falls back to the API secret only when dedicated secret is absent', () => {
  assert.equal(calendarIngestSecret({
    API_INTERNAL_SECRET: 'general-api-secret-value'
  }), 'general-api-secret-value');
});

test('calendar ingest fails closed instead of sending a placeholder secret', () => {
  assert.equal(calendarIngestSecret({}), '');
});

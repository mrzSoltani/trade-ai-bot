import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildLatestDecisionExport,
  DECISION_EXPORT_FALLBACK_SCHEMA_VERSION
} from '../src/decision-export';

test('latest decision export contains only the first decision and narrow metadata', () => {
  const first = {
    decisionId: 'decision-1',
    symbol: 'XAUUSD',
    action: 'buy',
    explanationFa: 'روند و مومنتوم هم‌جهت بودند'
  };
  const result = buildLatestDecisionExport({
    schemaVersion: 'decision-journal-report-v1',
    generatedAt: '2026-07-28T20:00:00.000Z',
    summary: { total: 99 },
    learningPolicy: { automaticExecutionMutation: false },
    decisions: [first, { decisionId: 'decision-2' }],
    internalSecret: 'must-not-be-exported'
  }, new Date('2026-07-28T20:01:00.000Z'));

  assert.equal(result.available, true);
  if (!result.available) return;
  assert.equal(result.filename, 'latest-model-decision.json');
  assert.equal(Buffer.from(result.json, 'utf8').toString('utf8').includes('هم‌جهت'), true);

  const payload = JSON.parse(result.json) as Record<string, any>;
  assert.deepEqual(Object.keys(payload), ['metadata', 'decision']);
  assert.deepEqual(payload.metadata, {
    schemaVersion: 'decision-journal-report-v1',
    generatedAt: '2026-07-28T20:00:00.000Z',
    exportedAt: '2026-07-28T20:01:00.000Z'
  });
  assert.deepEqual(payload.decision, first);
  assert.equal(result.json.includes('decision-2'), false);
  assert.equal(result.json.includes('must-not-be-exported'), false);
  assert.equal(result.json.includes('learningPolicy'), false);
  assert.equal(result.json.includes('summary'), false);
});

test('latest decision export reports no data for missing or invalid decisions', () => {
  assert.deepEqual(buildLatestDecisionExport({ decisions: [] }), { available: false });
  assert.deepEqual(buildLatestDecisionExport({ decisions: [null] }), { available: false });
  assert.deepEqual(buildLatestDecisionExport(null), { available: false });
});

test('latest decision export uses fallback metadata without copying other fields', () => {
  const result = buildLatestDecisionExport({
    generatedAt: 123,
    decisions: [{ symbol: 'EURUSD', action: 'no_trade' }],
    token: 'not-exported'
  }, new Date('invalid'));

  assert.equal(result.available, true);
  if (!result.available) return;
  const payload = JSON.parse(result.json) as Record<string, any>;
  assert.deepEqual(payload.metadata, {
    schemaVersion: DECISION_EXPORT_FALLBACK_SCHEMA_VERSION,
    generatedAt: null,
    exportedAt: '1970-01-01T00:00:00.000Z'
  });
  assert.equal(result.json.includes('not-exported'), false);
});

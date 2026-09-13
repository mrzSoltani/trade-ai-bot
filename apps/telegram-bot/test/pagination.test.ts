import test from 'node:test';
import assert from 'node:assert/strict';
import { paginatePayload } from '../src/pagination';

const payload = {
  signals: [
    { id: 1 },
    { id: 2 },
    { id: 3 },
    { id: 4 },
    { id: 5 }
  ],
  generatedAt: '2026-07-21T00:00:00.000Z'
};

test('pagination represents an empty collection as one empty page', () => {
  const result = paginatePayload({ signals: [] }, 'signals', 0, 5);

  assert.equal(result.page, 0);
  assert.equal(result.pages, 1);
  assert.equal(result.total, 0);
  assert.deepEqual(result.value.signals, []);
});

test('pagination returns the first page and preserves the rest of the payload', () => {
  const result = paginatePayload(payload, 'signals', 0, 2);

  assert.equal(result.page, 0);
  assert.equal(result.pages, 3);
  assert.equal(result.total, 5);
  assert.deepEqual(result.value.signals, [{ id: 1 }, { id: 2 }]);
  assert.equal(result.value.generatedAt, payload.generatedAt);
});

test('pagination returns a requested middle page', () => {
  const result = paginatePayload(payload, 'signals', 1, 2);

  assert.equal(result.page, 1);
  assert.equal(result.pages, 3);
  assert.equal(result.total, 5);
  assert.deepEqual(result.value.signals, [{ id: 3 }, { id: 4 }]);
});

test('pagination clamps a page beyond the collection to the last page', () => {
  const result = paginatePayload(payload, 'signals', 99, 2);

  assert.equal(result.page, 2);
  assert.equal(result.pages, 3);
  assert.equal(result.total, 5);
  assert.deepEqual(result.value.signals, [{ id: 5 }]);
});

import 'reflect-metadata';
import assert from 'node:assert/strict';
import test from 'node:test';
import { researchTimeframes } from '../src/research/market-data.dto';

test('research market-data allowlist includes coordination and daily context timeframes', () => {
  assert.ok(researchTimeframes.includes('M5'));
  assert.ok(researchTimeframes.includes('H4'));
  assert.ok(researchTimeframes.includes('D1'));
});

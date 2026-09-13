import assert from 'node:assert/strict';
import test from 'node:test';
import { buildLanguageProgressChart } from '../src/language-progress-chart';

test('language progress chart does not fabricate absent history', () => {
  const result = buildLanguageProgressChart({ points: [] });
  assert.equal(result.ok, false);
});

test('language progress chart renders finite independent-test telemetry', () => {
  const result = buildLanguageProgressChart({
    points: [{
      runId: 'language-1',
      occurredAt: '2026-08-04T10:00:00.000Z',
      resultStatus: 'trained',
      samples: 500,
      trustedTeacherSamples: 300,
      testSamples: 45,
      eventMacroF1: .72,
      impactMacroF1: .68,
      currencyMacroF1: .75,
      toneMacroF1: .61
    }]
  });
  assert.equal(result.ok, true);
  if (!result.ok) return;
  assert.match(result.chart.svg, /Macro-F1/);
  assert.match(result.chart.caption, /مدل زبان/);
  assert.doesNotMatch(result.chart.svg, /NaN|Infinity/);
});

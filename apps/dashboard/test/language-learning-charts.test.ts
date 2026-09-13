import assert from 'node:assert/strict';
import test from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import {
  buildLanguageLearningView,
  LanguageLearningCharts
} from '../components/language-learning-charts';

test('language learning view rejects malformed points and never fabricates metrics', () => {
  const view = buildLanguageLearningView({
    schedule: { intervalSeconds: 3600 },
    points: [
      { occurredAt: 'invalid', samples: 99 },
      {
        runId: 'lang-1',
        occurredAt: '2026-08-04T10:00:00.000Z',
        resultStatus: 'trained',
        samples: 500,
        trustedTeacherSamples: 300,
        eventMacroF1: .72,
        impactMacroF1: Number.NaN
      }
    ]
  });
  assert.equal(view.points.length, 1);
  assert.equal(view.points[0]?.eventMacroF1, .72);
  assert.equal(view.points[0]?.impactMacroF1, null);
});

test('language learning charts render independent-test metrics and corpus growth', () => {
  const markup = renderToStaticMarkup(createElement(LanguageLearningCharts, {
    progress: {
      schedule: { intervalSeconds: 3600 },
      points: [{
        runId: 'lang-1',
        occurredAt: '2026-08-04T10:00:00.000Z',
        resultStatus: 'trained',
        samples: 500,
        testSamples: 45,
        trustedTeacherSamples: 300,
        eventMacroF1: .72,
        impactMacroF1: .68,
        currencyMacroF1: .75,
        toneMacroF1: .61
      }]
    }
  }));
  assert.match(markup, /Macro-F1/);
  assert.match(markup, /معلم مستقل/);
  assert.doesNotMatch(markup, /NaN|Infinity/);
});

test('skipped attempts do not evict the latest actually trained language model', () => {
  const view = buildLanguageLearningView({
    points: [
      { runId: 'trained', occurredAt: '2026-08-04T10:00:00Z', resultStatus: 'trained', samples: 500, eventMacroF1: .7 },
      ...Array.from({ length: 14 }, (_, index) => ({
        runId: `skip-${index}`,
        occurredAt: `2026-08-05T${String(index).padStart(2, '0')}:00:00Z`,
        resultStatus: 'skipped',
        samples: 20_000
      }))
    ]
  });
  assert.equal(view.attempts.length, 12);
  assert.equal(view.attempts.at(-1)?.resultStatus, 'skipped');
  assert.equal(view.points.length, 1);
  assert.equal(view.points[0]?.runId, 'trained');
});

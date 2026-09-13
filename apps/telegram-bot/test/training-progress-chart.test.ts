import assert from 'node:assert/strict';
import test from 'node:test';
import { buildTrainingProgressChart } from '../src/training-progress-chart';

const fixture = {
  generatedAt: '2026-07-25T12:00:00.000Z',
  points: [
    {
      bundleId: 'bundle-1<&',
      finishedAt: '2026-07-25T10:00:00.000Z',
      status: 'rejected',
      headCount: 3,
      passedHeads: 0,
      thisRun: {
        walkForwardEvaluations: 27,
        validationHeadSamples: 4000,
        holdoutHeadSamples: 3000
      },
      cumulative: {
        walkForwardEvaluations: 27,
        validationHeadSamples: 4000,
        holdoutHeadSamples: 3000,
        distinctDatasetVersions: 3
      },
      evidence: { marketWindowAdvanced: true },
      quality: { bundleGatePassed: false, heads: [{}, {}, {}] }
    },
    {
      bundleId: 'bundle-2',
      finishedAt: '2026-07-25T11:00:00.000Z',
      status: 'trained',
      headCount: 3,
      passedHeads: 3,
      thisRun: {
        walkForwardEvaluations: 27,
        validationHeadSamples: 4200,
        holdoutHeadSamples: 3200
      },
      cumulative: {
        walkForwardEvaluations: 54,
        validationHeadSamples: 8200,
        holdoutHeadSamples: 6200,
        distinctDatasetVersions: 6
      },
      evidence: { marketWindowAdvanced: true },
      quality: { bundleGatePassed: true, heads: [{}, {}, {}] }
    }
  ],
  prequentialShadow: {
    available: true,
    matured: 12,
    active: 5
  }
};

test('training progress chart uses recorded cumulative metrics and escapes lineage text', () => {
  const result = buildTrainingProgressChart(fixture);
  assert.equal(result.ok, true);
  if (!result.ok) return;
  assert.equal(result.chart.filename, 'unified-training-progress.svg');
  assert.match(result.chart.svg, /^<\?xml[^]*<svg /);
  assert.match(result.chart.svg, /54/);
  assert.match(result.chart.svg, /6,200|۶٬۲۰۰/);
  assert.match(result.chart.svg, /bundle-1&lt;&amp;/);
  assert.equal(result.chart.svg.includes('bundle-1<&'), false);
  assert.match(result.chart.caption, /54|۵۴/);
  assert.ok(Buffer.byteLength(result.chart.svg, 'utf8') < 100_000);
});

test('training progress chart refuses to invent a series without completed bundles', () => {
  const result = buildTrainingProgressChart({ points: [] });
  assert.equal(result.ok, false);
  if (result.ok) return;
  assert.match(result.message, /نمودار ساختگی تولید نشد/);
});

test('training progress chart reconstructs cumulative counters only from real run values', () => {
  const result = buildTrainingProgressChart({
    points: [
      { bundleId: 'a', thisRun: { walkForwardEvaluations: 9, holdoutHeadSamples: 100 }, cumulative: {} },
      { bundleId: 'b', thisRun: { walkForwardEvaluations: 12, holdoutHeadSamples: 120 }, cumulative: {} }
    ]
  });
  assert.equal(result.ok, true);
  if (!result.ok) return;
  assert.match(result.chart.caption, /21|۲۱/);
  assert.match(result.chart.caption, /220|۲۲۰/);
});

test('missing metrics, head evidence, and Shadow counters remain N/A', () => {
  const result = buildTrainingProgressChart({
    points: [{
      bundleId: 'missing-evidence',
      finishedAt: '2026-07-25T12:00:00.000Z',
      status: 'unknown',
      // A bundle-level flag must not fabricate three passing heads.
      quality: { bundleGatePassed: true }
    }]
  });
  assert.equal(result.ok, true);
  if (!result.ok) return;
  assert.match(result.chart.caption, /Head قبول\/کل: N\/A/);
  assert.match(result.chart.caption, /Shadow بالغ: N\/A/);
  assert.match(result.chart.svg, /heads N\/A/);
  assert.match(result.chart.svg, /N\/A · no data/);
  assert.equal(result.chart.svg.includes('heads 3/3'), false);
  assert.equal(result.chart.svg.includes('هنوز صفر'), false);
});

test('explicit zero is retained while a missing cumulative point creates a gap', () => {
  const result = buildTrainingProgressChart({
    points: [
      {
        bundleId: 'known-zero',
        finishedAt: '2026-07-25T10:00:00.000Z',
        status: 'rejected',
        heads: [
          { quality: { gatePassed: false } },
          { quality: { gatePassed: false } },
          { quality: { gatePassed: false } }
        ],
        thisRun: { walkForwardEvaluations: 0, holdoutHeadSamples: 0 },
        cumulative: { walkForwardEvaluations: 0, holdoutHeadSamples: 0 },
        prequentialShadow: { available: false, maturedPredictions: 0, activePredictions: 0 }
      },
      {
        bundleId: 'metric-gap',
        finishedAt: '2026-07-25T11:00:00.000Z',
        status: 'partial',
        heads: []
      }
    ]
  });
  assert.equal(result.ok, true);
  if (!result.ok) return;
  assert.match(result.chart.svg, /known-zero \| rejected \| heads 0\/3/);
  assert.match(result.chart.svg, /metric-gap \| N\/A/);
  assert.match(result.chart.caption, /N\/A ارزیابی Walk-forward/);
  assert.match(result.chart.caption, /Shadow بالغ: N\/A/);
});

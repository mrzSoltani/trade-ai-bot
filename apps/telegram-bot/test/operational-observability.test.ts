import test from 'node:test';
import assert from 'node:assert/strict';
import { buildOperationalChart, summarizeOperationalPayload } from '../src/operational-observability';

const fixture = {
  generatedAt: '2026-07-23T12:00:00.000Z',
  system: {
    tradingMode: 'demo',
    liveTradingSupported: false,
    candidateDemoOrderExecutionConfigured: true
  },
  research: {
    candles: 1_000,
    ticks: 2_000,
    technicalFeatures: 900,
    datasetManifests: 3,
    brokerMetadataVersions: 4,
    latestCandleAt: '2026-07-23T11:59:00.000Z',
    latestTickAt: '2026-07-23T11:59:30.000Z',
    latestReactionAt: null,
    marketObservationSchemaVersion: 'market<&v2',
    unifiedStateVersion: 'state-v5'
  },
  unified: {
    inferenceMode: 'candidate_demo',
    bundleReady: true,
    paperEvaluationEnabled: true,
    paperUsesTrainedHeads: true,
    executionEnabled: false,
    legacyExecutionLocked: true,
    candidateDemoExecutionConfigured: true,
    recentDecisions: [{
      symbol: 'EUR<&USD',
      timestamp: '2026-07-23T11:59:00.000Z',
      decision: 'abstain',
      confidence: 0.55,
      newsQuality: 'complete',
      calendarQuality: 'missing',
      heads: [
        { status: 'predicted', prediction: 1, pUp: 0.8, pFlat: 0.1, pDown: 0.1 },
        { status: 'predicted', prediction: -1, pUp: 0.1, pFlat: 0.1, pDown: 0.8 }
      ]
    }]
  },
  risk: { blockedSignalsLast24h: 2 },
  feedback: { overall: { labeledPredictions: 40, activeHitRate: 0.6 } },
  agents: { summary: { total: 10, online: 9, errors: 1 } }
};

test('summary derives current freshness and head disagreement but leaves missing regime explicit', () => {
  const summary = summarizeOperationalPayload(fixture);

  assert.equal(summary.freshness.find((item) => item.id === 'candle')?.state, 'fresh');
  assert.equal(summary.gates.find((gate) => gate.id === 'paper_shadow')?.state, 'ready');
  assert.equal(summary.gates.find((gate) => gate.id === 'candidate_demo')?.state, 'ready');
  assert.equal(summary.gates.find((gate) => gate.id === 'live_execution')?.state, 'blocked');
  assert.equal(summary.telemetry.disagreement, 0.5);
  assert.equal(summary.telemetry.regime, null);
  assert.equal(summary.demoConfigured, true);
  assert.equal(summary.liveReady, false);
});

test('operational SVG is bounded, escapes API text, and labels missing telemetry without synthetic values', () => {
  const chart = buildOperationalChart(fixture);

  assert.equal(chart.filename, 'operational-readiness.svg');
  assert.match(chart.caption, /Demo MT5: CONFIGURED/);
  assert.match(chart.caption, /Live: NOT READY/);
  assert.match(chart.svg, /^<\?xml[^]*<svg /);
  assert.match(chart.svg, /LIVE NOT READY/);
  assert.match(chart.svg, /MT5 DEMO DIRECT CONFIGURED/);
  assert.match(chart.svg, /MISSING/);
  assert.match(chart.svg, /EUR&lt;&amp;USD/);
  assert.match(chart.svg, /market&lt;&amp;v2/);
  assert.equal(chart.svg.includes('EUR<&USD'), false);
  assert.equal(chart.svg.includes('<script'), false);
  assert.equal(chart.svg.includes('<image'), false);
  assert.ok(Buffer.byteLength(chart.svg, 'utf8') < 100_000);
});

import assert from 'node:assert/strict';
import test from 'node:test';
import { newsAnalysisSchema } from '@forex-ai/schemas';
import { rawNewsAnalysisLookup } from '../src/ai-analysis/ai-analysis.module';
import { localConservativeNewsAnalysis } from '../src/ai-analysis/local-news-analysis';

test('local fallback classifies high-impact topics without inventing a trade direction', () => {
  const result = localConservativeNewsAnalysis({
    title: 'Federal Reserve interest rate decision',
    body: 'The central bank published its decision.',
    source: 'Federal Reserve'
  });

  assert.equal(newsAnalysisSchema.safeParse(result).success, true);
  assert.equal(result.currency, 'USD');
  assert.equal(result.impact_level, 'high');
  assert.equal(result.trade_permission, 'alert_only');
  assert.equal(result.expected_bias.EURUSD, 'unknown');
  assert.ok(result.affected_symbols.includes('EURUSD'));
  assert.match(result.summary_fa, /فدرال|Federal Reserve|نرخ|خبر/);
});

test('local fallback keeps unrecognized news non-tradable', () => {
  const result = localConservativeNewsAnalysis({
    title: 'Company publishes a general update',
    body: '',
    source: 'Example'
  });

  assert.equal(result.trade_permission, 'no_trade');
  assert.equal(result.affected_symbols.length, 0);
  assert.equal(result.tone, 'unknown');
});

test('local fallback recognizes explicit Dow Jones news without inventing direction', () => {
  const result = localConservativeNewsAnalysis({
    title: 'Dow Jones and Wall Street close after a volatile session',
    body: 'US stocks moved sharply while investors assessed the outlook.',
    source: 'Example'
  });

  assert.ok(result.affected_symbols.includes('DJIUSD'));
  assert.equal(result.expected_bias.DJIUSD, 'unknown');
  assert.equal(result.trade_permission, 'no_trade');
});

test('news backfill binds analysis to its exact raw record', () => {
  const id = { toString: () => 'raw-news-2' };
  assert.deepEqual(rawNewsAnalysisLookup('same-content', id), { _id: id });
  assert.deepEqual(rawNewsAnalysisLookup('same-content'), {
    contentHash: 'same-content'
  });
});

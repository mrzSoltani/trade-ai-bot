import test from 'node:test';
import assert from 'node:assert/strict';
import { newsAnalysisSchema } from '@forex-ai/schemas';
const base = { event_type: 'central_bank', country: 'US', currency: 'USD', affected_symbols: ['EURUSD'], tone: 'hawkish', impact_level: 'high', expected_bias: { EURUSD: 'bearish', GBPUSD: 'neutral', USDJPY: 'bullish', XAUUSD: 'bearish', DJIUSD: 'unknown', USD: 'bullish', EUR: 'neutral', GBP: 'neutral', JPY: 'neutral', risk_sentiment: 'neutral' }, confidence: .8, complexity: 'low', trade_permission: 'eligible_after_risk_check', summary: 'test', reason: 'test', title_fa: 'عنوان آزمایشی', summary_fa: 'خلاصه آزمایشی', reason_fa: 'دلیل آزمایشی', market_impact_fa: 'اثر احتمالی آزمایشی' };
test('rejects AI output that makes low-confidence news trade eligible', () => { assert.equal(newsAnalysisSchema.safeParse({ ...base, confidence: .4 }).success, false); });
test('accepts bounded structured language evidence without granting execution', () => {
  const result = newsAnalysisSchema.safeParse({
    ...base,
    trade_permission: 'alert_only',
    structured_signals: {
      schema_version: 'news-language-structured-v2',
      model_version: 'multilingual_news_understanding-v2',
      event_family: 'inflation',
      currencies: ['USD'],
      countries: ['US'],
      central_banks: [],
      event_phase: 'released',
      time_horizon: 'immediate',
      stance: 'unknown',
      risk_sentiment: 'unknown',
      numeric_claims: [{
        role: 'actual',
        raw_value: '3.2%',
        value: 3.2,
        unit: 'percent',
        direction: 'unknown',
        comparison: 'above_forecast'
      }],
      uncertainty_flags: [],
      quality_flags: [],
      structured_confidence: .84,
      abstained: false
    }
  });
  assert.equal(result.success, true);
  if (result.success) {
    assert.equal(result.data.structured_signals?.numeric_claims[0]?.role, 'actual');
    assert.equal(result.data.trade_permission, 'alert_only');
  }
});
test('structured abstention cannot be promoted to a trade-eligible news item', () => {
  const parsed = newsAnalysisSchema.safeParse({
    ...base,
    structured_signals: {
      schema_version: 'news-language-structured-v2',
      event_family: 'geopolitical',
      currencies: [],
      countries: [],
      central_banks: [],
      event_phase: 'unknown',
      time_horizon: 'immediate',
      stance: 'unknown',
      risk_sentiment: 'risk_off',
      numeric_claims: [],
      uncertainty_flags: ['RUMOR_OR_UNCONFIRMED'],
      quality_flags: ['ABSTAINED_FROM_ACTIONABLE_CLASSIFICATION'],
      structured_confidence: .4,
      abstained: true
    }
  });
  assert.equal(parsed.success, false);
});

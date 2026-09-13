import { z } from 'zod';

const expectedBias = z.enum(['bullish', 'bearish', 'neutral', 'unknown']);
export const newsNumericClaimSchema = z.object({
  role: z.enum(['actual', 'forecast', 'previous', 'revised', 'change', 'target', 'other']),
  raw_value: z.string().min(1).max(80),
  value: z.number().finite(),
  unit: z.enum(['percent', 'basis_points', 'index', 'currency', 'count', 'rate', 'unknown']),
  direction: z.enum(['up', 'down', 'unchanged', 'unknown']),
  comparison: z.enum(['above_forecast', 'below_forecast', 'in_line', 'not_applicable', 'unknown'])
});
export const newsStructuredSignalsSchema = z.object({
  schema_version: z.string().min(1).max(100),
  model_version: z.string().min(1).max(180).optional(),
  event_family: z.enum([
    'central_bank', 'inflation', 'labor_market', 'growth', 'activity',
    'consumption', 'trade', 'housing', 'fiscal', 'geopolitical',
    'commodity', 'corporate_market', 'market_news', 'other'
  ]),
  currencies: z.array(z.string().min(2).max(8)).max(12),
  countries: z.array(z.string().min(2).max(16)).max(12),
  central_banks: z.array(z.string().min(2).max(16)).max(12),
  event_phase: z.enum(['scheduled', 'pre_release', 'released', 'revised', 'commentary', 'unknown']),
  time_horizon: z.enum(['immediate', 'intraday', 'multiday', 'structural', 'unknown']),
  stance: z.enum(['hawkish', 'dovish', 'mixed', 'neutral', 'unknown']),
  risk_sentiment: z.enum(['risk_on', 'risk_off', 'neutral', 'unknown']),
  numeric_claims: z.array(newsNumericClaimSchema).max(12),
  uncertainty_flags: z.array(z.string().min(1).max(100)).max(24),
  quality_flags: z.array(z.string().min(1).max(120)).max(32),
  structured_confidence: z.number().min(0).max(1),
  task_confidences: z.record(z.string(), z.number().min(0).max(1)).optional(),
  abstained: z.boolean().optional()
});
export const newsAnalysisSchema = z.object({
  event_type: z.string().min(1),
  country: z.string().nullable(),
  currency: z.string().nullable(),
  affected_symbols: z.array(z.enum(['EURUSD', 'GBPUSD', 'USDJPY', 'XAUUSD', 'DJIUSD'])),
  tone: z.enum(['hawkish', 'dovish', 'bullish', 'bearish', 'neutral', 'mixed', 'unknown']),
  impact_level: z.enum(['low', 'medium', 'high']),
  expected_bias: z.object({
    EURUSD: expectedBias, GBPUSD: expectedBias, USDJPY: expectedBias, XAUUSD: expectedBias, DJIUSD: expectedBias,
    USD: expectedBias, EUR: expectedBias, GBP: expectedBias, JPY: expectedBias,
    risk_sentiment: z.enum(['risk_on', 'risk_off', 'neutral', 'unknown'])
  }),
  confidence: z.number().min(0).max(1),
  complexity: z.enum(['low', 'medium', 'high']),
  trade_permission: z.enum(['no_trade', 'alert_only', 'wait_for_confirmation', 'eligible_after_risk_check']),
  summary: z.string(),
  reason: z.string(),
  title_fa: z.string().min(1).max(600),
  summary_fa: z.string().min(1).max(1500),
  reason_fa: z.string().min(1).max(1500),
  market_impact_fa: z.string().min(1).max(1800),
  structured_signals: newsStructuredSignalsSchema.optional()
}).superRefine((value, context) => {
  if (value.confidence < 0.6 && value.trade_permission === 'eligible_after_risk_check') {
    context.addIssue({ code: z.ZodIssueCode.custom, message: 'Low confidence cannot be trade eligible.' });
  }
  if (value.complexity === 'high' && value.trade_permission === 'eligible_after_risk_check') {
    context.addIssue({ code: z.ZodIssueCode.custom, message: 'High complexity cannot be trade eligible.' });
  }
  if (value.structured_signals?.abstained === true && value.trade_permission === 'eligible_after_risk_check') {
    context.addIssue({ code: z.ZodIssueCode.custom, message: 'An abstained language model cannot be trade eligible.' });
  }
  if (value.structured_signals?.uncertainty_flags.includes('RUMOR_OR_UNCONFIRMED') && value.trade_permission === 'eligible_after_risk_check') {
    context.addIssue({ code: z.ZodIssueCode.custom, message: 'Rumor or unconfirmed language cannot be trade eligible.' });
  }
});
export type NewsAnalysis = z.infer<typeof newsAnalysisSchema>;

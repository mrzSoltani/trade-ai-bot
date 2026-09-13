export type Direction = 'buy' | 'sell' | 'wait' | 'no_trade';
export type Strategy = 'standard' | 'fast_scalp' | 'rl_demo' | 'unified_candidate' | 'unified_learning_canary';
export type RiskStatus = 'allowed' | 'blocked';
export type TradingMode = 'demo';

export interface ApiResponse<T> {
  success: boolean;
  data: T | null;
  error: string | null;
  meta: Record<string, unknown> | null;
}

export interface Signal {
  signal_id: string;
  symbol: string;
  timeframe: string;
  timestamp: string;
  direction: Direction;
  confidence: number;
  technical_score: number;
  news_score: number;
  macro_score: number;
  regime_score: number;
  risk_score: number;
  model_prediction_score: number;
  final_score: number;
  risk_status: RiskStatus;
  risk_block_reasons: string[];
  reason: string[];
  invalidation_conditions: string[];
  source_model_versions: Record<string, string>;
  strategy?: Strategy;
  directional_mass?: number;
  conditional_confidence?: number;
  unconditional_direction_probability?: number;
  confidence_basis?: 'unconditional_direction_probability';
}

export interface RiskDecision {
  allowed: boolean;
  reasons: string[];
  severity: 'info' | 'warning' | 'critical';
  recommended_action: 'allow' | 'block' | 'alert_only' | 'wait';
}

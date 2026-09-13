import {
  IsBoolean,
  IsDateString,
  IsIn,
  IsInt,
  IsNumber,
  IsOptional,
  IsString,
  Matches,
  MaxLength,
  Min
} from 'class-validator';

export class CheckRiskDto {
  @IsString() symbol!: 'EURUSD' | 'GBPUSD' | 'USDJPY' | 'XAUUSD' | 'DJIUSD';
  @IsIn(['buy', 'sell']) direction!: 'buy' | 'sell';
  @IsOptional() @IsIn(['standard', 'fast_scalp', 'rl_demo', 'unified_candidate', 'unified_learning_canary']) strategy: 'standard' | 'fast_scalp' | 'rl_demo' | 'unified_candidate' | 'unified_learning_canary' = 'standard';
  @IsOptional() @IsIn(['approved', 'deployed', 'evaluated', 'approved_for_research', 'trained_demo_candidate', 'rejected_exploration', 'rejected_learning_canary']) modelStatus?: 'approved' | 'deployed' | 'evaluated' | 'approved_for_research' | 'trained_demo_candidate' | 'rejected_exploration' | 'rejected_learning_canary';
  @IsNumber() @Min(0) confidence!: number;
  @IsNumber() @Min(0) spreadPoints!: number;
  @IsNumber() @Min(0) entryPrice!: number;
  @IsOptional() @IsNumber() stopLoss?: number;
  @IsOptional() @IsNumber() takeProfit?: number;
  @IsNumber() @Min(0) dailyDrawdown!: number;
  @IsNumber() @Min(0) totalDrawdown!: number;
  @IsNumber() @Min(0) openPositions!: number;
  @IsNumber() @Min(0) tradesToday!: number;
  @IsNumber() @Min(0) consecutiveLosses!: number;
  @IsNumber() @Min(0) marketDataAgeSeconds!: number;
  @IsOptional() @IsNumber() @Min(0) newsDataAgeSeconds?: number;
  @IsBoolean() isNewsBlackout!: boolean;
  @IsBoolean() newsRequired!: boolean;
  @IsOptional() @IsNumber() @Min(0) aiConfidence?: number;
  @IsOptional() @IsBoolean() isMartingale = false;
  @IsOptional() @IsBoolean() isGrid = false;

  // Broker-sourced account evidence. It remains optional for legacy lanes,
  // but Unified learning-canary evaluation requires it to be exactly true.
  @IsOptional() @IsBoolean()
  actualIsDemo?: boolean;

  // Immutable coordinator lineage. These fields are optional for legacy
  // strategies but are all mandatory (and fail closed) for the isolated
  // Unified learning canary in RiskService.
  @IsOptional() @IsString() @MaxLength(24) @Matches(/^[A-Z0-9._-]+$/)
  trainingSymbol?: string;

  @IsOptional() @IsString() @MaxLength(180)
  coordinatorBundleId?: string;

  @IsOptional() @IsString() @Matches(/^[a-f0-9]{64}$/)
  sourceModelVersionsHash?: string;

  @IsOptional() @IsString() @MaxLength(256) @Matches(/^[A-Za-z0-9_.:+-]+$/)
  decisionKey?: string;

  @IsOptional() @IsString() @Matches(/^[a-f0-9]{64}$/)
  featureVectorHash?: string;

  @IsOptional() @IsString() @IsIn(['unified-market-v7'])
  stateVersion?: string;

  @IsOptional() @IsInt() @Min(1)
  featureCount?: number;

  @IsOptional() @IsString() @IsIn(['single-symbol-supervised-v1'])
  trainingScopeContract?: string;
}

/**
 * Execution authorization is deliberately a separate contract from the
 * analytical `/risk/check` response.  Every field below is bound into a
 * short-lived HMAC authorization consumed by the MT5 boundary.
 */
export class AuthorizeRiskDto extends CheckRiskDto {
  @IsString() @Matches(/^[a-zA-Z0-9._:-]+$/) @MaxLength(160)
  signalId!: string;

  @IsString() @Matches(/^exec_v1_[a-f0-9]{32}$/)
  executionId!: string;

  @IsNumber() @Min(0.00000001)
  lot!: number;

  @IsString() @MaxLength(180)
  modelVersion!: string;

  @IsIn(['approved', 'deployed', 'evaluated', 'approved_for_research', 'trained_demo_candidate', 'rejected_exploration', 'rejected_learning_canary'])
  declare modelStatus: 'approved' | 'deployed' | 'evaluated' | 'approved_for_research' | 'trained_demo_candidate' | 'rejected_exploration' | 'rejected_learning_canary';

  @IsIn(['demo', 'live'])
  accountMode!: 'demo' | 'live';

  @IsString() @MaxLength(20)
  executionComment!: string;

  @IsDateString()
  riskSnapshotTimestamp!: string;

  @IsNumber() @Min(0.00000001)
  declare stopLoss: number;

  @IsNumber() @Min(0.00000001)
  declare takeProfit: number;
}

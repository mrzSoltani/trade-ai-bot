import { IsArray, IsBoolean, IsEnum, IsInt, IsNumber, IsObject, IsOptional, IsString, Length, Matches, Max, MaxLength, Min } from 'class-validator';
export class GenerateSignalDto {
  @IsString() symbol!: string; @IsString() timeframe!: string;
  @IsOptional() @IsEnum(['standard', 'fast_scalp', 'rl_demo', 'unified_candidate', 'unified_learning_canary']) strategy: 'standard' | 'fast_scalp' | 'rl_demo' | 'unified_candidate' | 'unified_learning_canary' = 'standard';
  @IsNumber() @Min(-1) @Max(1) technicalScore!: number; @IsNumber() @Min(-1) @Max(1) newsScore!: number;
  @IsNumber() @Min(-1) @Max(1) macroScore!: number; @IsNumber() @Min(-1) @Max(1) regimeScore!: number;
  @IsNumber() @Min(-1) @Max(1) riskScore!: number; @IsNumber() @Min(-1) @Max(1) modelPredictionScore!: number;
  @IsNumber() @Min(0) @Max(1) confidence!: number;
  @IsOptional() @IsBoolean() demoExploration = false;
  @IsOptional() @IsString() @Length(16, 256) @Matches(/^[A-Za-z0-9_.:+-]+$/) decisionKey?: string;
  @IsOptional() @IsString() @Length(16, 256) @Matches(/^[A-Za-z0-9_.:+-]+$/) candleExecutionKey?: string;
  @IsOptional() @IsNumber() @Min(0) @Max(1) directionalMass?: number;
  @IsOptional() @IsNumber() @Min(0) @Max(1) conditionalConfidence?: number;
  @IsOptional() @IsNumber() @Min(0) @Max(1) unconditionalDirectionProbability?: number;
  @IsOptional() @IsEnum(['unconditional_direction_probability']) confidenceBasis?: 'unconditional_direction_probability';
  @IsEnum(['no_trade', 'alert_only', 'wait_for_confirmation', 'eligible_after_risk_check']) aiTradePermission!: 'no_trade' | 'alert_only' | 'wait_for_confirmation' | 'eligible_after_risk_check';
  @IsOptional() @IsArray() @IsString({ each: true }) reasons?: string[];
  @IsOptional() @IsObject() sourceModelVersions?: Record<string, string>;
  @IsOptional() @IsObject() factorSnapshot?: Record<string, unknown>;
  @IsOptional() @IsString() @MaxLength(24) @Matches(/^[A-Z0-9._-]+$/) trainingSymbol?: string;
  @IsOptional() @IsString() @MaxLength(180) coordinatorBundleId?: string;
  @IsOptional() @IsString() @Matches(/^[a-f0-9]{64}$/) sourceModelVersionsHash?: string;
  @IsOptional() @IsString() @Matches(/^[a-f0-9]{64}$/) featureVectorHash?: string;
  @IsOptional() @IsString() @IsEnum(['unified-market-v7']) stateVersion?: string;
  @IsOptional() @IsInt() @Min(1) @Max(512) featureCount?: number;
  @IsOptional() @IsString() @IsEnum(['single-symbol-supervised-v1']) trainingScopeContract?: string;
  @IsOptional() @IsString() @IsEnum(['explicit_tagged_experience_only']) experienceUse?: string;
}

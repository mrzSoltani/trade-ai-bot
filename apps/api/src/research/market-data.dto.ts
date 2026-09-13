import { Type } from 'class-transformer';
import { IsArray, IsBoolean, IsIn, IsInt, IsISO8601, IsNumber, IsOptional, IsString, Max, MaxLength, Min, ValidateNested } from 'class-validator';

export const researchSymbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'XAUUSD', 'DJIUSD'] as const;
export type ResearchSymbol = typeof researchSymbols[number];
export const researchTimeframes = ['M1', 'M5', 'M15', 'H1', 'H4', 'D1'] as const;
export type ResearchTimeframe = typeof researchTimeframes[number];
const TECHNICAL_HISTORY_MINIMUM = 220;
export const TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT =
  'technical-feature-rebuild-slice-v1' as const;

export class MarketCandleDto {
  @IsISO8601() timestamp!: string;
  @IsOptional() @IsISO8601() sourceTimestamp?: string;
  @IsOptional() @IsISO8601() availableAt?: string;
  @IsOptional() @IsISO8601() brokerTimestamp?: string;
  @IsOptional() @IsInt() @Min(-50_400) @Max(50_400) brokerTimeOffsetSeconds?: number;
  @IsOptional() @IsString() @MaxLength(40) brokerSymbol?: string;
  @IsNumber() @Min(Number.EPSILON) open!: number;
  @IsNumber() @Min(Number.EPSILON) high!: number;
  @IsNumber() @Min(Number.EPSILON) low!: number;
  @IsNumber() @Min(Number.EPSILON) close!: number;
  @IsNumber() @Min(0) tickVolume!: number;
  @IsOptional() @IsNumber() @Min(0) realVolume?: number;
  @IsNumber() @Min(0) spread!: number;
  @IsOptional() @IsArray() @IsString({ each: true }) @MaxLength(64, { each: true }) qualityFlags?: string[];
}

export class IngestMarketCandlesDto {
  @IsIn(researchSymbols) symbol!: ResearchSymbol;
  @IsIn(researchTimeframes) timeframe!: ResearchTimeframe;
  @IsOptional() @IsBoolean() calculateFeatures: boolean = true;
  @IsOptional() @IsString() @MaxLength(80) brokerMetadataVersion?: string;
  @IsArray() @ValidateNested({ each: true }) @Type(() => MarketCandleDto) candles!: MarketCandleDto[];
}

export class MarketTickDto {
  @IsISO8601() timestamp!: string;
  @IsOptional() @IsISO8601() sourceTimestamp?: string;
  @IsOptional() @IsISO8601() brokerTimestamp?: string;
  @IsOptional() @IsInt() @Min(-50_400) @Max(50_400) brokerTimeOffsetSeconds?: number;
  @IsOptional() @IsString() @MaxLength(40) brokerSymbol?: string;
  @IsNumber() @Min(Number.EPSILON) bid!: number;
  @IsNumber() @Min(Number.EPSILON) ask!: number;
  @IsOptional() @IsNumber() @Min(Number.EPSILON) last?: number;
  @IsOptional() @IsNumber() @Min(0) volume?: number;
  @IsOptional() @IsNumber() @Min(0) volumeReal?: number;
  @IsOptional() @IsInt() @Min(0) flags?: number;
}

export class IngestMarketTicksDto {
  @IsIn(researchSymbols) symbol!: ResearchSymbol;
  @IsOptional() @IsIn(['history', 'live_snapshot']) captureMode: 'history' | 'live_snapshot' = 'history';
  @IsOptional() @IsString() @MaxLength(80) brokerMetadataVersion?: string;
  @IsArray() @ValidateNested({ each: true }) @Type(() => MarketTickDto) ticks!: MarketTickDto[];
}

const researchTimeframeDurationMs: Record<ResearchTimeframe, number> = {
  M1: 60_000,
  M5: 5 * 60_000,
  M15: 15 * 60_000,
  H1: 60 * 60_000,
  H4: 4 * 60 * 60_000,
  D1: 24 * 60 * 60_000
};

export function marketCandleValidationReasons(
  candle: Pick<MarketCandleDto, 'timestamp' | 'open' | 'high' | 'low' | 'close' | 'tickVolume' | 'realVolume' | 'spread'>,
  timeframe: ResearchTimeframe,
  observedAt = new Date()
): string[] {
  const reasons: string[] = [];
  const prices = [candle.open, candle.high, candle.low, candle.close];
  if (prices.some((value) => typeof value !== 'number' || !Number.isFinite(value) || value <= 0)) {
    reasons.push('NON_POSITIVE_OR_NON_FINITE_PRICE');
  } else {
    if (candle.low > Math.min(candle.open, candle.close)) reasons.push('LOW_ABOVE_BODY');
    if (candle.high < Math.max(candle.open, candle.close)) reasons.push('HIGH_BELOW_BODY');
    if (candle.high < candle.low) reasons.push('HIGH_BELOW_LOW');
  }
  if (!Number.isFinite(candle.tickVolume) || candle.tickVolume < 0) reasons.push('INVALID_TICK_VOLUME');
  if (candle.realVolume !== undefined && (!Number.isFinite(candle.realVolume) || candle.realVolume < 0)) reasons.push('INVALID_REAL_VOLUME');
  if (!Number.isFinite(candle.spread) || candle.spread < 0) reasons.push('INVALID_SPREAD');
  const openedMs = new Date(candle.timestamp).getTime();
  if (!Number.isFinite(openedMs)) {
    reasons.push('INVALID_TIMESTAMP');
  } else if (openedMs + researchTimeframeDurationMs[timeframe] > observedAt.getTime()) {
    reasons.push('CANDLE_NOT_CLOSED');
  }
  return [...new Set(reasons)];
}

export class RebuildTechnicalFeaturesDto {
  @IsIn(researchSymbols) symbol!: ResearchSymbol;
  @IsIn(researchTimeframes) timeframe!: ResearchTimeframe;
  @IsOptional() @IsInt() @Min(TECHNICAL_HISTORY_MINIMUM) @Max(2_000_000) historyLimit: number = 20_000;
  /**
   * A rebuild is deliberately one bounded chronological page per request.
   * The caller persists the returned range/cursor before requesting the next
   * page, so an HTTP timeout or process restart never loses acknowledged
   * progress.
   */
  @IsOptional() @IsInt() @Min(100) @Max(5_000) pageLimit?: number;
  @IsOptional() @IsISO8601() rangeStartTimestamp?: string;
  @IsOptional() @IsISO8601() rangeEndTimestamp?: string;
  @IsOptional() @IsISO8601() cursorTimestamp?: string;
  @IsOptional() @IsInt() @Min(0) @Max(2_000_000) processedCandles?: number;
  @IsOptional() @IsInt() @Min(0) @Max(2_000_000) expectedCandlesTarget?: number;
}

export class BrokerSymbolMetadataDto {
  @IsIn(researchSymbols) symbol!: ResearchSymbol;
  @IsString() @MaxLength(40) brokerSymbol!: string;
  @IsString() @MaxLength(120) accountServer!: string;
  @IsISO8601() observedAt!: string;
  @IsInt() @Min(0) @Max(16) digits!: number;
  @IsNumber() @Min(0) point!: number;
  @IsNumber() @Min(0) tickSize!: number;
  @IsNumber() tickValue!: number;
  @IsOptional() @IsNumber() tickValueProfit?: number;
  @IsOptional() @IsNumber() tickValueLoss?: number;
  @IsNumber() @Min(0) contractSize!: number;
  @IsNumber() @Min(0) volumeMin!: number;
  @IsNumber() @Min(0) volumeMax!: number;
  @IsNumber() @Min(0) volumeStep!: number;
  @IsInt() @Min(0) stopsLevel!: number;
  @IsInt() @Min(0) freezeLevel!: number;
  @IsInt() tradeMode!: number;
  @IsInt() fillingMode!: number;
  @IsOptional() @IsString() @MaxLength(20) currencyBase?: string;
  @IsOptional() @IsString() @MaxLength(20) currencyProfit?: string;
  @IsOptional() @IsString() @MaxLength(20) currencyMargin?: string;
  @IsOptional() @IsNumber() swapLong?: number;
  @IsOptional() @IsNumber() swapShort?: number;
  @IsOptional() @IsInt() swapMode?: number;
  @IsInt() @Min(-50_400) @Max(50_400) brokerTimeOffsetSeconds!: number;
}

export class IngestBrokerSymbolMetadataDto {
  @IsString() @MaxLength(80) metadataVersion: string = 'broker-symbol-v1';
  @IsArray() @ValidateNested({ each: true }) @Type(() => BrokerSymbolMetadataDto) symbols!: BrokerSymbolMetadataDto[];
}

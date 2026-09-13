import { IsISO8601, IsIn, IsNumber, IsObject, IsOptional, IsString, MaxLength, Min } from 'class-validator';

export class IngestEconomicEventDto {
  @IsString() @MaxLength(300) eventName!: string;
  @IsString() @MaxLength(100) country!: string;
  @IsString() @MaxLength(10) currency!: string;
  @IsISO8601() scheduledAt!: string;
  @IsOptional() actual?: string | number | null;
  @IsOptional() forecast?: string | number | null;
  @IsOptional() previous?: string | number | null;
  @IsOptional() @IsString() @MaxLength(30) unit?: string;
  @IsIn(['low', 'medium', 'high']) impactLevel!: 'low' | 'medium' | 'high';
  @IsString() @MaxLength(100) source!: string;
  @IsOptional() @IsString() @MaxLength(160) sourceEventId?: string;
  /**
   * Optional source-owned occurrence key.  A provider's `eventId` is often a
   * recurring series id (for example, weekly claims), not a release id.  The
   * collector/bridge can send this explicit key when it knows the provider's
   * occurrence semantics; otherwise the API derives a conservative key.
   */
  @IsOptional() @IsString() @MaxLength(240) sourceEventKey?: string;
  @IsOptional() @IsString() @MaxLength(160) eventTypeId?: string;
  @IsOptional() @IsString() @MaxLength(160) reportingPeriod?: string;
  @IsOptional() @IsISO8601() observedAt?: string;
  @IsOptional() @IsISO8601() actualAvailableAt?: string;
  @IsOptional() @IsISO8601() revisionObservedAt?: string;
  @IsOptional() @IsNumber() @Min(0) revision?: number;
  @IsOptional() @IsIn(['live_observed', 'reconstructed_backfill']) knowledgeMode?: 'live_observed' | 'reconstructed_backfill';
  @IsOptional() revisedPrevious?: string | number | null;
  @IsObject() rawPayload!: Record<string, unknown>;
}

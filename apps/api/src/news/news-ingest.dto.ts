import { IsISO8601, IsIn, IsObject, IsOptional, IsString, MaxLength } from 'class-validator';

const sourceTypes = ['GDELT', 'FED_RSS', 'BOE_RSS', 'ECB_RSS', 'MANUAL', 'OTHER'] as const;

export class IngestNewsDto {
  @IsString() @MaxLength(200) source!: string;
  @IsIn(sourceTypes) sourceType!: typeof sourceTypes[number];
  @IsString() @MaxLength(500) title!: string;
  @IsOptional() @IsString() @MaxLength(30_000) body?: string;
  @IsString() @MaxLength(2_000) url!: string;
  @IsOptional() @IsString() @MaxLength(20) language?: string;
  @IsISO8601() publishedAt!: string;
  @IsOptional() @IsObject() rawPayload?: Record<string, unknown>;
}


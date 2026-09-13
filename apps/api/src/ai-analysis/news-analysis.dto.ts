import { IsISO8601, IsOptional, IsString, MaxLength } from 'class-validator';
export class AnalyzeNewsDto {
  @IsString() @MaxLength(500) title!: string;
  @IsString() @MaxLength(30000) body!: string;
  @IsString() @MaxLength(200) source!: string;
  @IsOptional() @IsString() url?: string;
  @IsISO8601() publishedAt!: string;
  @IsISO8601() collectedAt!: string;
}


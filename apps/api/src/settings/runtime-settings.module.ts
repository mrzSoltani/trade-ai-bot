import { Body, Controller, ForbiddenException, Get, Headers, Injectable, Module, Param, Post, Query } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { IsDefined, IsIn, IsInt, IsObject, IsOptional, IsString, MaxLength, Min } from 'class-validator';
import { timingSafeEqual } from 'node:crypto';
import { ModelsModule } from '../database/models.module';
import { RuntimeSettingsService } from './runtime-settings.service';

class CreateSettingIntentDto {
  @IsString() @MaxLength(80) key!: string;
  @IsDefined() proposedValue!: unknown;
  @IsString() @MaxLength(120) actor!: string;
  @IsIn(['telegram', 'dashboard', 'internal']) channel!: 'telegram' | 'dashboard' | 'internal';
  @IsOptional() @IsString() @MaxLength(300) reason?: string;
}

class RequestControlActionDto {
  @IsIn(['standard_training', 'news_language_training', 'fast_scalp_training', 'rl_training', 'feedback_label', 'demo_session_reset']) action!: string;
  @IsString() @MaxLength(120) actor!: string;
  @IsIn(['telegram', 'dashboard', 'internal']) channel!: 'telegram' | 'dashboard' | 'internal';
  @IsOptional() @IsString() @MaxLength(300) reason?: string;
}

class CompleteControlActionDto {
  @IsIn(['completed', 'failed']) status!: 'completed' | 'failed';
  @IsString() @MaxLength(500) detail!: string;
  @IsOptional() @IsObject() result?: Record<string, unknown>;
}

class WorkerSettingsAppliedDto {
  @IsInt() @Min(0) revision!: number;
  @IsInt() @Min(0) applied!: number;
}

@Injectable()
class InternalGuard {
  constructor(private readonly config: ConfigService) {}
  assert(secret: string | undefined): void {
    const expected = this.config.getOrThrow<string>('API_INTERNAL_SECRET');
    const received = secret ?? '';
    if (received.length !== expected.length || !timingSafeEqual(Buffer.from(received), Buffer.from(expected))) throw new ForbiddenException('INTERNAL_SECRET_REQUIRED');
  }
}

@Controller('settings')
class RuntimeSettingsController {
  constructor(private readonly runtime: RuntimeSettingsService, private readonly guard: InternalGuard) {}

  @Get('runtime') runtimeSettings(): Promise<Record<string, unknown>> { return this.runtime.snapshot() as Promise<Record<string, unknown>>; }
  @Post('intents') createIntent(@Body() dto: CreateSettingIntentDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.guard.assert(secret); return this.runtime.createIntent(dto); }
  @Post('intents/:id/confirm') confirmIntent(@Param('id') id: string, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.guard.assert(secret); return this.runtime.confirmIntent(id); }
  @Post('intents/:id/cancel') cancelIntent(@Param('id') id: string, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.guard.assert(secret); return this.runtime.cancelIntent(id); }
  @Get('audit') audit(@Query('limit') raw: string | undefined, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.guard.assert(secret); return this.runtime.audit(Math.max(1, Math.min(100, Number.parseInt(raw ?? '', 10) || 30))); }

  @Post('actions') requestAction(@Body() dto: RequestControlActionDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.guard.assert(secret); return this.runtime.requestAction(dto); }
  @Get('actions') actions(@Query('limit') raw?: string): Promise<Record<string, unknown>> { return this.runtime.recentActions(Math.max(1, Math.min(50, Number.parseInt(raw ?? '', 10) || 20))); }
  @Get('actions/pending') pending(@Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.guard.assert(secret); return this.runtime.pendingActions(); }
  @Post('workers/applied') workerApplied(@Body() dto: WorkerSettingsAppliedDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.guard.assert(secret); return this.runtime.acknowledgeWorker(dto.revision, dto.applied); }
  @Post('actions/:id/claim') claim(@Param('id') id: string, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.guard.assert(secret); return this.runtime.claimAction(id); }
  @Post('actions/:id/complete') complete(@Param('id') id: string, @Body() dto: CompleteControlActionDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.guard.assert(secret); return this.runtime.completeAction(id, dto.status, dto.detail, dto.result); }
}

@Module({ imports: [ModelsModule], controllers: [RuntimeSettingsController], providers: [RuntimeSettingsService, InternalGuard], exports: [RuntimeSettingsService] })
export class RuntimeSettingsModule {}

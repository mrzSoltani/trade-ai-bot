import { Controller, Get, Injectable, Module } from '@nestjs/common';
import { InjectConnection } from '@nestjs/mongoose';
import type { Connection } from 'mongoose';
import { ConfigService } from '@nestjs/config';
import { RedisService } from '../redis/redis.module';

@Injectable()
export class HealthService {
  constructor(@InjectConnection() private readonly connection: Connection, private readonly redis: RedisService, private readonly config: ConfigService) {}
  async report(): Promise<Record<string, unknown>> {
    const mongo = this.connection.readyState === 1;
    const redisRequired = (this.config.get<string>('QUEUE_MODE') ?? 'redis').toLowerCase() !== 'inline';
    const redis = redisRequired ? await this.redis.ping() : false;
    const pythonServices = await Promise.all(
      ['FEATURE_ENGINE_URL', 'TRADING_ENGINE_URL', 'MODEL_INFERENCE_URL', 'BACKTEST_ENGINE_URL', 'RL_LAB_URL', 'MODEL_TRAINING_URL']
        .map(async (key) => {
          const url = this.config.get<string>(key);
          if (!url) return { name: key.replace('_URL', '').toLowerCase(), configured: false, status: 'not_configured' };
          try {
            const response = await fetch(`${url.replace(/\/$/, '')}/health`, { signal: AbortSignal.timeout(2_500) });
            return { name: key.replace('_URL', '').toLowerCase(), url, configured: true, status: response.ok ? 'ok' : 'down', httpStatus: response.status };
          } catch (error) {
            return { name: key.replace('_URL', '').toLowerCase(), url, configured: true, status: 'down', error: error instanceof Error ? error.name : 'UNKNOWN_ERROR' };
          }
        })
    );
    const requiredServicesHealthy = pythonServices.every((service) => !service.configured || service.status === 'ok');
    const status = mongo && (!redisRequired || redis) && requiredServicesHealthy ? 'ok' : 'degraded';
    return { status, api: 'ok', mongodb: mongo ? 'ok' : 'down', redis: redisRequired ? (redis ? 'ok' : 'down') : 'not_required_inline_mode', pythonServices, timestamp: new Date().toISOString() };
  }
}
@Controller('health')
export class HealthController { constructor(private readonly health: HealthService) {} @Get() get(): Promise<Record<string, unknown>> { return this.health.report(); } }
@Module({ controllers: [HealthController], providers: [HealthService] })
export class HealthModule {}

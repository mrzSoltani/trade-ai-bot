import { Global, Injectable, Module, OnModuleDestroy } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import Redis from 'ioredis';

@Injectable()
export class RedisService implements OnModuleDestroy {
  readonly client: Redis;
  constructor(config: ConfigService) {
    this.client = new Redis({ host: config.getOrThrow<string>('REDIS_HOST'), port: config.getOrThrow<number>('REDIS_PORT'), lazyConnect: true, maxRetriesPerRequest: 1 });
  }
  async ping(): Promise<boolean> { try { if (this.client.status === 'wait') await this.client.connect(); return (await this.client.ping()) === 'PONG'; } catch { return false; } }
  async onModuleDestroy(): Promise<void> { await this.client.quit().catch(() => undefined); }
}
@Global()
@Module({ providers: [RedisService], exports: [RedisService] })
export class RedisModule {}


import { Body, Controller, ForbiddenException, Headers, Injectable, Module, Post } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { InjectModel } from '@nestjs/mongoose';
import { timingSafeEqual } from 'node:crypto';
import type { Model } from 'mongoose';
import { contentHash } from '@forex-ai/utils';
import { ModelsModule } from '../database/models.module';
import { IngestNewsDto } from './news-ingest.dto';

type NewsRecord = Record<string, any>;

@Injectable()
export class NewsIngestService {
  constructor(@InjectModel('NewsRaw') private readonly news: Model<NewsRecord>) {}
  async ingest(dto: IngestNewsDto): Promise<Record<string, unknown>> {
    const normalizedBody = dto.body ?? '';
    const hash = contentHash(`${dto.source}\n${dto.title}\n${normalizedBody}`);
    const existing = await this.news.findOne({ $or: [{ contentHash: hash }, { url: dto.url }] }).lean() as NewsRecord | null;
    const publishedAt = new Date(dto.publishedAt);
    const ingestionTime = new Date();
    const clocks = {
      eventTime: publishedAt,
      sourceTime: publishedAt,
      availableTime: ingestionTime,
      collectedAt: ingestionTime,
      ingestionTime,
      processingTime: ingestionTime,
      observationSchemaVersion: 'news-observation-v2'
    };
    if (existing) {
      const missingClocks = Object.fromEntries(
        Object.entries(clocks).filter(([key]) => existing[key] === undefined || existing[key] === null)
      );
      if (Object.keys(missingClocks).length) await this.news.updateOne({ _id: existing._id }, { $set: missingClocks });
      return { created: false, duplicate: true, newsId: String(existing._id), reason: 'URL_OR_CONTENT_ALREADY_COLLECTED' };
    }
    const record = await this.news.create({ source: dto.source, sourceType: dto.sourceType, title: dto.title, body: normalizedBody, url: dto.url, language: dto.language ?? 'und', publishedAt, ...clocks, rawPayload: dto.rawPayload ?? {}, contentHash: hash, isDuplicate: false });
    return { created: true, duplicate: false, newsId: String(record._id) };
  }
}

@Controller('news')
export class NewsIngestController {
  constructor(private readonly service: NewsIngestService, private readonly config: ConfigService) {}
  private assertInternal(secret: string | undefined): void {
    const expected = this.config.getOrThrow<string>('API_INTERNAL_SECRET'); const received = secret ?? '';
    if (received.length !== expected.length || !timingSafeEqual(Buffer.from(received), Buffer.from(expected))) throw new ForbiddenException('INTERNAL_SECRET_REQUIRED');
  }
  @Post('ingest') ingest(@Body() dto: IngestNewsDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.service.ingest(dto); }
}

@Module({ imports: [ModelsModule], controllers: [NewsIngestController], providers: [NewsIngestService], exports: [NewsIngestService] })
export class NewsModule {}

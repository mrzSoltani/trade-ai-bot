import { Body, Controller, ForbiddenException, Headers, Injectable, Module, Post } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { InjectModel } from '@nestjs/mongoose';
import { timingSafeEqual } from 'node:crypto';
import type { Model } from 'mongoose';
import { contentHash } from '@forex-ai/utils';
import { ModelsModule } from '../database/models.module';
import { IngestEconomicEventDto } from './economic-event.dto';
import { canonicalReleaseKey, classifyEconomicEvent } from '../research/economic-event-taxonomy';

type EventRecord = Record<string, any>;

@Injectable()
export class EconomicEventsService {
  constructor(
    @InjectModel('EconomicEvent') private readonly events: Model<EventRecord>,
    @InjectModel('EconomicEventObservation') private readonly observations: Model<EventRecord>
  ) {}
  async ingest(dto: IngestEconomicEventDto): Promise<Record<string, unknown>> {
    const scheduledAt = new Date(dto.scheduledAt);
    if (!Number.isFinite(scheduledAt.getTime())) throw new Error('INVALID_ECONOMIC_EVENT_TIME');
    const observedAt = dto.observedAt ? new Date(dto.observedAt) : new Date();
    const taxonomy = classifyEconomicEvent(dto.eventName, dto.country, dto.currency);
    const eventTypeId = dto.eventTypeId?.trim() || taxonomy.eventTypeId;
    const sourceEventId = dto.sourceEventId?.trim() || String(dto.rawPayload.sourceEventId ?? dto.rawPayload.event_id ?? dto.rawPayload.id ?? '').trim() || undefined;
    // Never assume that a provider's event id is an occurrence id.  Forex
    // Factory commonly reuses `id` for a recurring series, so using only that
    // value would overwrite every weekly release.  A bridge may provide an
    // explicit occurrence key; otherwise include the reporting period or the
    // scheduled release minute in the derived key.  MT5's CalendarValue.id is
    // already an occurrence id and remains stable when supplied as such.
    const explicitSourceKey = dto.sourceEventKey?.trim();
    const recurringProvider = dto.source.toUpperCase().includes('FOREX_FACTORY') || dto.source.toUpperCase() === 'FF';
    const occurrencePart = dto.reportingPeriod?.trim()
      || (recurringProvider ? scheduledAt.toISOString().slice(0, 16) : sourceEventId ? '' : scheduledAt.toISOString().slice(0, 16));
    const sourceKeyMaterial = explicitSourceKey
      ? `${dto.source}|${explicitSourceKey}`
      : sourceEventId && !recurringProvider
        ? `${dto.source}|${sourceEventId}`
        : `${dto.source}|${sourceEventId ?? ''}|${dto.currency}|${dto.eventName}|${occurrencePart}`;
    const sourceEventKey = contentHash(sourceKeyMaterial);
    const canonicalKey = canonicalReleaseKey(eventTypeId, scheduledAt, dto.reportingPeriod);
    const existing = await this.events.findOne({ sourceEventKey }).lean() as EventRecord | null;
    const actualKnown = dto.actual !== undefined && dto.actual !== null && String(dto.actual).trim() !== '' && String(dto.actual).trim().toLowerCase() !== 'n/a';
    const actualAvailableAt = existing?.actualAvailableAt ?? (dto.actualAvailableAt ? new Date(dto.actualAvailableAt) : actualKnown ? observedAt : null);
    // Keep the first release payload immutable.  Providers often resend a
    // revised actual/previous value under the same occurrence key; the live
    // fields remain current for reporting, while these fields are the causal
    // values used by historical training.
    const hasExistingField = (field: string): boolean => Boolean(existing && Object.prototype.hasOwnProperty.call(existing, field));
    const releaseCaptured = Boolean(existing?.firstActualAvailableAt);
    const firstActual = releaseCaptured
      ? existing?.firstActual
      : existing?.actual !== undefined && existing?.actual !== null
        ? existing.actual
        : actualKnown ? dto.actual : null;
    const firstActualAvailableAt = existing?.firstActualAvailableAt ?? (existing?.actualAvailableAt ?? (actualKnown ? actualAvailableAt : null));
    const firstForecastAtRelease = hasExistingField('firstForecastAtRelease')
      ? existing?.firstForecastAtRelease
      : existing?.forecastAtRelease ?? existing?.forecast ?? (dto.forecast ?? null);
    const initialPrevious = hasExistingField('initialPrevious')
      ? existing?.initialPrevious
      : existing?.previous ?? (dto.previous ?? null);
    const firstRevisedPrevious = releaseCaptured
      ? existing?.firstRevisedPrevious
      : existing?.actualAvailableAt ? (existing?.revisedPrevious ?? null) : actualKnown ? (dto.revisedPrevious ?? null) : null;
    const firstRevision = releaseCaptured
      ? existing?.firstRevision
      : existing?.actualAvailableAt ? (existing?.revision ?? null) : actualKnown ? (dto.revision ?? null) : null;
    const revisionPayloadPresent = (
      dto.revisedPrevious !== undefined
      && dto.revisedPrevious !== null
      && String(dto.revisedPrevious).trim() !== ''
    ) || (typeof dto.revision === 'number' && dto.revision > 0)
      || (releaseCaptured && actualKnown && String(dto.actual) !== String(firstActual));
    const revisionChanged = !existing
      || String(existing.revisedPrevious ?? '') !== String(dto.revisedPrevious ?? '')
      || Number(existing.revision ?? 0) !== Number(dto.revision ?? 0)
      || (releaseCaptured && actualKnown && String(existing.actual ?? '') !== String(dto.actual));
    const explicitRevisionObservedAt = dto.revisionObservedAt ? new Date(dto.revisionObservedAt) : null;
    const revisionObservedAt = existing?.revisionObservedAt
      ?? (revisionPayloadPresent && revisionChanged
        ? explicitRevisionObservedAt ?? (releaseCaptured ? observedAt : actualAvailableAt ?? observedAt)
        : null);
    const forecastAtRelease = existing?.forecastAtRelease ?? (dto.forecast ?? null);
    const firstSeenAt = existing?.firstSeenAt ?? observedAt;
    const knowledgeMode = dto.knowledgeMode ?? 'live_observed';
    const values = {
      sourceEventKey, sourceEventId, canonicalReleaseKey: canonicalKey, eventTypeId, eventFamily: taxonomy.family, polarity: taxonomy.polarity,
      eventName: dto.eventName, country: dto.country, currency: dto.currency.toUpperCase(), reportingPeriod: dto.reportingPeriod ?? null,
      scheduledAt, actualAvailableAt, firstSeenAt, lastObservedAt: observedAt, revisionObservedAt,
      actual: dto.actual ?? null, forecast: dto.forecast ?? null, forecastAtRelease, previous: dto.previous ?? null, revisedPrevious: dto.revisedPrevious ?? null,
      firstActual, firstActualAvailableAt, firstForecastAtRelease, initialPrevious, firstRevisedPrevious, firstRevision,
      revision: dto.revision ?? null, unit: dto.unit ?? null, impactLevel: dto.impactLevel, source: dto.source, knowledgeMode, rawPayload: dto.rawPayload, updatedAt: new Date()
    };
    const result = await this.events.updateOne(
      { sourceEventKey },
      // MongoDB rejects an update when the same path is present in both
      // $set and $setOnInsert. sourceEventKey already belongs to `values`.
      { $set: values, $setOnInsert: { createdAt: firstSeenAt } },
      { upsert: true }
    );
    const payloadHash = contentHash(JSON.stringify({ sourceEventKey, scheduledAt: scheduledAt.toISOString(), actual: dto.actual ?? null, forecast: dto.forecast ?? null, previous: dto.previous ?? null, revisedPrevious: dto.revisedPrevious ?? null, revision: dto.revision ?? null }));
    const observationKey = contentHash(`${sourceEventKey}|${payloadHash}`);
    // Each observation is a separate information vintage. A revision cannot
    // inherit the first release's availability timestamp, otherwise its new
    // actual/forecast would appear knowable in an earlier historical row.
    const observationAvailableAt = actualKnown
      ? new Date(Math.max(
          observedAt.getTime(),
          dto.actualAvailableAt
            ? new Date(dto.actualAvailableAt).getTime()
            : observedAt.getTime()
        ))
      : observedAt;
    const observation = await this.observations.updateOne(
      { observationKey },
      { $setOnInsert: {
        observationKey, sourceEventKey, sourceEventId, canonicalReleaseKey: canonicalKey, eventTypeId, source: dto.source,
        eventName: dto.eventName, country: dto.country, currency: dto.currency.toUpperCase(), eventFamily: taxonomy.family,
        polarity: taxonomy.polarity, impactLevel: dto.impactLevel, reportingPeriod: dto.reportingPeriod ?? null,
        scheduledAt, observedAt, availableAt: observationAvailableAt,
        actualAvailableAt: actualKnown ? observationAvailableAt : null,
        actual: dto.actual ?? null, forecast: dto.forecast ?? null, previous: dto.previous ?? null,
        revisedPrevious: dto.revisedPrevious ?? null, revision: dto.revision ?? null, knowledgeMode, payloadHash,
        rawPayload: dto.rawPayload, createdAt: observedAt
      } },
      { upsert: true }
    );
    return { created: result.upsertedCount === 1, updated: result.modifiedCount === 1, observationCreated: observation.upsertedCount === 1, sourceEventKey, canonicalReleaseKey: canonicalKey, eventTypeId, actualAvailableAt: actualAvailableAt instanceof Date ? actualAvailableAt.toISOString() : actualAvailableAt };
  }
}

@Controller('economic-events')
export class EconomicEventsController {
  constructor(private readonly events: EconomicEventsService, private readonly config: ConfigService) {}
  private assertInternal(secret: string | undefined): void {
    const expected = this.config.get<string>('CALENDAR_INGEST_SECRET') || this.config.getOrThrow<string>('API_INTERNAL_SECRET'); const received = secret ?? '';
    if (received.length !== expected.length || !timingSafeEqual(Buffer.from(received), Buffer.from(expected))) throw new ForbiddenException('INTERNAL_SECRET_REQUIRED');
  }
  @Post('ingest') ingest(@Body() dto: IngestEconomicEventDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.events.ingest(dto); }
}

@Module({ imports: [ModelsModule], controllers: [EconomicEventsController], providers: [EconomicEventsService], exports: [EconomicEventsService] })
export class EconomicEventsModule {}

import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { Body, Controller, ForbiddenException, Headers, Injectable, Module, Post, Query, ServiceUnavailableException } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { InjectModel } from '@nestjs/mongoose';
import { timingSafeEqual } from 'node:crypto';
import type { Model } from 'mongoose';
import { newsAnalysisSchema, type NewsAnalysis } from '@forex-ai/schemas';
import { contentHash } from '@forex-ai/utils';
import { ModelsModule } from '../database/models.module';
import { AnalyzeNewsDto } from './news-analysis.dto';
import { localConservativeNewsAnalysis } from './local-news-analysis';

const fallbackPrompt = `You are a financial-news understanding engine for a demo-trading research system. Return one valid JSON object only, with no markdown. Never give direct trading advice and never invent a number. Classify the supplied news conservatively; unclear, stale, conflicting, rumored, or low-confidence news must use no_trade or alert_only. Return the standard event_type, country, currency, affected_symbols, tone, impact_level, expected_bias, confidence, complexity, trade_permission, summary, reason and Persian fields. Also return structured_signals with schema_version news-language-structured-v2, event_family, all currencies/countries/central_banks explicitly named in the text, event_phase, time_horizon, stance, risk_sentiment, numeric_claims (role, exact raw_value, normalized value, unit, direction, comparison), uncertainty_flags, quality_flags, and structured_confidence. Separate actual, forecast, previous, revised and change values; numeric comparison is not the same as directional market impact. Use English enum values exactly. Persian output must be neutral and conditional, never an instruction to buy or sell.`;

const loadClassifierPrompt = (): string => {
  const candidates = [
    resolve(process.cwd(), '../../packages/prompts/news-classifier.prompt.txt'),
    resolve(process.cwd(), 'packages/prompts/news-classifier.prompt.txt')
  ];
  for (const path of candidates) {
    try { return readFileSync(path, 'utf8'); } catch { /* Try the next location. */ }
  }
  return fallbackPrompt;
};

const classifierPrompt = loadClassifierPrompt();
const trackedSymbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'XAUUSD', 'DJIUSD'] as const;
const asRecord = (value: unknown): Record<string, any> => typeof value === 'object' && value !== null ? value as Record<string, any> : {};
const finite = (value: unknown, fallback = 0): number => typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const validDate = (value: unknown): Date | null => {
  const parsed = value instanceof Date ? value : new Date(String(value ?? ''));
  return Number.isFinite(parsed.getTime()) ? parsed : null;
};
const impactWeight = (value: unknown): number => value === 'high' ? 3 : value === 'medium' ? 2 : 1;
export const rawNewsAnalysisLookup = (
  hash: string,
  exactRawNewsId?: unknown
): Record<string, unknown> => exactRawNewsId
  ? { _id: exactRawNewsId }
  : { contentHash: hash };
const parseJsonResponse = (raw: string): unknown => {
  const trimmed = raw.trim();
  const fenced = /^```(?:json)?\s*([\s\S]*?)\s*```$/i.exec(trimmed)?.[1];
  const first = trimmed.indexOf('{');
  const last = trimmed.lastIndexOf('}');
  const candidates = [trimmed, fenced, first >= 0 && last > first ? trimmed.slice(first, last + 1) : undefined].filter((value): value is string => Boolean(value));
  for (const candidate of candidates) {
    try { return JSON.parse(candidate); } catch { /* Continue with the next representation. */ }
  }
  return null;
};

export interface AnalysisResult {
  jsonValid: boolean;
  validationErrors: string[];
  rawAiResponse: string;
  analysis: NewsAnalysis | null;
  provider?: 'ARVAN' | 'LOCAL_LANGUAGE' | 'LOCAL_RULES';
  fallbackReason?: string | null;
}

type LocalLanguageResponse = {
  schema_version?: string;
  model_version?: string;
  event_type?: string;
  event_family?: 'central_bank' | 'inflation' | 'labor_market' | 'growth' | 'activity' | 'consumption' | 'trade' | 'housing' | 'fiscal' | 'geopolitical' | 'commodity' | 'corporate_market' | 'market_news' | 'other';
  impact_level?: 'low' | 'medium' | 'high';
  currency?: string | null;
  currencies?: string[];
  countries?: string[];
  central_banks?: string[];
  tone?: string;
  stance?: 'hawkish' | 'dovish' | 'mixed' | 'neutral' | 'unknown';
  risk_sentiment?: 'risk_on' | 'risk_off' | 'neutral' | 'unknown';
  event_phase?: 'scheduled' | 'pre_release' | 'released' | 'revised' | 'commentary' | 'unknown';
  time_horizon?: 'immediate' | 'intraday' | 'multiday' | 'structural' | 'unknown';
  numeric_claims?: Array<{
    role: 'actual' | 'forecast' | 'previous' | 'revised' | 'change' | 'target' | 'other';
    raw_value: string;
    value: number;
    unit: 'percent' | 'basis_points' | 'index' | 'currency' | 'count' | 'rate' | 'unknown';
    direction: 'up' | 'down' | 'unchanged' | 'unknown';
    comparison: 'above_forecast' | 'below_forecast' | 'in_line' | 'not_applicable' | 'unknown';
  }>;
  uncertainty_flags?: string[];
  quality_flags?: string[];
  affected_symbols?: string[];
  task_confidences?: Record<string, number>;
  structured_confidence?: number;
  confidence?: number;
  abstained?: boolean;
  title_fa?: string;
  summary_fa?: string;
  market_impact_fa?: string;
  research_only?: boolean;
  execution_allowed?: boolean;
};

@Injectable()
export class AiAnalysisService {
  constructor(
    private readonly config: ConfigService,
    @InjectModel('NewsRaw') private readonly rawNews: Model<Record<string, unknown>>,
    @InjectModel('NewsAiAnalysis') private readonly analyses: Model<Record<string, unknown>>,
    @InjectModel('NewsCluster') private readonly clusters: Model<Record<string, unknown>>
  ) {}

  private async analyzeWithLocalLanguageModel(dto: AnalyzeNewsDto): Promise<{
    analysis: NewsAnalysis;
    modelVersion: string;
  } | null> {
    const base = String(
      this.config.get('MODEL_TRAINING_URL') ?? 'http://localhost:5006'
    ).replace(/\/$/, '');
    try {
      const response = await fetch(`${base}/news-language/predict`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          title: dto.title,
          body: dto.body,
          source: dto.source
        }),
        // The first request may need to map the frozen multilingual encoder
        // into memory; steady-state inference is much faster.
        signal: AbortSignal.timeout(25_000)
      });
      if (!response.ok) return null;
      const prediction = await response.json() as LocalLanguageResponse;
      if (
        !prediction.model_version
        || prediction.research_only !== true
        || prediction.execution_allowed !== false
        || !prediction.event_type
        || !prediction.impact_level
      ) return null;
      const affectedSymbols = (prediction.affected_symbols ?? [])
        .filter((symbol): symbol is typeof trackedSymbols[number] =>
          trackedSymbols.includes(symbol as typeof trackedSymbols[number])
        );
      const confidence = Math.max(0, Math.min(1, finite(prediction.confidence)));
      const tone: NewsAnalysis['tone'] =
        prediction.tone === 'hawkish' ? 'hawkish'
          : prediction.tone === 'dovish' ? 'dovish'
            : prediction.tone === 'positive' ? 'bullish'
          : prediction.tone === 'negative' ? 'bearish'
            : prediction.tone === 'mixed' ? 'mixed'
              : prediction.tone === 'neutral' ? 'neutral'
                : 'unknown';
      const alertOnly = prediction.impact_level === 'high' && !prediction.abstained;
      const unknownBias = {
        EURUSD: 'unknown' as const,
        GBPUSD: 'unknown' as const,
        USDJPY: 'unknown' as const,
        XAUUSD: 'unknown' as const,
        DJIUSD: 'unknown' as const,
        USD: 'unknown' as const,
        EUR: 'unknown' as const,
        GBP: 'unknown' as const,
        JPY: 'unknown' as const,
        risk_sentiment: 'unknown' as const
      };
      const structuredSignals: NonNullable<NewsAnalysis['structured_signals']> | null =
        prediction.schema_version
        && prediction.event_family
        && prediction.event_phase
        && prediction.time_horizon
        && prediction.stance
        && prediction.risk_sentiment
          ? {
              schema_version: prediction.schema_version,
              model_version: prediction.model_version,
              event_family: prediction.event_family,
              currencies: (prediction.currencies ?? []).slice(0, 12),
              countries: (prediction.countries ?? []).slice(0, 12),
              central_banks: (prediction.central_banks ?? []).slice(0, 12),
              event_phase: prediction.event_phase,
              time_horizon: prediction.time_horizon,
              stance: prediction.stance,
              risk_sentiment: prediction.risk_sentiment,
              numeric_claims: (prediction.numeric_claims ?? [])
                .filter((claim) => Number.isFinite(claim.value))
                .slice(0, 12),
              uncertainty_flags: (prediction.uncertainty_flags ?? []).slice(0, 24),
              quality_flags: (prediction.quality_flags ?? []).slice(0, 32),
              structured_confidence: Math.max(0, Math.min(1, finite(prediction.structured_confidence))),
              task_confidences: Object.fromEntries(
                Object.entries(prediction.task_confidences ?? {})
                  .filter(([, value]) => Number.isFinite(value))
                  .map(([key, value]) => [key, Math.max(0, Math.min(1, value))])
              ),
              abstained: prediction.abstained === true
            }
          : null;
      return {
        modelVersion: prediction.model_version,
        analysis: {
          event_type: prediction.event_type,
          country: prediction.countries?.[0] ?? (prediction.currency === 'USD' ? 'US'
            : prediction.currency === 'EUR' ? 'EU'
              : prediction.currency === 'GBP' ? 'GB'
                : prediction.currency === 'JPY' ? 'JP'
                  : null),
          currency: prediction.currency ?? null,
          affected_symbols: affectedSymbols,
          tone,
          impact_level: prediction.impact_level,
          expected_bias: unknownBias,
          confidence,
          complexity: prediction.abstained ? 'high' : 'medium',
          trade_permission: alertOnly ? 'alert_only' : 'no_trade',
          summary: `Local multilingual model classified this item as ${prediction.event_type} with ${prediction.impact_level} language-level impact.`,
          reason: 'This is weakly supervised topic understanding only. Directional market impact requires separate point-in-time price-reaction evidence.',
          title_fa: prediction.title_fa ?? 'تحلیل محلی خبر اقتصادی',
          summary_fa: prediction.summary_fa ?? 'مدل محلی خبر را طبقه‌بندی کرد.',
          reason_fa: 'این خروجی فقط فهم موضوع خبر است و برای تعیین جهت یا ارسال سفارش کافی نیست.',
          market_impact_fa: prediction.market_impact_fa ?? 'واکنش واقعی قیمت باید جداگانه تأیید شود.',
          ...(structuredSignals ? { structured_signals: structuredSignals } : {})
        }
      };
    } catch {
      return null;
    }
  }

  private async updateNewsCluster(raw: Record<string, any>, analysis: NewsAnalysis): Promise<void> {
    const eventAt = validDate(raw.eventTime ?? raw.publishedAt) ?? new Date();
    const rawObservedAt = validDate(raw.availableTime ?? raw.collectedAt ?? raw.ingestionTime) ?? new Date();
    const observedAt = rawObservedAt.getTime() < eventAt.getTime() ? eventAt : rawObservedAt;
    const bucket = Math.floor(eventAt.getTime() / (2 * 60 * 60 * 1000));
    const affectedSymbols = [...analysis.affected_symbols].sort();
    const currency = analysis.currency ?? 'GLOBAL';
    const clusterKey = `${currency}:${analysis.event_type.trim().toLowerCase()}:${affectedSymbols.join('-') || 'MARKET'}:${bucket}`;
    const existing = await this.clusters.findOne({ clusterKey }).lean() as Record<string, any> | null;
    const previous = asRecord(existing);
    const existingIds = Array.isArray(previous.newsIds) ? previous.newsIds : [];
    const newsIds = existingIds.some((id: unknown) => String(id) === String(raw._id)) ? existingIds : [...existingIds, raw._id];
    const sourceNames = [...new Set([...(Array.isArray(previous.sourceNames) ? previous.sourceNames : []), String(raw.source ?? 'UNKNOWN')])];
    const sourceCount = sourceNames.length;
    const biasVotes = asRecord(previous.biasVotes);
    const incomingBias = analysis.expected_bias as Record<string, string>;
    for (const symbol of trackedSymbols) {
      if (!affectedSymbols.includes(symbol)) continue;
      const vote = incomingBias[symbol] ?? 'unknown';
      const votes = asRecord(biasVotes[symbol]);
      votes[vote] = finite(votes[vote]) + 1;
      biasVotes[symbol] = votes;
    }
    const expectedBias: Record<string, string> = {};
    let conflicting = false;
    for (const symbol of trackedSymbols) {
      const votes = asRecord(biasVotes[symbol]);
      const ranked = Object.entries(votes).filter(([, count]) => finite(count) > 0).sort((left, right) => finite(right[1]) - finite(left[1]));
      if (ranked.length > 1) conflicting = true;
      expectedBias[symbol] = ranked[0]?.[0] ?? 'unknown';
    }
    const oldConfidence = finite(previous.confidence);
    const oldSourceCount = Math.max(0, finite(previous.sourceCount));
    const confidence = Math.max(0, Math.min(1, ((oldConfidence * oldSourceCount) + analysis.confidence) / Math.max(1, oldSourceCount + 1)));
    const incomingPrimaryScore = impactWeight(analysis.impact_level) * analysis.confidence;
    const isIncomingMain = !existing || incomingPrimaryScore >= finite(previous.primaryScore);
    const title = isIncomingMain ? String(raw.title ?? '') : String(previous.title ?? raw.title ?? '');
    const titleFa = isIncomingMain ? analysis.title_fa : String(previous.titleFa ?? analysis.title_fa);
    const summary = isIncomingMain ? analysis.summary : String(previous.summary ?? analysis.summary);
    const mainSummaryFa = isIncomingMain ? analysis.summary_fa : String(previous.summaryFa ?? analysis.summary_fa);
    const mainReasonFa = isIncomingMain ? analysis.reason_fa : String(previous.reasonFa ?? analysis.reason_fa);
    const structuredSignals = isIncomingMain
      ? analysis.structured_signals ?? previous.structuredSignals ?? null
      : previous.structuredSignals ?? analysis.structured_signals ?? null;
    const impactLevel = isIncomingMain ? analysis.impact_level : String(previous.impactLevel ?? analysis.impact_level);
    const previousEventAt = validDate(previous.eventTime);
    const previousFirstSeenAt = validDate(previous.availableTime ?? previous.firstSeenAt);
    const previousLastSeenAt = validDate(previous.lastSeenAt);
    const clusterEventAt = previousEventAt && previousEventAt.getTime() < eventAt.getTime() ? previousEventAt : eventAt;
    const firstSeenAt = previousFirstSeenAt && previousFirstSeenAt.getTime() < observedAt.getTime() ? previousFirstSeenAt : observedAt;
    const lastSeenAt = previousLastSeenAt && previousLastSeenAt.getTime() > observedAt.getTime() ? previousLastSeenAt : observedAt;
    const corroboration = conflicting
      ? `این خوشه از ${sourceCount} منبع تشکیل شده اما جهت گزارش‌ها کاملاً هم‌سو نیست؛ برای تصمیم، تأیید قیمت لازم است.`
      : sourceCount > 1
        ? `این نتیجه با ${sourceCount} منبع مستقل هم‌موضوع تجمیع شده است.`
        : 'این نتیجه فعلاً بر پایه یک منبع است و برای تأیید به دادهٔ قیمت نیاز دارد.';
    const importanceScore = impactWeight(impactLevel) * confidence * (1 + Math.log2(Math.max(1, sourceCount)));
    await this.clusters.updateOne({ clusterKey }, {
      $set: {
        title,
        titleFa: sourceCount > 1 ? `ترکیب ${sourceCount} خبر: ${titleFa}` : titleFa,
        summary,
        summaryFa: `${mainSummaryFa}\n${corroboration}`,
        reasonFa: `${mainReasonFa}\n${corroboration}`,
        newsIds,
        mainNewsId: isIncomingMain ? raw._id : previous.mainNewsId ?? raw._id,
        sourceNames,
        sourceCount,
        affectedSymbols,
        eventType: analysis.event_type,
        currency,
        expectedBias,
        biasVotes,
        structuredSignals,
        confidence,
        impactLevel,
        conflicting,
        primaryScore: Math.max(finite(previous.primaryScore), incomingPrimaryScore),
        eventTime: clusterEventAt,
        availableTime: firstSeenAt,
        processingTime: new Date(),
        firstSeenAt,
        lastSeenAt,
        observationSchemaVersion: 'news-cluster-observation-v2',
        importanceScore
      },
      $setOnInsert: { clusterKey }
    }, { upsert: true });
  }

  async analyze(
    dto: AnalyzeNewsDto,
    exactRawNewsId?: unknown,
    preferLocalLanguage = false
  ): Promise<AnalysisResult> {
    const hash = contentHash(`${dto.title}\n${dto.body}`);
    // Normal ingest deduplicates by content. Backfill, however, must attach
    // the analysis to the exact record it selected; otherwise an unflagged
    // same-content row is selected forever while every new analysis is
    // written against an older row.
    const existing = await this.rawNews.findOne(
      rawNewsAnalysisLookup(hash, exactRawNewsId)
    ).lean();
    if (exactRawNewsId && !existing) throw new Error('BACKFILL_RAW_NEWS_NOT_FOUND');
    const publishedAt = new Date(dto.publishedAt);
    const collectedAt = new Date(dto.collectedAt);
    const ingestionTime = new Date();
    const availableTime = collectedAt.getTime() < publishedAt.getTime() ? publishedAt : collectedAt;
    const clocks = {
      eventTime: publishedAt,
      sourceTime: publishedAt,
      availableTime,
      collectedAt,
      ingestionTime,
      processingTime: ingestionTime,
      observationSchemaVersion: 'news-observation-v2'
    };
    let raw: Record<string, any>;
    if (existing) {
      const prior = asRecord(existing);
      const missingClocks = Object.fromEntries(
        Object.entries(clocks).filter(([key]) => prior[key] === undefined || prior[key] === null)
      );
      if (Object.keys(missingClocks).length) await this.rawNews.updateOne({ _id: prior._id }, { $set: missingClocks });
      raw = { ...prior, ...missingClocks };
    } else {
      raw = await this.rawNews.create({ source: dto.source, sourceType: 'OTHER', title: dto.title, body: dto.body, url: dto.url, language: 'en', publishedAt, ...clocks, rawPayload: dto, contentHash: hash, isDuplicate: false });
    }
    const apiUrl = this.config.get<string>('ARVAN_AI_BASE_URL');
    const key = this.config.get<string>('ARVAN_AI_API_KEY');
    const localFallbackEnabled = String(this.config.get('LOCAL_NEWS_FALLBACK_ENABLED') ?? 'true').toLowerCase() === 'true';
    let provider: 'ARVAN' | 'LOCAL_LANGUAGE' | 'LOCAL_RULES' = 'ARVAN';
    let localLanguageModelVersion: string | null = null;
    let fallbackReason: string | null = null;
    let rawAiResponse = '';
    let parsedAnalysis: NewsAnalysis | null = null;
    let validationErrors: string[] = [];
    try {
      if (preferLocalLanguage) throw new Error('LOCAL_LANGUAGE_V2_BACKFILL');
      if (!apiUrl || !key) throw new Error('ARVAN_AI_NOT_CONFIGURED');
      const response = await fetch(`${apiUrl.replace(/\/$/, '')}/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: `Bearer ${key}` },
        body: JSON.stringify({
          model: this.config.get<string>('ARVAN_AI_MODEL') ?? '5.1-nano',
          temperature: 0,
          messages: [
            { role: 'system', content: classifierPrompt },
            { role: 'user', content: JSON.stringify({ title: dto.title, body: dto.body, source: dto.source, url: dto.url ?? null, published_at: dto.publishedAt, collected_at: dto.collectedAt }) }
          ]
        }),
        signal: AbortSignal.timeout(Number(this.config.get('ARVAN_AI_TIMEOUT_MS') ?? 30000))
      });
      if (!response.ok) throw new Error(`ARVAN_AI_HTTP_${response.status}`);
      const payload = await response.json() as { choices?: Array<{ message?: { content?: string } }> };
      rawAiResponse = payload.choices?.[0]?.message?.content ?? JSON.stringify(payload);
      const valid = newsAnalysisSchema.safeParse(parseJsonResponse(rawAiResponse));
      if (!valid.success) {
        validationErrors = valid.error?.issues.map((issue) => issue.message) ?? ['INVALID_JSON'];
        throw new Error('ARVAN_AI_INVALID_SCHEMA');
      }
      parsedAnalysis = valid.data;
    } catch (error) {
      fallbackReason = error instanceof Error ? error.message : 'ARVAN_AI_UNAVAILABLE';
      if (!localFallbackEnabled) throw new ServiceUnavailableException(fallbackReason);
      const localLanguage = await this.analyzeWithLocalLanguageModel(dto);
      if (localLanguage) {
        provider = 'LOCAL_LANGUAGE';
        localLanguageModelVersion = localLanguage.modelVersion;
        parsedAnalysis = localLanguage.analysis;
      } else {
        provider = 'LOCAL_RULES';
        parsedAnalysis = localConservativeNewsAnalysis({ title: dto.title, body: dto.body, source: dto.source });
      }
      rawAiResponse = JSON.stringify(parsedAnalysis);
      validationErrors = [];
    }
    const result: AnalysisResult = {
      jsonValid: parsedAnalysis !== null,
      validationErrors,
      rawAiResponse,
      analysis: parsedAnalysis,
      provider,
      fallbackReason
    };

    await this.analyses.create({
      newsId: raw._id,
      modelProvider: provider,
      modelName: provider === 'ARVAN'
        ? this.config.get<string>('ARVAN_AI_MODEL')
        : provider === 'LOCAL_LANGUAGE'
          ? 'local-multilingual-news-understanding'
          : 'local-conservative-rules-v1',
      modelVersion: provider === 'LOCAL_LANGUAGE'
        ? localLanguageModelVersion
        : provider === 'LOCAL_RULES'
          ? 'local-conservative-rules-v1'
          : undefined,
      promptVersion: provider === 'LOCAL_LANGUAGE'
        ? 'local-language-structured-v2'
        : provider === 'LOCAL_RULES'
          ? 'local-fallback-v1'
          : 'news-classifier',
      rawAiResponse,
      jsonValid: result.jsonValid,
      validationErrors: result.validationErrors,
      fallbackReason,
      analyzedAt: new Date(),
      ...(result.analysis ? {
        eventType: result.analysis.event_type,
        country: result.analysis.country,
        currency: result.analysis.currency,
        affectedSymbols: result.analysis.affected_symbols,
        structuredSignals: result.analysis.structured_signals,
        tone: result.analysis.tone,
        impactLevel: result.analysis.impact_level,
        expectedBias: result.analysis.expected_bias,
        confidence: result.analysis.confidence,
        complexity: result.analysis.complexity,
        tradePermission: result.analysis.trade_permission,
        summary: result.analysis.summary,
        reason: result.analysis.reason,
        titleFa: result.analysis.title_fa,
        summaryFa: result.analysis.summary_fa,
        reasonFa: result.analysis.reason_fa,
        marketImpactFa: result.analysis.market_impact_fa
      } : {})
    });
    if (result.analysis) await this.updateNewsCluster(raw as Record<string, any>, result.analysis);
    return result;
  }

  async backfillFarsiAnalyses(limit: number): Promise<Record<string, number>> {
    const translated = await this.analyses.find({
      jsonValid: true,
      titleFa: { $type: 'string' },
      summaryFa: { $type: 'string' },
      marketImpactFa: { $type: 'string' },
      'structuredSignals.schema_version': 'news-language-structured-v2'
    }).select({ newsId: 1 }).lean() as Array<Record<string, any>>;
    const translatedObjectIds = translated.map((analysis) => analysis.newsId).filter(Boolean);
    const translatedIds = new Set(translatedObjectIds.map(String));
    const records = await this.rawNews.find({
      isDuplicate: { $ne: true },
      ...(translatedObjectIds.length ? { _id: { $nin: translatedObjectIds } } : {})
    }).sort({ publishedAt: -1 }).limit(limit).lean() as Array<Record<string, any>>;
    let analyzed = 0;
    let invalid = 0;
    let failed = 0;
    for (const record of records) {
      if (translatedIds.has(String(record._id))) continue;
      try {
        const result = await this.analyze({
          title: String(record.title ?? ''),
          body: String(record.body ?? ''),
          source: String(record.source ?? 'UNKNOWN'),
          url: typeof record.url === 'string' ? record.url : undefined,
          publishedAt: new Date(record.publishedAt).toISOString(),
          collectedAt: new Date(record.collectedAt ?? record.createdAt ?? Date.now()).toISOString()
        }, record._id, true);
        if (result.jsonValid) analyzed += 1; else invalid += 1;
      } catch { failed += 1; }
    }
    return {
      candidates: records.length,
      alreadyTranslated: translatedIds.size,
      alreadyStructuredV2: translatedIds.size,
      analyzed,
      invalid,
      failed
    };
  }
}

@Controller('ai')
export class AiAnalysisController {
  constructor(private readonly ai: AiAnalysisService, private readonly config: ConfigService) {}

  private assertInternal(secret: string | undefined): void {
    const expected = this.config.getOrThrow<string>('API_INTERNAL_SECRET');
    const received = secret ?? '';
    if (received.length !== expected.length || !timingSafeEqual(Buffer.from(received), Buffer.from(expected))) throw new ForbiddenException('INTERNAL_SECRET_REQUIRED');
  }

  @Post('news/analyze')
  analyze(@Body() dto: AnalyzeNewsDto, @Headers('x-internal-secret') secret?: string): Promise<AnalysisResult> {
    this.assertInternal(secret);
    return this.ai.analyze(dto);
  }

  @Post('news/backfill')
  backfill(@Query('limit') rawLimit: string | undefined, @Headers('x-internal-secret') secret?: string): Promise<Record<string, number>> {
    this.assertInternal(secret);
    const limit = Math.max(1, Math.min(30, Number.parseInt(rawLimit ?? '', 10) || 10));
    return this.ai.backfillFarsiAnalyses(limit);
  }
}

@Module({ imports: [ModelsModule], controllers: [AiAnalysisController], providers: [AiAnalysisService] })
export class AiAnalysisModule {}

import { Body, Controller, ForbiddenException, Get, Headers, Injectable, Module, Optional, Param, Post, Query } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { InjectModel } from '@nestjs/mongoose';
import { IsIn, IsInt, IsISO8601, IsObject, IsOptional, IsString, MaxLength, Min } from 'class-validator';
import { timingSafeEqual } from 'node:crypto';
import { Types, type Model } from 'mongoose';
import { ModelsModule } from '../database/models.module';
import { RuntimeSettingsModule } from '../settings/runtime-settings.module';
import { RuntimeSettingsService } from '../settings/runtime-settings.service';
import {
  operationalNotificationSources,
  operationalNotificationStages,
  upsertOperationalNotification,
  type OperationalNotificationInput
} from './operational-notification';
import {
  buildRecordedBrokerBalanceCurve,
  calculatePaperMetrics,
  calculateRecordedBrokerMetrics,
  type ClosedPaperTrade
} from './report.metrics';
import {
  buildExitLearningSummary,
  buildTradeLearningScorecards,
  enrichTradesWithPathTelemetry
} from './trade-learning-scorecard';
import {
  buildDecisionJournalEntries,
  decisionSignalKeyCandidates,
  enrichTradeWithDecisionSnapshot,
  normalizedDecisionCoreKey,
  summarizeDecisionJournal
} from './decision-journal';
import { buildRawFeatureLearningReport } from './raw-feature-learning';
import { UNIFIED_MARKET_FEATURE_NAMES } from '../research/multi-timeframe-state';
import { DEMO_PROFIT_PROTECTION_POLICY_VERSION } from '../execution/demo-position-learning';
import {
  PRIVATE_DAILY_REPORT_CONTRACT,
  nextBrokerAccountDay,
  normalizeBrokerDailyPnl,
  privateDailyDeliverySettingKey,
  privateDailyReportId
} from './private-daily-pnl';

type RecordDocument = Record<string, any>;
type NotificationKind = 'news' | 'news_cluster' | 'signal' | 'paper_trade' | 'risk_event' | 'economic_event' | 'operational_event';

class OperationalNotificationDto implements OperationalNotificationInput {
  @IsString() @MaxLength(220) eventKey!: string;
  @IsIn(operationalNotificationSources) source!: OperationalNotificationInput['source'];
  @IsIn(operationalNotificationStages) stage!: OperationalNotificationInput['stage'];
  @IsString() @MaxLength(180) runId!: string;
  @IsISO8601() occurredAt!: string;
  @IsOptional() @IsObject() payload?: Record<string, unknown>;
}

class PrivateDailyPnlDeliveryDto {
  @IsInt() @Min(1) messageId!: number;
}

const numeric = (value: unknown): number => typeof value === 'number' && Number.isFinite(value) ? value : 0;
const optionalNumeric = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value) ? value : null;
const dateValue = (value: unknown): Date | null => value instanceof Date ? value : typeof value === 'string' || typeof value === 'number' ? new Date(value) : null;
const clamp = (value: string | undefined, fallback: number, maximum: number): number => Math.max(1, Math.min(maximum, Number.parseInt(value ?? '', 10) || fallback));
const serializeDate = (value: unknown): string | null => { const date = dateValue(value); return date && !Number.isNaN(date.getTime()) ? date.toISOString() : null; };

type PrivateDailyDeliveryMarker = {
  accountKey: string;
  accountDayKey: string;
  reportId: string;
  messageId: number;
  deliveredAt: string;
};

function privateDailyDeliveryMarker(value: unknown): PrivateDailyDeliveryMarker | null {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return null;
  const marker = value as RecordDocument;
  const deliveredAt = serializeDate(marker.deliveredAt);
  if (
    marker.schemaVersion !== 'telegram-private-daily-pnl-delivery-v1'
    || marker.destination !== 'telegram_admin_private'
    || typeof marker.accountKey !== 'string'
    || !/^[a-f0-9]{24}$/.test(marker.accountKey)
    || typeof marker.accountDayKey !== 'string'
    || !/^\d{4}-\d{2}-\d{2}$/.test(marker.accountDayKey)
    || typeof marker.reportId !== 'string'
    || privateDailyReportId(marker.accountKey, marker.accountDayKey) !== marker.reportId
    || !Number.isSafeInteger(marker.messageId)
    || marker.messageId < 1
    || !deliveredAt
  ) return null;
  return {
    accountKey: marker.accountKey,
    accountDayKey: marker.accountDayKey,
    reportId: marker.reportId,
    messageId: marker.messageId,
    deliveredAt
  };
}

/**
 * Public report rows preserve missing numeric telemetry as null.  A missing
 * execution measurement is not the same observation as a recorded zero.
 */
export function cleanTradeReportRecord(trade: RecordDocument): Record<string, unknown> {
  const strategy = trade.strategy ?? 'standard';
  const fallbackLane = strategy === 'unified_candidate'
    ? trade.source === 'demo' ? 'candidate_demo_direct' : 'candidate_paper'
    : strategy === 'unified_learning_canary'
      ? 'unified_learning_canary'
    : 'approved_shadow';
  return {
    tradeId: trade.tradeId,
    symbol: trade.symbol,
    strategy,
    lane: trade.auditLineage?.lane ?? fallbackLane,
    direction: trade.direction,
    lot: optionalNumeric(trade.lot),
    entryPrice: optionalNumeric(trade.entryPrice),
    exitPrice: optionalNumeric(trade.exitPrice),
    pnl: optionalNumeric(trade.pnl),
    pnlPercent: optionalNumeric(trade.pnlPercent),
    rMultiple: optionalNumeric(trade.rMultiple),
    result: trade.result,
    reason: trade.reason,
    source: trade.source,
    openedAt: serializeDate(trade.openedAt),
    closedAt: serializeDate(trade.closedAt),
    maxFavorableR: optionalNumeric(trade.maxFavorableR),
    maxAdverseR: optionalNumeric(trade.maxAdverseR),
    maxFavorableAt: serializeDate(trade.maxFavorableAt),
    maxAdverseAt: serializeDate(trade.maxAdverseAt),
    peakToExitGivebackR: optionalNumeric(trade.peakToExitGivebackR),
    peakUnrealizedPnl: optionalNumeric(
      trade.peakUnrealizedPnl ?? trade.exitLearningSummary?.peakUnrealizedPnl
    ),
    troughUnrealizedPnl: optionalNumeric(
      trade.troughUnrealizedPnl ?? trade.exitLearningSummary?.troughUnrealizedPnl
    ),
    barsHeld: optionalNumeric(trade.barsHeld),
    executionEligible: trade.auditLineage?.executionEligible === true,
    riskGuardAllowed: trade.auditLineage?.riskGuardAllowed === true,
    mt5OrderAllowed: trade.auditLineage?.mt5OrderAllowed === true
  };
}

@Injectable()
export class ReportsService {
  private riskSummaryCache = new Map<boolean, {
    expiresAt: number;
    value: Record<string, unknown>;
  }>();
  private riskSummaryInFlight = new Map<boolean, Promise<Record<string, unknown>>>();
  private rawFeatureLearningCache: {
    expiresAt: number;
    value: Record<string, unknown>;
  } | null = null;
  private rawFeatureLearningInFlight: Promise<Record<string, unknown>> | null = null;
  private decisionLearningCache: {
    expiresAt: number;
    value: Record<string, unknown>;
  } | null = null;
  private decisionLearningInFlight: Promise<Record<string, unknown>> | null = null;
  /** Direct MT5 observations, bounded in memory and persisted across restarts. */
  private brokerAccountMarks: RecordDocument[] = [];
  private brokerAccountMarksLoaded = false;
  private brokerAccountMarksMutation: Promise<RecordDocument[]> | null = null;
  private privateDailyBrokerCache = new Map<string, { expiresAt: number; value: RecordDocument }>();
  private privateDailyBrokerInFlight = new Map<string, Promise<RecordDocument | null>>();

  constructor(
    @InjectModel('Trade') private readonly trades: Model<RecordDocument>,
    @InjectModel('Order') private readonly orders: Model<RecordDocument>,
    @InjectModel('Position') private readonly positions: Model<RecordDocument>,
    @InjectModel('Signal') private readonly signals: Model<RecordDocument>,
    @InjectModel('UnifiedDecision') private readonly unifiedDecisions: Model<RecordDocument>,
    @InjectModel('ModelPrediction') private readonly modelPredictions: Model<RecordDocument>,
    @InjectModel('DemoExperience') private readonly demoExperiences: Model<RecordDocument>,
    @InjectModel('NewsRaw') private readonly news: Model<RecordDocument>,
    @InjectModel('NewsAiAnalysis') private readonly analyses: Model<RecordDocument>,
    @InjectModel('NewsCluster') private readonly newsClusters: Model<RecordDocument>,
    @InjectModel('RiskEvent') private readonly riskEvents: Model<RecordDocument>,
    @InjectModel('EconomicEvent') private readonly economicEvents: Model<RecordDocument>,
    @InjectModel('OperationalNotification') private readonly operationalNotifications: Model<RecordDocument>,
    @InjectModel('SystemSetting') private readonly settings: Model<RecordDocument>,
    private readonly config: ConfigService,
    private readonly runtime: RuntimeSettingsService,
    @Optional() @InjectModel('ExitLearningObservation')
    private readonly exitLearningObservations?: Model<RecordDocument>
  ) {}

  private get timezone(): string { return this.config.get<string>('TIMEZONE') ?? 'UTC'; }

  private async tradingEngineSnapshot(
    path: '/account' | '/risk-snapshot?strategy=unified_candidate',
    authenticated = false
  ): Promise<RecordDocument | null> {
    const base = (this.config.get<string>('TRADING_ENGINE_URL') ?? 'http://127.0.0.1:5002').replace(/\/$/, '');
    const secret = this.config.get<string>('API_INTERNAL_SECRET') ?? '';
    try {
      const response = await fetch(`${base}${path}`, {
        cache: 'no-store',
        headers: authenticated && secret ? { 'x-execution-secret': secret } : undefined,
        signal: AbortSignal.timeout(4_000)
      });
      if (!response.ok) return null;
      const payload = await response.json();
      return payload !== null && typeof payload === 'object' && !Array.isArray(payload)
        ? payload as RecordDocument
        : null;
    } catch {
      return null;
    }
  }

  private async privateDailyBrokerSnapshot(accountDay?: string): Promise<RecordDocument | null> {
    if (accountDay !== undefined && !/^\d{4}-\d{2}-\d{2}$/.test(accountDay)) return null;
    const cacheKey = accountDay ?? 'latest';
    for (const [key, entry] of this.privateDailyBrokerCache) {
      if (entry.expiresAt <= Date.now()) this.privateDailyBrokerCache.delete(key);
    }
    const cached = this.privateDailyBrokerCache.get(cacheKey);
    if (cached && cached.expiresAt > Date.now()) return cached.value;
    const inFlight = this.privateDailyBrokerInFlight.get(cacheKey);
    if (inFlight) return inFlight;
    const request = (async (): Promise<RecordDocument | null> => {
      const base = (this.config.get<string>('TRADING_ENGINE_URL') ?? 'http://127.0.0.1:5002').replace(/\/$/, '');
      const secret = this.config.get<string>('API_INTERNAL_SECRET') ?? '';
      if (!secret) return null;
      try {
        const suffix = accountDay === undefined ? '' : `?account_day=${encodeURIComponent(accountDay)}`;
        const response = await fetch(`${base}/account/daily-pnl${suffix}`, {
          cache: 'no-store',
          headers: { 'x-execution-secret': secret },
          signal: AbortSignal.timeout(30_000)
        });
        if (!response.ok) return null;
        const payload = await response.json();
        if (payload === null || typeof payload !== 'object' || Array.isArray(payload)) return null;
        const value = payload as RecordDocument;
        this.privateDailyBrokerCache.set(cacheKey, { expiresAt: Date.now() + 60_000, value });
        while (this.privateDailyBrokerCache.size > 64) {
          const oldest = this.privateDailyBrokerCache.keys().next().value as string | undefined;
          if (oldest === undefined) break;
          this.privateDailyBrokerCache.delete(oldest);
        }
        return value;
      } catch {
        return null;
      }
    })();
    this.privateDailyBrokerInFlight.set(cacheKey, request);
    try {
      return await request;
    } finally {
      this.privateDailyBrokerInFlight.delete(cacheKey);
    }
  }

  private retainBrokerAccountMark(mark: RecordDocument | null): Promise<RecordDocument[]> {
    const previous = this.brokerAccountMarksMutation ?? Promise.resolve(this.brokerAccountMarks);
    const mutation = previous.catch(() => this.brokerAccountMarks).then(async () => {
      if (!this.brokerAccountMarksLoaded) {
        try {
          const stored = await this.settings.findOne({ key: 'dashboard_broker_account_snapshots_v1' }).lean() as RecordDocument | null;
          const storedMarks = Array.isArray(stored?.value?.marks) ? stored.value.marks : [];
          this.brokerAccountMarks = storedMarks.flatMap((candidate: unknown, index: number) => {
            if (candidate === null || typeof candidate !== 'object' || Array.isArray(candidate)) return [];
            const item = candidate as RecordDocument;
            const timestamp = serializeDate(item.timestamp);
            const balance = optionalNumeric(item.balance);
            const equity = optionalNumeric(item.equity);
            if (!timestamp || (balance === null && equity === null)) return [];
            return [{
              key: typeof item.key === 'string' && item.key ? item.key : `persisted-mt5-account-mark-${index}`,
              kind: 'account_mark',
              symbol: null,
              timestamp,
              pnl: null,
              rMultiple: null,
              result: null,
              balance,
              equity,
              drawdown: optionalNumeric(item.drawdown)
            }];
          }).slice(-240);
        } catch {
          // A temporary Mongo outage must not hide the current direct mark.
        }
        this.brokerAccountMarksLoaded = true;
      }
      let changed = false;
      const timestamp = serializeDate(mark?.timestamp);
      if (mark && timestamp) {
        const previousTimestamp = serializeDate(this.brokerAccountMarks.at(-1)?.timestamp);
        const previousMs = previousTimestamp ? new Date(previousTimestamp).getTime() : 0;
        const currentMs = new Date(timestamp).getTime();
        if (!previousTimestamp || currentMs - previousMs >= 10_000) {
          this.brokerAccountMarks.push({ ...mark, timestamp });
          this.brokerAccountMarks = this.brokerAccountMarks.slice(-240);
          changed = true;
        }
      }
      if (changed) {
        try {
          await this.settings.updateOne(
            { key: 'dashboard_broker_account_snapshots_v1' },
            { $set: { value: { schemaVersion: 'broker-account-snapshot-history-v1', marks: this.brokerAccountMarks } } },
            { upsert: true }
          );
        } catch {
          // Keep the in-memory observation; the next successful request retries persistence.
        }
      }
      return this.brokerAccountMarks;
    });
    this.brokerAccountMarksMutation = mutation;
    return mutation;
  }
  private candidateDemoExecutionConfigured(runtimeExecutionEnabled = false): boolean {
    return this.config.get<boolean>('AUTO_TRADE_ENABLED') === true
      && String(this.config.get('TRADING_MODE', 'demo')).toLowerCase() === 'demo'
      && this.config.get<boolean>('LIVE_TRADING_ENABLED') !== true
      && String(this.config.get('SIGNAL_ONLY_MODE', true)).toLowerCase() !== 'true'
      && String(this.config.get('UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED', false)).toLowerCase() === 'true'
      && runtimeExecutionEnabled;
  }
  private dayKey(value: unknown): string {
    const date = dateValue(value) ?? new Date(0);
    return new Intl.DateTimeFormat('en-CA', { timeZone: this.timezone, year: 'numeric', month: '2-digit', day: '2-digit' }).format(date);
  }
  private currentDay(): string { return this.dayKey(new Date()); }
  private cleanPosition(position: RecordDocument): Record<string, unknown> {
    const strategy = position.strategy ?? 'standard';
    const fallbackLane = strategy === 'unified_candidate'
      ? position.source === 'demo' ? 'candidate_demo_direct' : 'candidate_paper'
      : strategy === 'unified_learning_canary'
        ? 'unified_learning_canary'
      : 'approved_shadow';
    return {
      positionId: position.positionId,
      symbol: position.symbol,
      strategy,
      lane: position.auditLineage?.lane ?? fallbackLane,
      direction: position.direction,
      lot: numeric(position.lot),
      entryPrice: numeric(position.entryPrice),
      stopLoss: numeric(position.stopLoss),
      takeProfit: numeric(position.takeProfit),
      pnl: numeric(position.pnl),
      openedAt: serializeDate(position.openedAt),
      status: position.status,
      confidence: position.auditLineage?.confidence ?? null,
      executionEligible: position.auditLineage?.executionEligible === true,
      riskGuardAllowed: position.auditLineage?.riskGuardAllowed === true,
      mt5OrderAllowed: position.auditLineage?.mt5OrderAllowed === true
    };
  }
  private cleanTrade(trade: RecordDocument): Record<string, unknown> {
    return cleanTradeReportRecord(trade);
  }

  private async loadDecisionJournalEntries(
    limit: number,
    includeRawFeatures: boolean,
    summaryOnly = false
  ): Promise<Record<string, unknown>[]> {
    const query = this.unifiedDecisions.find({
      executionStage: { $ne: 'learning_canary' }
    }).sort({ timestamp: -1 }).limit(limit);
    if (summaryOnly) {
      query.select({
        decisionId: 1,
        decisionKey: 1,
        decisionSchemaVersion: 1,
        signalId: 1,
        symbol: 1,
        timestamp: 1,
        action: 1,
        decision: 1,
        executionStage: 1,
        dominantDirection: 1,
        heads: 1,
        'attribution.direction': 1,
        'riskDecision.action': 1,
        'riskDecision.proposedDecision': 1,
        'riskDecision.blockingReasons': 1,
        reasons: 1,
        executionSnapshot: 1
      });
    } else if (!includeRawFeatures) query.select({ features: 0, featureNames: 0 });
    const decisions = await query.lean() as RecordDocument[];
    if (!decisions.length) return [];
    const decisionKeys = [...new Set(decisions.flatMap(decisionSignalKeyCandidates))];
    const recordedSignalIds = decisions
      .map((decision) => String(decision.signalId ?? ''))
      .filter(Boolean);
    const signalFilters: Record<string, unknown>[] = [];
    if (decisionKeys.length) signalFilters.push({ decisionKey: { $in: decisionKeys } });
    if (recordedSignalIds.length) signalFilters.push({ signalId: { $in: recordedSignalIds } });
    const signalQuery = signalFilters.length
      ? this.signals.find({ $or: signalFilters }).sort({ timestamp: -1 })
      : null;
    if (summaryOnly) signalQuery?.select({ signalId: 1, decisionKey: 1, riskStatus: 1 });
    const signals = signalQuery
      ? await signalQuery.lean() as RecordDocument[]
      : [];
    const signalIds = [...new Set(signals.map((signal) => String(signal.signalId ?? '')).filter(Boolean))];
    const timestamps = [...new Set(decisions.map((decision) => dateValue(decision.timestamp)?.getTime()).filter((value): value is number => typeof value === 'number' && Number.isFinite(value)))].map((value) => new Date(value));
    const symbols = [...new Set(decisions.map((decision) => String(decision.symbol ?? '')).filter(Boolean))];
    const modelVersions = [...new Set(decisions.flatMap((decision) =>
      Array.isArray(decision.heads)
        ? decision.heads.map((head: RecordDocument) => String(head?.modelVersion ?? '')).filter(Boolean)
        : []
    ))];
    const [orders, positions, trades, predictions] = await Promise.all([
      signalIds.length
        ? this.orders.find({ signalId: { $in: signalIds } }).sort({ createdAt: -1 })
          .select(summaryOnly ? { signalId: 1, status: 1 } : {})
          .lean() as Promise<RecordDocument[]>
        : Promise.resolve([]),
      signalIds.length
        ? this.positions.find({ signalId: { $in: signalIds } }).sort({ openedAt: -1 })
          .select(summaryOnly ? { signalId: 1, status: 1 } : {})
          .lean() as Promise<RecordDocument[]>
        : Promise.resolve([]),
      signalIds.length
        ? this.trades.find({ signalId: { $in: signalIds } }).sort({ closedAt: -1 })
          .select(summaryOnly ? { signalId: 1, result: 1 } : {})
          .lean() as Promise<RecordDocument[]>
        : Promise.resolve([]),
      timestamps.length && symbols.length && modelVersions.length
        ? this.modelPredictions.find({
          timestamp: { $in: timestamps },
          symbol: { $in: symbols },
          modelVersion: { $in: modelVersions },
          ...(summaryOnly ? { horizon: '5m' } : {})
        })
          .select(summaryOnly ? {
            symbol: 1,
            timestamp: 1,
            modelVersion: 1,
            horizon: 1,
            prediction: 1,
            realizedOutcome: 1
          } : {})
          .lean() as Promise<RecordDocument[]>
        : Promise.resolve([])
    ]);
    return buildDecisionJournalEntries({
      decisions,
      signals,
      orders,
      positions,
      trades,
      predictions
    });
  }

  private async enrichTradesWithDecisionFactors(
    trades: RecordDocument[]
  ): Promise<RecordDocument[]> {
    const signalIds = [...new Set(trades.map((trade) => String(trade.signalId ?? '')).filter(Boolean))];
    if (!signalIds.length) return trades;
    const signals = await this.signals.find({ signalId: { $in: signalIds } })
      .select({ signalId: 1, decisionKey: 1, auditLineage: 1 })
      .lean() as RecordDocument[];
    const signalById = new Map(signals.map((signal) => [String(signal.signalId), signal]));
    const possibleDecisionKeys = [...new Set(signals.flatMap((signal) => {
      const key = String(signal.decisionKey ?? '');
      const core = normalizedDecisionCoreKey(key);
      return [key, core].filter(Boolean);
    }))];
    const decisions = possibleDecisionKeys.length
      ? await this.unifiedDecisions.find({ decisionKey: { $in: possibleDecisionKeys } })
        .select({ decisionKey: 1, attribution: 1 })
        .lean() as RecordDocument[]
      : [];
    const decisionByCore = new Map(
      decisions.map((decision) => [normalizedDecisionCoreKey(decision.decisionKey), decision])
    );
    return trades.map((trade) => {
      const signal = signalById.get(String(trade.signalId ?? ''));
      const decision = signal
        ? decisionByCore.get(normalizedDecisionCoreKey(signal.decisionKey))
        : undefined;
      return enrichTradeWithDecisionSnapshot(trade, signal, decision);
    });
  }

  private async computeRawFeatureLearningReport(): Promise<Record<string, unknown>> {
    const maximumTrades = 5_000;
    const recentTrades = await this.trades.find({
      source: { $in: ['paper', 'demo'] },
      strategy: { $ne: 'unified_learning_canary' },
      result: { $in: ['win', 'loss', 'breakeven'] }
    })
      .select({
        tradeId: 1,
        signalId: 1,
        symbol: 1,
        source: 1,
        direction: 1,
        result: 1,
        rMultiple: 1,
        openedAt: 1,
        closedAt: 1
      })
      .sort({ closedAt: -1 })
      .limit(maximumTrades)
      .lean() as RecordDocument[];
    const signalIds = [...new Set(
      recentTrades.map((trade) => String(trade.signalId ?? '')).filter(Boolean)
    )];
    const signals = signalIds.length
      ? await this.signals.find({ signalId: { $in: signalIds } })
        .select({ signalId: 1, decisionKey: 1 })
        .limit(maximumTrades)
        .lean() as RecordDocument[]
      : [];
    const signalById = new Map(
      signals.map((signal) => [String(signal.signalId ?? ''), signal])
    );
    const possibleDecisionKeys = [...new Set(signals.flatMap((signal) => {
      const key = String(signal.decisionKey ?? '').trim();
      const core = normalizedDecisionCoreKey(key);
      return [key, core, core ? `unified:${core}` : ''].filter(Boolean);
    }))];
    const decisions = possibleDecisionKeys.length || signalIds.length
      ? await this.unifiedDecisions.find({
        $or: [
          ...(possibleDecisionKeys.length ? [{ decisionKey: { $in: possibleDecisionKeys } }] : []),
          ...(signalIds.length ? [{ signalId: { $in: signalIds } }] : [])
        ]
      })
        .select({
          decisionKey: 1,
          signalId: 1,
          timestamp: 1,
          stateVersion: 1,
          featureSetVersion: 1,
          featureNames: 1,
          features: 1,
          factorCalibration: 1,
          'marketSnapshot.factorCalibration': 1,
          immutable: 1
        })
        .sort({ timestamp: -1 })
        .limit(maximumTrades * 2)
        .lean() as RecordDocument[]
      : [];
    const decisionBySignalId = new Map<string, RecordDocument>();
    const decisionByCore = new Map<string, RecordDocument>();
    const preferDecision = (
      existing: RecordDocument | undefined,
      candidate: RecordDocument
    ): RecordDocument => {
      if (!existing) return candidate;
      const existingFeatureCount = Array.isArray(existing.features) ? existing.features.length : 0;
      const candidateFeatureCount = Array.isArray(candidate.features) ? candidate.features.length : 0;
      return candidateFeatureCount > existingFeatureCount ? candidate : existing;
    };
    for (const decision of decisions) {
      const recordedSignalId = String(decision.signalId ?? '');
      if (recordedSignalId) {
        decisionBySignalId.set(
          recordedSignalId,
          preferDecision(decisionBySignalId.get(recordedSignalId), decision)
        );
      }
      const core = normalizedDecisionCoreKey(decision.decisionKey);
      if (core) {
        decisionByCore.set(core, preferDecision(decisionByCore.get(core), decision));
      }
    }
    const joined = recentTrades.map((trade) => {
      const signalId = String(trade.signalId ?? '');
      const signal = signalById.get(signalId);
      const decision = decisionBySignalId.get(signalId)
        ?? decisionByCore.get(normalizedDecisionCoreKey(signal?.decisionKey));
      return {
        tradeId: trade.tradeId,
        symbol: trade.symbol,
        source: trade.source,
        direction: trade.direction,
        result: trade.result,
        rMultiple: trade.rMultiple,
        openedAt: trade.openedAt,
        closedAt: trade.closedAt,
        decisionKey: decision?.decisionKey ?? signal?.decisionKey,
        decisionTimestamp: decision?.timestamp,
        stateVersion: decision?.stateVersion,
        featureSetVersion: decision?.featureSetVersion,
        featureNames: decision?.features && decision?.immutable !== false
          ? decision.featureNames
          : undefined,
        features: decision?.immutable !== false ? decision?.features : undefined,
        factorCalibration: decision?.factorCalibration
          ?? decision?.marketSnapshot?.factorCalibration
      };
    });
    return buildRawFeatureLearningReport(joined, {
      expectedFeatureCount: UNIFIED_MARKET_FEATURE_NAMES.length,
      maximumRecords: maximumTrades,
      minimumSamplesPerWindow: 30,
      minimumIndependentDays: 5,
      screenedFeatureLimit: 32,
      topFeatureLimit: 24,
      topInteractionLimit: 20
    });
  }

  private async loadRawFeatureLearningReport(): Promise<Record<string, unknown>> {
    if (this.rawFeatureLearningCache && this.rawFeatureLearningCache.expiresAt > Date.now()) {
      return this.rawFeatureLearningCache.value;
    }
    if (this.rawFeatureLearningInFlight) return this.rawFeatureLearningInFlight;
    this.rawFeatureLearningInFlight = this.computeRawFeatureLearningReport();
    try {
      const value = await this.rawFeatureLearningInFlight;
      this.rawFeatureLearningCache = {
        expiresAt: Date.now() + 60_000,
        value
      };
      return value;
    } finally {
      this.rawFeatureLearningInFlight = null;
    }
  }

  async decisionJournal(limit = 8): Promise<Record<string, unknown>> {
    const entries = await this.loadDecisionJournalEntries(limit, true);
    return {
      schemaVersion: 'decision-journal-report-v1',
      generatedAt: new Date().toISOString(),
      summary: summarizeDecisionJournal(entries),
      decisions: entries,
      learningPolicy: {
        allActionsRecorded: true,
        noTradeFeedback: 'matured_from_point_in_time_5m_head_feedback',
        executedTradeFeedback: 'broker_result_plus_standardized_head_feedback',
        automaticExecutionMutation: false,
        promotionRequirement: 'retraining_then_purged_walk_forward_and_locked_holdout'
      }
    };
  }

  private async computeDecisionLearning(): Promise<Record<string, unknown>> {
    const [newestTrades, exitObservations, journalEntries, replayReady, rawFeatureLearning] = await Promise.all([
      this.trades.find({
        source: { $in: ['paper', 'demo'] },
        strategy: { $ne: 'unified_learning_canary' },
        result: { $in: ['win', 'loss', 'breakeven'] }
      }).sort({ closedAt: -1 }).limit(50_000).lean() as Promise<RecordDocument[]>,
      this.exitLearningObservations
        ? this.exitLearningObservations.find().sort({ observedAt: -1 }).limit(50_000).lean() as Promise<RecordDocument[]>
        : Promise.resolve([]),
      this.loadDecisionJournalEntries(2_000, false, true),
      this.demoExperiences.countDocuments({
        source: 'demo',
        strategy: 'unified_candidate',
        executionStatus: 'closed',
        trainingEligible: true
      }),
      this.loadRawFeatureLearningReport()
    ]);
    // Query newest-first so the 50k cap never freezes on the oldest history;
    // restore chronological order for cumulative scorecard calculations.
    const rawTrades = [...newestTrades].reverse();
    const enrichedTrades = enrichTradesWithPathTelemetry(
      await this.enrichTradesWithDecisionFactors(rawTrades),
      exitObservations
    );
    const demoTrades = enrichedTrades.filter((trade) => trade.source === 'demo');
    const paperTrades = enrichedTrades.filter((trade) => trade.source === 'paper');
    return {
      schemaVersion: 'decision-learning-report-v1',
      generatedAt: new Date().toISOString(),
      sourceScope: 'closed_demo_and_paper_trades_with_decision_lineage',
      tradeCounts: {
        total: enrichedTrades.length,
        demo: demoTrades.length,
        paper: paperTrades.length
      },
      decisionFeedback: summarizeDecisionJournal(journalEntries),
      learningScorecards: buildTradeLearningScorecards(enrichedTrades),
      rawFeatureLearning,
      exitLearning: buildExitLearningSummary(exitObservations),
      replayEvidence: {
        unifiedCandidateDemoExperiencesReady: replayReady,
        use: 'candidate_calibration_and_future_challenger_research',
        directlyChangesCurrentModel: false
      },
      profitProtection: {
        enabled: this.config.get<boolean>('DEMO_PROFIT_PROTECTION_ENABLED') !== false,
        policyVersion: DEMO_PROFIT_PROTECTION_POLICY_VERSION,
        activationR: numeric(this.config.get('DEMO_PROFIT_PROTECTION_ACTIVATION_R')),
        fullActivationR: numeric(this.config.get('DEMO_PROFIT_PROTECTION_FULL_ACTIVATION_R')),
        minimumNetExitProfitR: numeric(this.config.get('DEMO_PROFIT_PROTECTION_MIN_EXIT_PROFIT_R')),
        marketExitRequiresCompleteCostEstimate: true,
        executionLane: 'managed_mt5_demo_only'
      },
      safeguards: {
        associationIsNotCausation: true,
        scorecardsChangeExecutionAutomatically: false,
        noTradeOutcomeSeparatedFromBrokerOutcome: true,
        nextUse: 'versioned_retraining_with_time_split_validation'
      }
    };
  }

  async decisionLearning(): Promise<Record<string, unknown>> {
    if (this.decisionLearningCache && this.decisionLearningCache.expiresAt > Date.now()) {
      return this.decisionLearningCache.value;
    }
    if (this.decisionLearningInFlight) return this.decisionLearningInFlight;
    this.decisionLearningInFlight = this.computeDecisionLearning();
    try {
      const value = await this.decisionLearningInFlight;
      this.decisionLearningCache = {
        expiresAt: Date.now() + 30_000,
        value
      };
      return value;
    } finally {
      this.decisionLearningInFlight = null;
    }
  }

  async paperSummary(): Promise<Record<string, unknown>> {
    const initialBalance = this.config.get<number>('BACKTEST_INITIAL_BALANCE') ?? 10_000;
    const [closed, openPositions, exitObservations] = await Promise.all([
      this.trades.find({ source: 'paper', strategy: { $ne: 'unified_learning_canary' }, result: { $in: ['win', 'loss', 'breakeven'] } }).sort({ closedAt: 1 }).lean() as Promise<RecordDocument[]>,
      this.positions.find({ source: 'paper', strategy: { $ne: 'unified_learning_canary' }, status: 'open' }).sort({ openedAt: -1 }).lean() as Promise<RecordDocument[]>,
      this.exitLearningObservations
        ? this.exitLearningObservations.find().sort({ observedAt: -1 }).limit(50_000).lean() as Promise<RecordDocument[]>
        : Promise.resolve([])
    ]);
    const metrics = calculatePaperMetrics(closed as ClosedPaperTrade[], initialBalance);
    const today = this.currentDay();
    const closedToday = closed.filter((trade) => this.dayKey(trade.closedAt) === today);
    const todayMetrics = calculatePaperMetrics(closedToday as ClosedPaperTrade[], initialBalance);
    const candidateInitialBalanceRaw = Number(this.config.get('UNIFIED_CANDIDATE_PAPER_INITIAL_BALANCE', 10_000));
    const candidateInitialBalance = Number.isFinite(candidateInitialBalanceRaw) && candidateInitialBalanceRaw > 0
      ? candidateInitialBalanceRaw
      : 10_000;
    const standardClosed = closed.filter((trade) => trade.strategy !== 'unified_candidate' && trade.strategy !== 'unified_learning_canary');
    const candidateClosed = closed.filter((trade) => trade.strategy === 'unified_candidate');
    const standardOpen = openPositions.filter((position) => position.strategy !== 'unified_candidate' && position.strategy !== 'unified_learning_canary');
    const candidateOpen = openPositions.filter((position) => position.strategy === 'unified_candidate');
    const lane = (
      laneClosed: RecordDocument[],
      laneOpen: RecordDocument[],
      laneInitialBalance: number
    ): Record<string, unknown> => {
      const laneMetrics = calculatePaperMetrics(laneClosed as ClosedPaperTrade[], laneInitialBalance);
      const unrealizedPnl = laneOpen.reduce((sum, position) => sum + numeric(position.pnl), 0);
      return {
        initialBalance: laneInitialBalance,
        metrics: laneMetrics,
        openPositions: laneOpen.length,
        unrealizedPnl,
        markToMarketEquity: laneMetrics.finalEquity + unrealizedPnl
      };
    };
    const candidateEnabled = String(this.config.get('UNIFIED_CANDIDATE_PAPER_ENABLED', false)).toLowerCase() === 'true'
      && String(this.config.get('TRADING_MODE', 'demo')).toLowerCase() === 'demo'
      && String(this.config.get('LIVE_TRADING_ENABLED', false)).toLowerCase() !== 'true';
    return {
      mode: 'paper',
      timezone: this.timezone,
      initialBalance,
      metrics,
      metricsScope: 'aggregate_all_paper_lanes_compatibility_view',
      today: { day: today, ...todayMetrics },
      lanes: {
        standard: lane(standardClosed, standardOpen, initialBalance),
        candidatePaper: {
          enabled: candidateEnabled,
          ...lane(candidateClosed, candidateOpen, candidateInitialBalance),
          executionEligible: false,
          riskGuardAllowed: false,
          mt5OrderAllowed: false
        }
      },
      openPositions: openPositions.map((position) => this.cleanPosition(position)),
      recentTrades: closed.slice(-10).reverse().map((trade) => this.cleanTrade(trade)),
      learningScorecards: buildTradeLearningScorecards(closed),
      exitLearning: buildExitLearningSummary(exitObservations),
      profitProtection: {
        enabled: this.config.get<boolean>('DEMO_PROFIT_PROTECTION_ENABLED') !== false,
        policyVersion: DEMO_PROFIT_PROTECTION_POLICY_VERSION,
        activationR: numeric(this.config.get('DEMO_PROFIT_PROTECTION_ACTIVATION_R')),
        fullActivationR: numeric(this.config.get('DEMO_PROFIT_PROTECTION_FULL_ACTIVATION_R')),
        minimumNetExitProfitR: numeric(this.config.get('DEMO_PROFIT_PROTECTION_MIN_EXIT_PROFIT_R')),
        marketExitRequiresCompleteCostEstimate: true,
        executionLane: 'managed_mt5_demo_only'
      },
      dataStatus: closed.length || openPositions.length ? 'data_available' : 'no_paper_trading_data_yet'
    };
  }

  /**
   * Source-backed performance telemetry for the broker execution lane.
   * Older releases did not persist account-equity snapshots, so this exposes
   * the realized balance path plus one current MT5 equity mark. It never
   * fabricates historical equity from closed trades.
   */
  async demoPerformanceSummary(maximumPoints = 120): Promise<Record<string, unknown>> {
    const observedAt = new Date().toISOString();
    const [closed, account, risk] = await Promise.all([
      this.trades.find({
        source: 'demo',
        strategy: { $ne: 'unified_learning_canary' },
        result: { $in: ['win', 'loss', 'breakeven'] }
      }).sort({ closedAt: 1 }).lean() as Promise<RecordDocument[]>,
      this.tradingEngineSnapshot('/account'),
      this.tradingEngineSnapshot('/risk-snapshot?strategy=unified_candidate', true)
    ]);
    const accountAvailable = account?.available === true;
    const balance = accountAvailable ? optionalNumeric(account?.balance) : null;
    const equity = accountAvailable ? optionalNumeric(account?.equity) : null;
    const actualMode = typeof account?.trade_mode === 'string' ? account.trade_mode : null;
    const configuredMode = typeof account?.configured_mode === 'string' ? account.configured_mode : null;
    const actualIsDemo = actualMode === 'demo' && configuredMode === 'demo';
    const recordedMetrics = calculateRecordedBrokerMetrics(closed);
    const curve = buildRecordedBrokerBalanceCurve(closed, balance, maximumPoints);
    const brokerDrawdown = risk?.available === true ? optionalNumeric(risk.totalDrawdown) : null;
    const brokerPeakEquity = risk?.available === true ? optionalNumeric(risk.peakEquity90d) : null;
    const lastClosedTradeAt = serializeDate(closed.at(-1)?.closedAt);
    const accountMark = balance !== null || equity !== null
      ? {
        key: `mt5-account-mark-${observedAt}`,
        kind: 'account_mark',
        symbol: null,
        timestamp: observedAt,
        pnl: null,
        rMultiple: null,
        result: null,
        balance,
        equity,
        drawdown: brokerDrawdown
      }
      : null;
    const accountMarks = await this.retainBrokerAccountMark(accountMark);
    const combinedCurve = [...curve, ...accountMarks]
      .sort((left, right) => String(left.timestamp ?? '').localeCompare(String(right.timestamp ?? '')));
    return {
      schemaVersion: 'broker-performance-telemetry-v1',
      generatedAt: observedAt,
      mode: actualMode ?? configuredMode ?? 'unavailable',
      source: 'mt5_account_snapshot_plus_recorded_demo_closes',
      account: {
        available: accountAvailable,
        actualIsDemo,
        tradeMode: actualMode,
        configuredMode,
        currency: typeof account?.currency === 'string' ? account.currency : null,
        balance,
        equity,
        unrealizedPnl: balance !== null && equity !== null ? equity - balance : null,
        observedAt: accountAvailable ? observedAt : null
      },
      risk: {
        available: risk?.available === true,
        strategy: risk?.strategy ?? null,
        strategyEquity: optionalNumeric(risk?.strategyEquity),
        strategyOpenPnl: optionalNumeric(risk?.strategyOpenPnl),
        currentDrawdown: brokerDrawdown,
        dailyDrawdown: optionalNumeric(risk?.dailyDrawdown),
        peakEquity90d: brokerPeakEquity,
        realizedPnlToday: optionalNumeric(risk?.realizedPnlToday),
        observedAt: risk?.available === true ? observedAt : null
      },
      metrics: {
        ...recordedMetrics,
        currentBalance: balance,
        currentEquity: equity,
        currentDrawdown: brokerDrawdown,
        peakEquity90d: brokerPeakEquity
      },
      curve: combinedCurve,
      recentTrades: closed.slice(-Math.max(1, Math.trunc(maximumPoints) || 120)).map((trade) => cleanTradeReportRecord(trade)),
      freshness: {
        accountObservedAt: accountAvailable ? observedAt : null,
        riskObservedAt: risk?.available === true ? observedAt : null,
        lastClosedTradeAt,
        responseGeneratedAt: observedAt,
        accountSnapshotHistoryStartedAt: serializeDate(accountMarks[0]?.timestamp),
        accountSnapshotCount: accountMarks.length
      },
      integrity: {
        historicalEquitySnapshotsAvailable: accountMarks.length > 1,
        historicalEquitySnapshotScope: 'persisted_bounded_mt5_observations',
        historicalBalanceMethod: 'current_mt5_balance_minus_visible_recorded_demo_trade_pnl',
        currentBalanceAndEquityAreDirectMt5Observations: accountAvailable,
        currentDrawdownIsDirectTradingEngineRiskObservation: risk?.available === true,
        externalCashFlowsAndManualTradesNotAttributedToBotPnl: true,
        missingNumericTelemetryZeroFilled: false
      },
      dataStatus: accountAvailable
        ? closed.length ? 'broker_and_recorded_demo_trades_available' : 'broker_available_no_recorded_demo_closes'
        : closed.length ? 'recorded_demo_trades_only_broker_unavailable' : 'no_demo_performance_data'
    };
  }

  async latestSignals(limit = 10): Promise<Record<string, unknown>> {
    const records = await this.signals.find().sort({ timestamp: -1 }).limit(limit).lean() as RecordDocument[];
    return { generatedAt: new Date().toISOString(), signals: records.map((signal) => ({ signalId: signal.signalId, symbol: signal.symbol, timeframe: signal.timeframe, direction: signal.direction, confidence: numeric(signal.confidence), finalScore: numeric(signal.finalScore), riskStatus: signal.riskStatus, riskBlockReasons: signal.riskBlockReasons ?? [], reason: signal.reason ?? [], timestamp: serializeDate(signal.timestamp) })) };
  }

  async latestNews(limit = 10): Promise<Record<string, unknown>> {
    const records = await this.news.find({ isDuplicate: { $ne: true } }).sort({ publishedAt: -1 }).limit(limit).lean() as RecordDocument[];
    const ids = records.map((record) => record._id).filter(Boolean);
    const analyses = ids.length ? await this.analyses.find({ newsId: { $in: ids }, jsonValid: true }).sort({ analyzedAt: -1 }).lean() as RecordDocument[] : [];
    const byNewsId = new Map<string, RecordDocument>();
    for (const analysis of analyses) { const key = String(analysis.newsId); if (!byNewsId.has(key)) byNewsId.set(key, analysis); }
    return { generatedAt: new Date().toISOString(), news: records.map((item) => {
      const analysis = byNewsId.get(String(item._id));
      return { id: String(item._id), title: item.title, source: item.source, sourceType: item.sourceType, url: item.url, publishedAt: serializeDate(item.publishedAt), collectedAt: serializeDate(item.collectedAt), analysis: analysis ? { eventType: analysis.eventType, country: analysis.country ?? null, currency: analysis.currency ?? null, impactLevel: analysis.impactLevel, tone: analysis.tone, affectedSymbols: analysis.affectedSymbols ?? [], expectedBias: analysis.expectedBias ?? {}, confidence: numeric(analysis.confidence), tradePermission: analysis.tradePermission, modelProvider: analysis.modelProvider ?? null, modelVersion: analysis.modelVersion ?? null, structuredSignals: analysis.structuredSignals ?? null, summary: analysis.summary, reason: analysis.reason, titleFa: analysis.titleFa ?? null, summaryFa: analysis.summaryFa ?? null, reasonFa: analysis.reasonFa ?? null, marketImpactFa: analysis.marketImpactFa ?? null } : null };
    }) };
  }

  async latestNewsClusters(limit = 10): Promise<Record<string, unknown>> {
    const records = await this.newsClusters.find().sort({ importanceScore: -1, lastSeenAt: -1 }).limit(limit).lean() as RecordDocument[];
    return {
      generatedAt: new Date().toISOString(),
      clusters: records.map((cluster) => ({
        id: String(cluster._id),
        title: cluster.title,
        titleFa: cluster.titleFa ?? null,
        summaryFa: cluster.summaryFa ?? null,
        reasonFa: cluster.reasonFa ?? null,
        sourceNames: cluster.sourceNames ?? [],
        sourceCount: numeric(cluster.sourceCount),
        affectedSymbols: cluster.affectedSymbols ?? [],
        eventType: cluster.eventType,
        currency: cluster.currency,
        expectedBias: cluster.expectedBias ?? {},
        structuredSignals: cluster.structuredSignals ?? null,
        confidence: numeric(cluster.confidence),
        impactLevel: cluster.impactLevel,
        conflicting: cluster.conflicting === true,
        importanceScore: numeric(cluster.importanceScore),
        firstSeenAt: serializeDate(cluster.firstSeenAt),
        lastSeenAt: serializeDate(cluster.lastSeenAt)
      }))
    };
  }

  async riskSummary(compact = false): Promise<Record<string, unknown>> {
    const now = Date.now();
    const cached = this.riskSummaryCache.get(compact);
    if (cached && cached.expiresAt > now) return cached.value;
    const existing = this.riskSummaryInFlight.get(compact);
    if (existing) return existing;
    const request = this.buildRiskSummary(compact);
    this.riskSummaryInFlight.set(compact, request);
    try {
      const value = await request;
      const ttlSeconds = Math.max(
        2,
        Math.min(
          30,
          Number.parseInt(process.env.RISK_STATUS_CACHE_SECONDS ?? '5', 10) || 5
        )
      );
      this.riskSummaryCache.set(compact, {
        expiresAt: Date.now() + ttlSeconds * 1_000,
        value
      });
      return value;
    } finally {
      this.riskSummaryInFlight.delete(compact);
    }
  }

  private async buildRiskSummary(compact: boolean): Promise<Record<string, unknown>> {
    const since = new Date(Date.now() - 24 * 60 * 60 * 1000);
    const [events, blockedSignals, runtimeSnapshot] = await Promise.all([
      this.riskEvents.find(
        { timestamp: { $gte: since }, severity: { $in: ['warning', 'critical'] } },
        {
          eventId: 1,
          severity: 1,
          type: 1,
          symbol: 1,
          reason: 1,
          actionTaken: 1,
          timestamp: 1
        }
      ).sort({ timestamp: -1 }).limit(compact ? 10 : 20).lean() as Promise<RecordDocument[]>,
      this.signals.countDocuments({ createdAt: { $gte: since }, riskStatus: 'blocked' }),
      this.runtime.snapshot()
    ]);
    const runtimeValues = Object.fromEntries(runtimeSnapshot.settings.map((setting) => [setting.key, setting.value]));
    return {
      compact,
      mode: this.config.get<string>('TRADING_MODE'), autoTradeEnabled: this.config.get<boolean>('AUTO_TRADE_ENABLED'), liveTradingSupported: false,
      settingsRevision: runtimeSnapshot.revision,
      settingsApplication: runtimeSnapshot.application,
      limits: { demoUnrestrictedExecutionEnabled: runtimeValues.demoUnrestrictedExecutionEnabled, riskPerTrade: runtimeValues.accountRiskPerTrade, maxDailyDrawdown: runtimeValues.maxDailyDrawdown, maxTotalDrawdown: runtimeValues.maxTotalDrawdown, maxTradesPerDay: runtimeValues.maxTradesPerDay, maxOpenPositions: runtimeValues.maxOpenPositions, maxConsecutiveLosses: runtimeValues.maxConsecutiveLosses, minTradeConfidence: runtimeValues.minTradeConfidence },
      fastDemoLimits: { explorationEnabled: runtimeValues.fastScalpDemoExplorationEnabled, explorationRate: runtimeValues.fastScalpDemoExplorationRate, minTradeConfidence: runtimeValues.fastScalpDemoMinTradeConfidence, maxTradesPerDay: runtimeValues.fastScalpDemoMaxTradesPerDay, maxConsecutiveLosses: runtimeValues.fastScalpDemoMaxConsecutiveLosses, maxDailyDrawdown: runtimeValues.fastScalpDemoMaxDailyDrawdown, maxTotalDrawdown: runtimeValues.fastScalpDemoMaxTotalDrawdown },
      rlDemoLimits: { executionEnabled: runtimeValues.rlDemoExecutionEnabled, minTradeConfidence: runtimeValues.rlDemoMinTradeConfidence, maxTradesPerDay: runtimeValues.rlDemoMaxTradesPerDay, maxConsecutiveLosses: runtimeValues.rlDemoMaxConsecutiveLosses, maxDailyDrawdown: runtimeValues.rlDemoMaxDailyDrawdown, maxTotalDrawdown: runtimeValues.rlDemoMaxTotalDrawdown },
      candidateDemoLimits: {
        executionConfigured: this.candidateDemoExecutionConfigured(runtimeValues.unifiedCandidateDemoExecutionEnabled === true),
        executionEnabled: runtimeValues.unifiedCandidateDemoExecutionEnabled,
        // Compatibility input may still exist in an old runtime revision, but
        // rejected Unified bundles have no execution authority at any layer.
        allowRejectedExploration: false,
        rejectedExplorationLegacySettingIgnored: true,
        accountVerification: 'required_before_every_order',
        minSignalConfidence: runtimeValues.unifiedCandidateDemoMinSignalConfidence,
        minTradeConfidence: runtimeValues.unifiedCandidateDemoMinTradeConfidence,
        minEdgeR: runtimeValues.unifiedCandidateDemoMinEdgeR,
        maxTradesPerDay: runtimeValues.unifiedCandidateDemoMaxTradesPerDay,
        maxOpenPositions: runtimeValues.unifiedCandidateDemoMaxOpenPositions,
        maxConsecutiveLosses: runtimeValues.unifiedCandidateDemoMaxConsecutiveLosses,
        lossStreakCooldownMinutes: runtimeValues.unifiedCandidateDemoLossStreakCooldownMinutes,
        maxDailyDrawdown: runtimeValues.unifiedCandidateDemoMaxDailyDrawdown,
        maxTotalDrawdown: runtimeValues.unifiedCandidateDemoMaxTotalDrawdown,
        stopAtrMultiplier: this.config.get<number>('UNIFIED_CANDIDATE_DEMO_STOP_ATR_MULTIPLIER'),
        targetAtrMultiplier: this.config.get<number>('UNIFIED_CANDIDATE_DEMO_TARGET_ATR_MULTIPLIER'),
        maxHoldMinutes: this.config.get<number>('UNIFIED_CANDIDATE_DEMO_MAX_HOLD_MINUTES'),
        maximumOrderLot: this.config.get<number>('MAX_ORDER_LOT')
      },
      blockedSignalsLast24h: blockedSignals,
      recentEvents: events.map((event) => ({ eventId: event.eventId, severity: event.severity, type: event.type, symbol: event.symbol, reason: event.reason, actionTaken: event.actionTaken, timestamp: serializeDate(event.timestamp) }))
    };
  }

  async upcomingEconomicEvents(limit = 10): Promise<Record<string, unknown>> {
    const now = new Date();
    // Keep a bounded post-release window in the same response.  The workers'
    // blackout logic needs the event after its scheduled time; a future-only
    // query made that branch silently fail open.
    const lookbackMinutes = Math.max(15, Math.min(240, Number.parseInt(this.config.get<string>('ECONOMIC_EVENT_LOOKBACK_MINUTES', '90'), 10) || 90));
    const until = new Date(now.getTime() + 7 * 24 * 60 * 60 * 1000);
    const from = new Date(now.getTime() - lookbackMinutes * 60_000);
    const records = await this.economicEvents.find({ scheduledAt: { $gte: from, $lte: until } }).sort({ scheduledAt: 1, impactLevel: -1 }).limit(limit).lean() as RecordDocument[];
    return { generatedAt: now.toISOString(), timezone: this.timezone, lookbackMinutes, events: records.map((event) => ({ eventName: event.eventName, eventTypeId: event.eventTypeId ?? null, eventFamily: event.eventFamily ?? null, country: event.country, currency: event.currency, scheduledAt: serializeDate(event.scheduledAt), actualAvailableAt: serializeDate(event.actualAvailableAt), firstActualAvailableAt: serializeDate(event.firstActualAvailableAt), actual: event.actual, firstActual: event.firstActual ?? null, forecast: event.forecast, forecastAtRelease: event.forecastAtRelease ?? null, firstForecastAtRelease: event.firstForecastAtRelease ?? null, previous: event.previous, initialPrevious: event.initialPrevious ?? null, revisedPrevious: event.revisedPrevious ?? null, firstRevisedPrevious: event.firstRevisedPrevious ?? null, revision: event.revision ?? null, impactLevel: event.impactLevel, source: event.source, canonicalReleaseKey: event.canonicalReleaseKey ?? null, knowledgeMode: event.knowledgeMode ?? null })) };
  }

  async languageLearningProgress(limit = 24): Promise<Record<string, unknown>> {
    const records = await this.operationalNotifications.find({
      source: 'news_language_training',
      stage: { $in: ['completed', 'rejected', 'failed'] }
    }).sort({ occurredAt: -1 }).limit(limit).lean() as RecordDocument[];
    const points = records.reverse().map((record) => {
      const payload = record.payload && typeof record.payload === 'object'
        ? record.payload as RecordDocument
        : {};
      const metrics = payload.metrics && typeof payload.metrics === 'object'
        ? payload.metrics as RecordDocument
        : {};
      const preferred = (...keys: string[]): number | null => {
        for (const key of keys) {
          const value = optionalNumeric(metrics[key]);
          if (value !== null) return value;
        }
        return null;
      };
      return {
        runId: String(record.runId ?? ''),
        occurredAt: serializeDate(record.occurredAt),
        stage: String(record.stage ?? 'unknown'),
        resultStatus: String(payload.resultStatus ?? record.stage ?? 'unknown'),
        modelVersion: typeof payload.modelVersion === 'string'
          ? payload.modelVersion.slice(0, 180)
          : null,
        detail: typeof payload.detail === 'string'
          ? payload.detail.slice(0, 240)
          : null,
        samples: optionalNumeric(payload.samples),
        trainSamples: optionalNumeric(payload.trainSamples),
        validationSamples: optionalNumeric(payload.validationSamples),
        testSamples: optionalNumeric(payload.testSamples),
        trustedTeacherSamples: optionalNumeric(metrics.trusted_teacher_documents),
        excludedSelfLabels: optionalNumeric(metrics.local_language_self_labels_excluded),
        embeddingDimensions: optionalNumeric(metrics.multilingual_embedding_dimensions),
        qualityGatePassed: optionalNumeric(metrics.quality_gate_passed),
        eventMacroF1: preferred(
          'locked_test_trusted_teacher_raw_event_type_macro_f1',
          'locked_test_weak_label_raw_event_type_macro_f1'
        ),
        impactMacroF1: preferred(
          'locked_test_trusted_teacher_raw_impact_level_macro_f1',
          'locked_test_weak_label_raw_impact_level_macro_f1'
        ),
        currencyMacroF1: preferred(
          'locked_test_trusted_teacher_raw_currency_macro_f1',
          'locked_test_weak_label_raw_currency_macro_f1'
        ),
        toneMacroF1: preferred(
          'locked_test_trusted_teacher_raw_tone_macro_f1',
          'locked_test_weak_label_raw_tone_macro_f1'
        )
      };
    });
    return {
      generatedAt: new Date().toISOString(),
      schedule: {
        autoRun: this.config.get<boolean>('NEWS_LANGUAGE_TRAINING_AUTO_RUN', true),
        runOnStart: this.config.get<boolean>('NEWS_LANGUAGE_TRAINING_RUN_ON_START', true),
        intervalSeconds: this.config.get<number>('NEWS_LANGUAGE_TRAINING_INTERVAL_SECONDS', 3_600),
        minimumSamples: this.config.get<number>('NEWS_LANGUAGE_MIN_SAMPLES', 300),
        minimumTrustedSamples: this.config.get<number>('NEWS_LANGUAGE_MIN_TRUSTED_SAMPLES', 200)
      },
      interpretation: 'multilingual_news_understanding_not_market_direction_or_profit',
      points
    };
  }

  async overview(): Promise<Record<string, unknown>> {
    const [paper, demoPerformance, signals, news, risk, economicEvents] = await Promise.all([
      this.paperSummary(),
      this.demoPerformanceSummary(),
      this.latestSignals(1),
      this.latestNews(1),
      this.riskSummary(),
      this.upcomingEconomicEvents(3)
    ]);
    const candidateDemoExecutionConfigured = (risk.candidateDemoLimits as Record<string, unknown> | undefined)?.executionConfigured === true;
    return {
      generatedAt: new Date().toISOString(),
      safety: {
        tradingMode: risk.mode,
        autoTradeEnabled: risk.autoTradeEnabled,
        candidateDemoExecutionConfigured,
        candidateDemoAccountVerification: 'required_before_every_order',
        liveTradingSupported: false,
        executionReadiness: candidateDemoExecutionConfigured
          ? 'CANDIDATE_DEMO_CONFIGURED_ACCOUNT_RECHECK_REQUIRED'
          : 'EXECUTION_NOT_READY',
        disclaimer: 'Automated trading is risk-gated and can lose money. Not financial advice.'
      },
      paper,
      demoPerformance,
      latestSignal: (signals.signals as unknown[])[0] ?? null,
      latestNews: (news.news as unknown[])[0] ?? null,
      upcomingEconomicEvents: economicEvents.events,
      risk: { blockedSignalsLast24h: risk.blockedSignalsLast24h, recentEvents: (risk.recentEvents as unknown[]).slice(0, 3) }
    };
  }

  private async alertsPaused(): Promise<boolean> { return (await this.alertsStatus()).paused === true; }
  async alertsStatus(): Promise<Record<string, unknown>> {
    const record = await this.settings.findOne({ key: 'telegram_alerts_paused' }).lean() as RecordDocument | null;
    return { paused: record?.value === true, updatedAt: serializeDate(record?.updatedAt ?? record?.createdAt) };
  }
  async setAlertsPaused(paused: boolean): Promise<Record<string, unknown>> {
    await this.settings.updateOne({ key: 'telegram_alerts_paused' }, { $set: { value: paused } }, { upsert: true });
    return { paused, updatedAt: new Date().toISOString() };
  }

  async recordOperationalNotification(input: OperationalNotificationInput): Promise<Record<string, unknown>> {
    return upsertOperationalNotification(this.operationalNotifications, input);
  }

  async privateDailyPnlPending(): Promise<Record<string, unknown>> {
    const generatedAt = new Date().toISOString();
    const latest = normalizeBrokerDailyPnl(await this.privateDailyBrokerSnapshot());
    if (!latest.available) {
      return {
        contractVersion: PRIVATE_DAILY_REPORT_CONTRACT,
        generatedAt,
        available: false,
        reason: latest.reason,
        reportId: null,
        report: null,
        delivery: null
      };
    }
    let normalized = latest;
    const cursorDocument = await this.settings.findOne({
      'value.schemaVersion': 'telegram-private-daily-pnl-delivery-v1',
      'value.destination': 'telegram_admin_private',
      'value.accountKey': latest.accountKey
    }).sort({ 'value.accountDayKey': -1 }).lean() as RecordDocument | null;
    const cursor = cursorDocument ? privateDailyDeliveryMarker(cursorDocument.value) : null;
    if (cursorDocument && (!cursor || cursor.accountDayKey > latest.accountDayKey)) {
      return {
        contractVersion: PRIVATE_DAILY_REPORT_CONTRACT,
        generatedAt,
        available: false,
        reason: 'PRIVATE_DAILY_PNL_DELIVERY_CURSOR_INVALID',
        reportId: null,
        report: null,
        delivery: null
      };
    }
    if (cursor && cursor.accountDayKey < latest.accountDayKey) {
      const nextDay = nextBrokerAccountDay(cursor.accountDayKey);
      const next = normalizeBrokerDailyPnl(nextDay ? await this.privateDailyBrokerSnapshot(nextDay) : null);
      if (
        !nextDay
        || !next.available
        || next.accountKey !== latest.accountKey
        || next.accountDayKey !== nextDay
        || next.accountDayKey > latest.accountDayKey
      ) {
        return {
          contractVersion: PRIVATE_DAILY_REPORT_CONTRACT,
          generatedAt,
          available: false,
          reason: next.available ? 'PRIVATE_DAILY_PNL_CATCH_UP_IDENTITY_INVALID' : next.reason,
          reportId: null,
          report: null,
          delivery: null
        };
      }
      normalized = next;
    }
    const reportId = privateDailyReportId(normalized.accountKey, normalized.accountDayKey);
    const settingKey = privateDailyDeliverySettingKey(reportId)!;
    const marker = await this.settings.findOne({ key: settingKey }).lean() as RecordDocument | null;
    const markerValue = marker ? privateDailyDeliveryMarker(marker.value) : null;
    if (marker && (
      !markerValue
      || markerValue.accountKey !== normalized.accountKey
      || markerValue.accountDayKey !== normalized.accountDayKey
      || markerValue.reportId !== reportId
    )) {
      return {
        contractVersion: PRIVATE_DAILY_REPORT_CONTRACT,
        generatedAt,
        available: false,
        reason: 'PRIVATE_DAILY_PNL_DELIVERY_MARKER_INVALID',
        reportId: null,
        report: null,
        delivery: null
      };
    }
    return {
      contractVersion: PRIVATE_DAILY_REPORT_CONTRACT,
      generatedAt,
      available: true,
      reason: null,
      reportId,
      report: normalized.report,
      delivery: {
        destination: 'telegram_admin_private',
        delivered: markerValue !== null,
        deliveredAt: markerValue?.deliveredAt ?? null,
        messageId: markerValue ? markerValue.messageId : null
      }
    };
  }

  async markPrivateDailyPnlDelivered(
    reportId: unknown,
    messageId: unknown
  ): Promise<Record<string, unknown>> {
    const settingKey = typeof reportId === 'string'
      ? privateDailyDeliverySettingKey(reportId)
      : null;
    if (!settingKey || !Number.isSafeInteger(messageId) || Number(messageId) < 1) {
      return { updated: false, reason: 'PRIVATE_DAILY_PNL_DELIVERY_INVALID' };
    }
    const alreadyStored = await this.settings.findOne({ key: settingKey }).lean() as RecordDocument | null;
    const storedMarker = alreadyStored ? privateDailyDeliveryMarker(alreadyStored.value) : null;
    if (alreadyStored) {
      if (!storedMarker || storedMarker.reportId !== reportId) {
        return { updated: false, reason: 'PRIVATE_DAILY_PNL_DELIVERY_MARKER_INVALID' };
      }
      return storedMarker.messageId === Number(messageId)
        ? { updated: true, idempotent: true }
        : { updated: false, reason: 'PRIVATE_DAILY_PNL_ALREADY_DELIVERED' };
    }
    const pending = await this.privateDailyPnlPending();
    const normalized = normalizeBrokerDailyPnl(pending.available === true ? pending.report : null);
    if (!normalized.available || pending.reportId !== reportId) {
      return { updated: false, reason: 'PRIVATE_DAILY_PNL_REPORT_ID_MISMATCH' };
    }
    const value = {
      schemaVersion: 'telegram-private-daily-pnl-delivery-v1',
      destination: 'telegram_admin_private',
      accountKey: normalized.accountKey,
      accountDayKey: normalized.accountDayKey,
      reportId,
      messageId: Number(messageId),
      deliveredAt: new Date()
    };
    let inserted = false;
    try {
      const result = await this.settings.updateOne(
        { key: settingKey },
        { $setOnInsert: { key: settingKey, value } },
        { upsert: true }
      );
      inserted = result.upsertedCount === 1;
    } catch (error) {
      const code = error !== null && typeof error === 'object' && 'code' in error
        ? Number((error as { code?: unknown }).code)
        : 0;
      if (code !== 11_000) throw error;
    }
    const existing = await this.settings.findOne({ key: settingKey }).lean() as RecordDocument | null;
    const existingValue = existing ? privateDailyDeliveryMarker(existing.value) : null;
    if (
      existingValue
      && existingValue.reportId === reportId
      && existingValue.messageId === Number(messageId)
    ) return { updated: true, idempotent: !inserted };
    return {
      updated: false,
      reason: existingValue ? 'PRIVATE_DAILY_PNL_ALREADY_DELIVERED' : 'PRIVATE_DAILY_PNL_DELIVERY_NOT_RECORDED'
    };
  }

  async undeliveredNotifications(limit = 10): Promise<Record<string, unknown>> {
    if (await this.alertsPaused()) return { alertsPaused: true, items: [] };
    const cutoff = new Date(Date.now() - (this.config.get<number>('TELEGRAM_NOTIFICATION_LOOKBACK_MINUTES') ?? 180) * 60_000);
    const [newsClusters, signals, trades, riskEvents, economicEvents, operationalEvents] = await Promise.all([
      this.newsClusters.find({ telegramDeliveredAt: { $exists: false }, lastSeenAt: { $gte: cutoff } }).sort({ importanceScore: -1, lastSeenAt: -1 }).limit(limit).lean() as Promise<RecordDocument[]>,
      // Unified Demo execution still needs an internal signal row for
      // idempotency and lineage. It is not a signal product, so do not emit a
      // Telegram "signal" alert before the broker outcome exists.
      this.signals.find({
        telegramDeliveredAt: { $exists: false },
        createdAt: { $gte: cutoff },
        'auditLineage.userFacingSignal': { $ne: false }
      }).sort({ timestamp: -1 }).limit(limit).lean() as Promise<RecordDocument[]>,
      this.trades.find({ source: { $in: ['paper', 'demo', 'live'] }, strategy: { $ne: 'unified_learning_canary' }, telegramDeliveredAt: { $exists: false }, createdAt: { $gte: cutoff } }).sort({ createdAt: -1 }).limit(limit).lean() as Promise<RecordDocument[]>,
      this.riskEvents.find({ severity: { $in: ['warning', 'critical'] }, telegramDeliveredAt: { $exists: false }, createdAt: { $gte: cutoff } }).sort({ timestamp: -1 }).limit(limit).lean() as Promise<RecordDocument[]>,
      this.economicEvents.find({ impactLevel: 'high', scheduledAt: { $gte: new Date() }, telegramDeliveredAt: { $exists: false }, createdAt: { $gte: cutoff } }).sort({ scheduledAt: 1 }).limit(limit).lean() as Promise<RecordDocument[]>,
      this.operationalNotifications.find({ telegramDeliveredAt: { $exists: false }, occurredAt: { $gte: cutoff } }).sort({ occurredAt: 1 }).limit(limit).lean() as Promise<RecordDocument[]>
    ]);
    const items = [
      ...newsClusters.map((cluster) => ({ kind: 'news_cluster' as const, id: String(cluster._id), createdAt: serializeDate(cluster.lastSeenAt), payload: { title: cluster.title, titleFa: cluster.titleFa, summaryFa: cluster.summaryFa, reasonFa: cluster.reasonFa, sourceNames: cluster.sourceNames ?? [], sourceCount: numeric(cluster.sourceCount), affectedSymbols: cluster.affectedSymbols ?? [], expectedBias: cluster.expectedBias ?? {}, structuredSignals: cluster.structuredSignals ?? null, confidence: numeric(cluster.confidence), impactLevel: cluster.impactLevel, conflicting: cluster.conflicting === true, lastSeenAt: serializeDate(cluster.lastSeenAt) } })),
      ...signals.map((item) => ({ kind: 'signal' as const, id: String(item._id), createdAt: serializeDate(item.createdAt), payload: { signalId: item.signalId, symbol: item.symbol, timeframe: item.timeframe, direction: item.direction, confidence: numeric(item.confidence), finalScore: numeric(item.finalScore), riskStatus: item.riskStatus, riskBlockReasons: item.riskBlockReasons ?? [] } })),
      ...trades.map((item) => ({ kind: 'paper_trade' as const, id: String(item._id), createdAt: serializeDate(item.createdAt), payload: this.cleanTrade(item) })),
      ...riskEvents.map((item) => ({ kind: 'risk_event' as const, id: String(item._id), createdAt: serializeDate(item.createdAt), payload: { eventId: item.eventId, severity: item.severity, type: item.type, symbol: item.symbol, reason: item.reason, actionTaken: item.actionTaken } })),
      ...economicEvents.map((item) => ({ kind: 'economic_event' as const, id: String(item._id), createdAt: serializeDate(item.createdAt), payload: { eventName: item.eventName, country: item.country, currency: item.currency, scheduledAt: serializeDate(item.scheduledAt), forecast: item.forecast, previous: item.previous, impactLevel: item.impactLevel, source: item.source } })),
      ...operationalEvents.map((item) => ({ kind: 'operational_event' as const, id: String(item._id), createdAt: serializeDate(item.occurredAt), payload: { ...(item.payload ?? {}), source: item.source, stage: item.stage, runId: item.runId, occurredAt: serializeDate(item.occurredAt) } }))
    ].sort((left, right) => String(left.createdAt ?? '').localeCompare(String(right.createdAt ?? ''))).slice(0, limit);
    return { alertsPaused: false, items };
  }

  async markDelivered(kind: NotificationKind, id: string): Promise<Record<string, unknown>> {
    if (!Types.ObjectId.isValid(id)) return { updated: false, reason: 'INVALID_NOTIFICATION_ID' };
    const model = ({ news: this.news, news_cluster: this.newsClusters, signal: this.signals, paper_trade: this.trades, risk_event: this.riskEvents, economic_event: this.economicEvents, operational_event: this.operationalNotifications } as const)[kind];
    const result = await model.updateOne({ _id: new Types.ObjectId(id), telegramDeliveredAt: { $exists: false } }, { $set: { telegramDeliveredAt: new Date() } });
    return { updated: result.modifiedCount === 1 };
  }
}

@Controller('reports')
export class ReportsController {
  constructor(private readonly reports: ReportsService, private readonly config: ConfigService) {}
  private assertInternal(secret: string | undefined): void {
    const expected = this.config.getOrThrow<string>('API_INTERNAL_SECRET');
    const received = secret ?? '';
    if (received.length !== expected.length || !timingSafeEqual(Buffer.from(received), Buffer.from(expected))) throw new ForbiddenException('INTERNAL_SECRET_REQUIRED');
  }
  @Get('overview') overview(): Promise<Record<string, unknown>> { return this.reports.overview(); }
  @Get('paper') paper(): Promise<Record<string, unknown>> { return this.reports.paperSummary(); }
  @Get('demo-performance') demoPerformance(): Promise<Record<string, unknown>> { return this.reports.demoPerformanceSummary(); }
  @Get('decisions') decisions(@Query('limit') raw?: string): Promise<Record<string, unknown>> { return this.reports.decisionJournal(clamp(raw, 8, 30)); }
  @Get('decision-learning') decisionLearning(): Promise<Record<string, unknown>> { return this.reports.decisionLearning(); }
  @Get('signals') signals(@Query('limit') raw?: string): Promise<Record<string, unknown>> { return this.reports.latestSignals(clamp(raw, 10, 30)); }
  @Get('news') news(@Query('limit') raw?: string): Promise<Record<string, unknown>> { return this.reports.latestNews(clamp(raw, 10, 30)); }
  @Get('news-clusters') newsClusters(@Query('limit') raw?: string): Promise<Record<string, unknown>> { return this.reports.latestNewsClusters(clamp(raw, 10, 30)); }
  @Get('risk') risk(@Query('compact') compact?: string): Promise<Record<string, unknown>> {
    return this.reports.riskSummary(compact === 'true');
  }
  @Get('economic-events') economicEvents(@Query('limit') raw?: string): Promise<Record<string, unknown>> { return this.reports.upcomingEconomicEvents(clamp(raw, 10, 30)); }
  @Get('language-learning') languageLearning(@Query('limit') raw?: string): Promise<Record<string, unknown>> { return this.reports.languageLearningProgress(clamp(raw, 24, 60)); }
  @Get('alerts/status') alertsStatus(@Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.reports.alertsStatus(); }
  @Get('private-daily-pnl/pending') privateDailyPnlPending(@Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.reports.privateDailyPnlPending(); }
  @Post('private-daily-pnl/:reportId/delivered') privateDailyPnlDelivered(@Param('reportId') reportId: string, @Body() dto: PrivateDailyPnlDeliveryDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.reports.markPrivateDailyPnlDelivered(reportId, dto.messageId); }
  @Post('notifications/operational') recordOperational(@Body() dto: OperationalNotificationDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.reports.recordOperationalNotification(dto); }
  @Get('notifications/undelivered') undelivered(@Query('limit') raw?: string, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.reports.undeliveredNotifications(clamp(raw, 10, 20)); }
  @Post('notifications/:kind/:id/delivered') delivered(@Param('kind') kind: NotificationKind, @Param('id') id: string, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); if (!['news', 'news_cluster', 'signal', 'paper_trade', 'risk_event', 'economic_event', 'operational_event'].includes(kind)) throw new ForbiddenException('UNKNOWN_NOTIFICATION_KIND'); return this.reports.markDelivered(kind, id); }
  @Post('alerts/pause') pause(@Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.reports.setAlertsPaused(true); }
  @Post('alerts/resume') resume(@Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.reports.setAlertsPaused(false); }
}

@Module({ imports: [ModelsModule, RuntimeSettingsModule], controllers: [ReportsController], providers: [ReportsService], exports: [ReportsService] })
export class ReportsModule {}

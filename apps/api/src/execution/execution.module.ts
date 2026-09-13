import { Body, Controller, ForbiddenException, Get, Headers, Injectable, Module, Optional as NestOptional, Param, Post, Query } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { InjectModel } from '@nestjs/mongoose';
import { IsArray, IsBoolean, IsIn, IsInt, IsNumber, IsObject, IsOptional, IsString, Matches, Max, MaxLength, Min } from 'class-validator';
import { createHash, timingSafeEqual } from 'node:crypto';
import type { Model } from 'mongoose';
import { ModelsModule } from '../database/models.module';
import { DemoExperienceModule, DemoExperienceService, type DemoStrategy } from '../experiences/demo-experience.module';
import {
  DEMO_PROFIT_PROTECTION_POLICY_VERSION,
  buildExitMicrostructure,
  evaluateAdaptiveProfitProtection,
  updateBrokerExitMomentum,
  updateBrokerPositionLearning
} from './demo-position-learning';
import { labelExitPath } from './exit-path-labeling';
import {
  TRADE_CHANNEL_CONTRACT_VERSION,
  brokerExitReasonEvidence,
  brokerPositionClosedAt,
  brokerPositionOpenedAt,
  chooseTradeChartTimeframe,
  isClosedAtProvenance,
  isManagedTradeChannelStrategy,
  isTradeChannelExitReason,
  isTradeChannelSource,
  normalizeTradeChannelDelivery,
  normalizeTradeChannelExitReason,
  parseTradeChannelSources,
  realizedPnlHistoryAvailable,
  safeTradeChannelEventId,
  tradeChannelSignalDisclosure,
  tradeChannelGeometry,
  tradeChartWindow,
  type TradeChartTimeframe,
  type TradeChannelSource
} from './trade-channel-events';
import {
  buildTradeChannelEntryTechnicalAnalysis,
  persistedTradeChannelEntryTechnicalAnalysis,
  unavailableTradeChannelEntryTechnicalAnalysis,
  type TradeChannelTechnicalAnalysis
} from './trade-channel-technical';
import { parseBrokerMinimumDistanceLineage } from './broker-minimum-distance-lineage';
import { evaluateMomentumThesisExitShadow } from './momentum-thesis-exit-shadow';
import {
  buildAtomicBrokerClosePipeline,
  buildAtomicBrokerMarkPipeline
} from './broker-position-atomic-state';

type RecordDocument = Record<string, any>;
const finite = (value: unknown, fallback = 0): number => typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const positiveFinite = (value: unknown, fallback = 0): number => {
  const parsed = finite(value, fallback);
  return parsed > 0 ? parsed : fallback;
};
const nested = (value: unknown): Record<string, any> => value && typeof value === 'object' ? value as Record<string, any> : {};
const minuteBucket = (value: Date): Date =>
  new Date(Math.floor(value.getTime() / 60_000) * 60_000);
/**
 * Join/contract validation happens after the initial Mongo reads. Fetch a
 * bounded surplus so a few orphaned or malformed oldest rows cannot starve
 * valid later events, while retaining a strict memory/query ceiling.
 */
export const tradeChannelCandidateFetchLimit = (requestedLimit: number): number => {
  const normalized = Number.isFinite(requestedLimit) ? Math.trunc(requestedLimit) : 1;
  const limit = Math.max(1, Math.min(20, normalized));
  return Math.min(100, (limit * 4) + 8);
};
const configNumber = (
  config: ConfigService,
  key: string,
  fallback: number
): number => {
  const value = Number(config.get<unknown>(key) ?? fallback);
  return Number.isFinite(value) ? value : fallback;
};

class RecordExecutionDto {
  @IsString() signalId!: string;
  @IsString() symbol!: string;
  @IsIn(['buy', 'sell']) direction!: 'buy' | 'sell';
  @IsIn(['demo', 'live']) accountMode!: 'demo' | 'live';
  @IsIn(['blocked', 'rejected', 'filled']) status!: 'blocked' | 'rejected' | 'filled';
  @IsString() modelVersion!: string;
  @IsIn(['approved', 'deployed', 'evaluated', 'approved_for_research', 'trained_demo_candidate', 'rejected_exploration', 'rejected_learning_canary']) modelStatus!: 'approved' | 'deployed' | 'evaluated' | 'approved_for_research' | 'trained_demo_candidate' | 'rejected_exploration' | 'rejected_learning_canary';
  @IsOptional() @IsIn(['standard', 'fast_scalp', 'rl_demo', 'unified_candidate', 'unified_learning_canary']) strategy: 'standard' | 'fast_scalp' | 'rl_demo' | 'unified_candidate' | 'unified_learning_canary' = 'standard';
  @IsOptional() @IsString() @MaxLength(24) @Matches(/^[A-Z0-9._-]+$/) trainingSymbol?: string;
  @IsOptional() @IsString() @MaxLength(180) coordinatorBundleId?: string;
  @IsOptional() @IsObject() sourceModelVersions?: Record<string, string>;
  @IsOptional() @IsString() @Matches(/^[a-f0-9]{64}$/) sourceModelVersionsHash?: string;
  @IsOptional() @IsString() @MaxLength(256) @Matches(/^[A-Za-z0-9_.:+-]+$/) decisionKey?: string;
  @IsOptional() @IsString() @Matches(/^[a-f0-9]{64}$/) featureVectorHash?: string;
  @IsOptional() @IsString() @IsIn(['unified-market-v7']) stateVersion?: string;
  @IsOptional() @IsInt() @Min(1) @Max(512) featureCount?: number;
  @IsOptional() @IsString() @IsIn(['single-symbol-supervised-v1']) trainingScopeContract?: string;
  @IsOptional() @IsString() @IsIn(['explicit_tagged_experience_only']) experienceUse?: string;
  @IsOptional() @IsArray() @IsString({ each: true }) blockReasons?: string[];
  @IsOptional() @IsString() @Matches(/^exec_v1_[a-f0-9]{32}$/) executionId?: string;
  @IsOptional() @IsString() riskDecisionId?: string;
  @IsOptional() @IsString() riskPolicyVersion?: string;
  @IsOptional() @IsString() @Matches(/^[a-f0-9]{64}$/) riskAuthorizationHash?: string;
  @IsOptional() @IsString() @Matches(/^[a-f0-9]{64}$/) requestFingerprint?: string;
  @IsOptional() @IsObject() brokerMinimumDistanceLineage?: Record<string, unknown>;
  @IsObject() plan!: Record<string, unknown>;
  @IsOptional() @IsObject() response?: Record<string, unknown>;
}

class RecordCloseDto {
  @IsNumber() @Min(1) positionTicket!: number;
  @IsIn(['closed', 'rejected']) status!: 'closed' | 'rejected';
  @IsOptional() @IsString() reason?: string;
  @IsOptional() @IsObject() response?: Record<string, unknown>;
}

class RecordPositionMarkDto {
  @IsNumber() @Min(1) positionTicket!: number;
  @IsNumber() @Min(0) currentPrice!: number;
  /** Conservative, estimated net liquidation PnL after accrued/expected costs. */
  @IsNumber() unrealizedPnl!: number;
  @IsOptional() @IsNumber() @Min(0) brokerStopLoss?: number;
  @IsOptional() @IsNumber() grossUnrealizedPnl?: number;
  @IsOptional() @IsNumber() swapPnl?: number;
  @IsOptional() @IsNumber() entryTransactionCosts?: number;
  @IsOptional() @IsNumber() estimatedExitTransactionCosts?: number;
  @IsOptional() @IsBoolean() transactionCostEstimateComplete?: boolean;
  @IsOptional() @IsString() observedAt?: string;
}

class RecordTradeChannelDeliveryDto {
  @IsString() channelId!: string;
  @IsInt() @Min(1) messageId!: number;
  @IsOptional() @IsInt() @Min(1) threadId?: number;
}

@Injectable()
export class ExecutionService {
  private readonly viewerCandleCache = new Map<string, {
    expiresAt: number;
    candles: Record<string, unknown>[];
  }>();
  constructor(
    @InjectModel('Signal') private readonly signals: Model<RecordDocument>,
    @InjectModel('Order') private readonly orders: Model<RecordDocument>,
    @InjectModel('Position') private readonly positions: Model<RecordDocument>,
    @InjectModel('Trade') private readonly trades: Model<RecordDocument>,
    @InjectModel('RiskEvent') private readonly riskEvents: Model<RecordDocument>,
    @InjectModel('ExitLearningObservation')
    private readonly exitLearningObservations: Model<RecordDocument>,
    @InjectModel('MarketCandle')
    private readonly marketCandles: Model<RecordDocument>,
    private readonly demoExperiences: DemoExperienceService,
    private readonly config: ConfigService,
    @NestOptional() @InjectModel('UnifiedDecision')
    private readonly unifiedDecisions: Model<RecordDocument> | null = null,
    @NestOptional() @InjectModel('MarketTick')
    private readonly marketTicks: Model<RecordDocument> | null = null
  ) {}

  private async matureExitPath(
    positionId: string,
    tradeId: string,
    finalExitPrice: number,
    finalPnl: number,
    finalR: number,
    finalReason: string,
    closedAt: Date
  ): Promise<void> {
    const observations = await this.exitLearningObservations
      .find({ positionId, source: 'demo', maturity: 'pending' })
      .sort({ observedAt: 1 })
      .lean() as RecordDocument[];
    if (observations.length === 0) return;
    const labels = labelExitPath(
      observations.map((observation) => ({
        observationKey: String(observation.observationKey),
        observedAt: observation.observedAt,
        currentR: finite(
          observation.hypotheticalExitR,
          finite(observation.currentR)
        ),
        intervalHighR: finite(observation.intervalHighR, finite(observation.currentR)),
        intervalLowR: finite(observation.intervalLowR, finite(observation.currentR))
      })),
      finalR,
      {
        horizonBars: configNumber(
          this.config,
          'EXIT_POLICY_LABEL_HORIZON_BARS',
          5
        ),
        adverseMoveR: configNumber(
          this.config,
          'EXIT_POLICY_LABEL_ADVERSE_MOVE_R',
          .25
        ),
        recoveryMoveR: configNumber(
          this.config,
          'EXIT_POLICY_LABEL_RECOVERY_MOVE_R',
          .15
        ),
        advantageMarginR: configNumber(
          this.config,
          'EXIT_POLICY_LABEL_ADVANTAGE_MARGIN_R',
          .10
        ),
        maximumGapMs: configNumber(
          this.config,
          'EXIT_POLICY_LABEL_MAXIMUM_GAP_SECONDS',
          90
        ) * 1_000
      }
    );
    await this.exitLearningObservations.bulkWrite(
      labels.map((label) => ({
        updateOne: {
          filter: {
            observationKey: label.observationKey,
            positionId,
            source: 'demo',
            maturity: 'pending'
          },
          update: {
            $set: {
              tradeId,
              finalExitPrice,
              finalPnl,
              finalR,
              finalReason,
              exitAdvantageR: label.exitAdvantageR,
              continuationR: label.continuationR,
              downsideBarrierR: label.downsideBarrierR,
              upsideBarrierR: label.upsideBarrierR,
              labelHorizonBars: label.labelHorizonBars,
              firstPassageEvent: label.firstPassageEvent,
              labelContractVersion: label.labelContractVersion,
              label: label.label,
              maturity: label.maturity,
              exclusionReason: label.exclusionReason,
              labelAvailableAt: closedAt,
              maturedAt: closedAt
            }
          }
        }
      })),
      { ordered: false }
    );
  }

  async record(dto: RecordExecutionDto): Promise<Record<string, unknown>> {
    const signal = await this.signals.findOne({ signalId: dto.signalId }).lean() as RecordDocument | null;
    if (!signal) return { recorded: false, reason: 'SIGNAL_NOT_FOUND' };
    const plan = nested(dto.plan);
    const response = nested(dto.response);
    const mt5Response = nested(response.mt5_response ?? response.mt5Response);
    const mt5Request = nested(mt5Response.request);
    const orderId = `mt5_order_${dto.signalId}`;
    const blockReasons = [...new Set(dto.blockReasons ?? response.block_reasons as string[] ?? [])];
    const brokerOrderTicket = finite(mt5Response.order);
    const brokerDealTicket = finite(mt5Response.deal);
    const positionSnapshot = nested(mt5Response.position_snapshot);
    const responseAuditLineage = nested(response.audit_lineage);
    const signalAuditLineage = nested(signal.auditLineage);
    if (dto.strategy === 'unified_learning_canary') {
      const exactLineage = dto.accountMode === 'demo'
        && dto.modelStatus === 'rejected_learning_canary'
        && dto.trainingSymbol === dto.symbol
        && dto.coordinatorBundleId === dto.modelVersion
        && dto.decisionKey === signal.decisionKey
        && dto.trainingSymbol === signalAuditLineage.trainingSymbol
        && dto.coordinatorBundleId === signalAuditLineage.coordinatorBundleId
        && dto.sourceModelVersionsHash === signalAuditLineage.sourceModelVersionsHash
        && dto.featureVectorHash === signalAuditLineage.featureVectorHash
        && dto.stateVersion === 'unified-market-v7'
        && dto.featureCount === 242
        && dto.trainingScopeContract === 'single-symbol-supervised-v1'
        && dto.experienceUse === 'explicit_tagged_experience_only'
        && signalAuditLineage.explorationOnly === true
        && signalAuditLineage.modelPromotionEligible === false;
      if (!exactLineage) return { recorded: false, reason: 'UNIFIED_LEARNING_CANARY_LINEAGE_MISMATCH' };
    }
    const baseAuditLineage: Record<string, unknown> = {
      ...signalAuditLineage,
      decisionKey: signal.decisionKey ?? signalAuditLineage.decisionKey,
      executionId: dto.executionId,
      riskDecisionId: dto.riskDecisionId,
      riskPolicyVersion: dto.riskPolicyVersion,
      riskAuthorizationHash: dto.riskAuthorizationHash,
      requestFingerprint: dto.requestFingerprint,
      brokerAuditHead: responseAuditLineage.audit_head,
      brokerAuditChainValid: responseAuditLineage.chain_valid
      ,trainingSymbol: dto.trainingSymbol
      ,coordinatorBundleId: dto.coordinatorBundleId
      ,sourceModelVersions: dto.sourceModelVersions
      ,sourceModelVersionsHash: dto.sourceModelVersionsHash
      ,featureVectorHash: dto.featureVectorHash
      ,stateVersion: dto.stateVersion
      ,featureCount: dto.featureCount
      ,trainingScopeContract: dto.trainingScopeContract
      ,experienceUse: dto.experienceUse
      ,modelVersionSemantics: dto.strategy === 'unified_learning_canary' ? 'coordinator_bundle_alias' : signalAuditLineage.modelVersionSemantics
      ,explorationOnly: dto.strategy === 'unified_learning_canary' ? true : signalAuditLineage.explorationOnly
      ,modelPromotionEligible: dto.strategy === 'unified_learning_canary' ? false : signalAuditLineage.modelPromotionEligible
      ,approvedPerformanceEligible: dto.strategy === 'unified_learning_canary' ? false : signalAuditLineage.approvedPerformanceEligible
    };
    delete baseAuditLineage.brokerMinimumDistanceLineage;
    const entryPrice = positiveFinite(
      positionSnapshot.price_open,
      positiveFinite(mt5Response.price, finite(plan.entry_price))
    );
    const lot = finite(mt5Response.volume, finite(plan.lot));
    const stopLoss = positiveFinite(
      positionSnapshot.sl,
      positiveFinite(mt5Request.sl, finite(plan.stop_loss))
    );
    const takeProfit = positiveFinite(
      positionSnapshot.tp,
      positiveFinite(mt5Request.tp, finite(plan.take_profit))
    );
    const spreadPoints = finite(plan.spread_points);
    const riskBudget = finite(plan.risk_budget);
    const estimatedStopRisk = finite(plan.estimated_stop_risk);
    const effectiveRiskReward = finite(plan.effective_risk_reward);
    const brokerSymbol = String(plan.broker_symbol ?? mt5Request.symbol ?? dto.symbol);
    const brokerPositionTicket = finite(positionSnapshot.ticket, finite(mt5Response.position_ticket, brokerOrderTicket || brokerDealTicket));
    const brokerOpenedAt = brokerPositionOpenedAt({ mt5Response });
    const brokerLineageConstraints = {
      brokerSymbol,
      notAfter: brokerOpenedAt ?? new Date()
    };
    let authoritativeBrokerMinimumDistanceLineage =
      parseBrokerMinimumDistanceLineage(
        signalAuditLineage.brokerMinimumDistanceLineage,
        brokerLineageConstraints
      );
    const incomingBrokerMinimumDistanceLineage =
      parseBrokerMinimumDistanceLineage(
        dto.brokerMinimumDistanceLineage,
        brokerLineageConstraints
      );
    // Signal becomes the immutable root only for a broker-filled plan. A
    // blocked/rejected attempt may be retried with a new symbol-info vintage,
    // so its observation remains a per-Order diagnostic and is never frozen
    // onto Signal/Position/Trade.
    const signalBrokerLineageFieldExists = Object.prototype.hasOwnProperty.call(
      signalAuditLineage,
      'brokerMinimumDistanceLineage'
    );
    const filledPlanLineageEligible = dto.status === 'filled'
      && brokerOpenedAt !== null;
    if (
      filledPlanLineageEligible
      && !signalBrokerLineageFieldExists
      && incomingBrokerMinimumDistanceLineage
    ) {
      const casWinner = await this.signals.findOneAndUpdate(
        {
          signalId: dto.signalId,
          'auditLineage.brokerMinimumDistanceLineage': { $exists: false }
        },
        {
          $set: {
            'auditLineage.brokerMinimumDistanceLineage':
              incomingBrokerMinimumDistanceLineage
          }
        },
        { new: true, projection: { auditLineage: 1 } }
      ).lean() as RecordDocument | null;
      // A concurrent first writer may have won the CAS. Re-read its exact
      // value and use that authoritative vintage downstream; the losing
      // caller must never persist its local incoming lineage to Position.
      const authoritativeSignal = casWinner ?? await this.signals.findOne(
        { signalId: dto.signalId }
      ).lean() as RecordDocument | null;
      authoritativeBrokerMinimumDistanceLineage =
        parseBrokerMinimumDistanceLineage(
          nested(authoritativeSignal?.auditLineage)
            .brokerMinimumDistanceLineage,
          brokerLineageConstraints
        );
    }
    const downstreamBrokerMinimumDistanceLineage = filledPlanLineageEligible
      ? authoritativeBrokerMinimumDistanceLineage
      : null;
    const orderBrokerMinimumDistanceLineage = filledPlanLineageEligible
      ? authoritativeBrokerMinimumDistanceLineage
      : incomingBrokerMinimumDistanceLineage;
    const auditLineage = {
      ...baseAuditLineage,
      ...(downstreamBrokerMinimumDistanceLineage
        ? { brokerMinimumDistanceLineage: downstreamBrokerMinimumDistanceLineage }
        : {})
    };
    const orderAuditLineage = {
      ...baseAuditLineage,
      ...(orderBrokerMinimumDistanceLineage
        ? { brokerMinimumDistanceLineage: orderBrokerMinimumDistanceLineage }
        : {})
    };
    const publicationGeometry = tradeChannelGeometry(
      dto.direction,
      entryPrice,
      stopLoss,
      takeProfit
    );
    const tradeChannelPublicationEligible = dto.status === 'filled'
      && isTradeChannelSource(dto.accountMode)
      && isManagedTradeChannelStrategy(dto.strategy)
      && publicationGeometry !== null
      && lot > 0
      && Number.isInteger(brokerPositionTicket)
      && brokerPositionTicket > 0
      && brokerOpenedAt !== null
      && safeTradeChannelEventId(dto.executionId) !== null;
    const existing = await this.orders.findOne({ orderId }).lean() as RecordDocument | null;
    if (dto.executionId) {
      const executionOwner = await this.orders.findOne({ executionId: dto.executionId }).lean() as RecordDocument | null;
      if (executionOwner && executionOwner.orderId !== orderId) {
        return { recorded: false, reason: 'EXECUTION_ID_ALREADY_BOUND', orderId: executionOwner.orderId };
      }
    }
    if (
      existing?.requestFingerprint
      && dto.requestFingerprint
      && existing.requestFingerprint !== dto.requestFingerprint
    ) {
      return { recorded: false, reason: 'EXECUTION_REQUEST_FINGERPRINT_CONFLICT', orderId };
    }
    if (existing?.status === 'filled' && dto.status !== 'filled') {
      return { recorded: true, idempotent: true, orderId, status: 'filled' };
    }
    await this.orders.updateOne(
      { orderId },
      {
        $set: {
          orderId,
          executionId: dto.executionId,
          signalId: dto.signalId,
          symbol: dto.symbol,
          brokerSymbol,
          strategy: dto.strategy,
          direction: dto.direction,
          lot,
          entryPrice,
          stopLoss,
          takeProfit,
          spreadPoints,
          riskBudget,
          estimatedStopRisk,
          effectiveRiskReward,
          status: dto.status,
          source: dto.accountMode,
          brokerOrderTicket,
          brokerDealTicket,
          modelVersion: dto.modelVersion,
          modelStatus: dto.modelStatus,
          blockReasons,
          riskDecisionId: dto.riskDecisionId,
          riskPolicyVersion: dto.riskPolicyVersion,
          riskAuthorizationHash: dto.riskAuthorizationHash,
          requestFingerprint: dto.requestFingerprint,
          reconciliationStatus: response.reconciliation_status,
          idempotentReplay: response.idempotent_replay === true,
          auditLineage: orderAuditLineage,
          mt5Request,
          mt5Response,
          isDemo: dto.accountMode === 'demo'
        }
      },
      { upsert: true }
    );
    if (dto.status === 'filled') {
      const positionId = `mt5_pos_${brokerPositionTicket || dto.signalId}`;
      const entryTechnicalAnalysis = tradeChannelPublicationEligible
        && brokerOpenedAt
        && publicationGeometry
        ? await this.computeTradeChannelEntryTechnical(
            dto.symbol,
            publicationGeometry.direction,
            publicationGeometry.entryPrice,
            brokerOpenedAt,
            auditLineage
          )
        : null;
      await this.positions.updateOne(
        { signalId: dto.signalId, source: dto.accountMode },
        {
          // Reconciliation and HTTP retries can legitimately replay a filled
          // execution.  Only immutable broker lineage is refreshed; all
          // path-dependent learning state is initialized exactly once.
          $set: {
            orderId,
            executionId: dto.executionId,
            brokerSymbol,
            brokerPositionTicket,
            auditLineage
          },
          $setOnInsert: {
            positionId,
            signalId: dto.signalId,
            symbol: dto.symbol,
            strategy: dto.strategy,
            direction: dto.direction,
            lot,
            entryPrice,
            stopLoss,
            initialStopLoss: stopLoss,
            brokerStopLoss: stopLoss,
            takeProfit,
            openedAt: brokerOpenedAt ?? new Date(),
            status: 'open',
            pnl: 0,
            unrealizedPnl: 0,
            lastPrice: entryPrice,
            initialRisk: estimatedStopRisk,
            currentR: 0,
            maxFavorableR: 0,
            maxAdverseR: 0,
            peakUnrealizedPnl: 0,
            troughUnrealizedPnl: 0,
            givebackR: 0,
            barsHeld: 0,
            consecutiveWeakBars: 0,
            momentumEwmaR: 0,
            lastExitRecommendation: 'hold',
            exitPolicyVersion: DEMO_PROFIT_PROTECTION_POLICY_VERSION,
            lastBrokerMarkAt: new Date(),
            source: dto.accountMode,
            tradeChannelPublicationEligible,
            ...(tradeChannelPublicationEligible
              ? { tradeChannelPublicationVersion: TRADE_CHANNEL_CONTRACT_VERSION }
              : {}),
            ...(entryTechnicalAnalysis
              ? { tradeChannelEntryTechnicalAnalysis: entryTechnicalAnalysis }
              : {}),
            modelVersions: { [dto.strategy === 'fast_scalp' ? 'fastScalp' : dto.strategy === 'rl_demo' ? 'rlPolicy' : dto.strategy === 'unified_candidate' ? 'unifiedBundle' : dto.strategy === 'unified_learning_canary' ? 'unifiedLearningCanaryBundle' : 'technicalDirection']: dto.modelVersion },
            grossUnrealizedPnl: 0,
            swapPnl: 0,
            entryTransactionCosts: 0,
            estimatedExitTransactionCosts: 0
          }
        },
        { upsert: true }
      );
      await this.signals.updateOne({ signalId: dto.signalId }, { $set: { riskStatus: 'allowed', riskBlockReasons: [] } });
    } else {
      await this.signals.updateOne({ signalId: dto.signalId }, { $set: { riskStatus: 'blocked', riskBlockReasons: blockReasons } });
      await this.riskEvents.updateOne(
        { eventId: `risk_exec_${dto.signalId}` },
        {
          $set: {
            eventId: `risk_exec_${dto.signalId}`,
            timestamp: new Date(),
            symbol: dto.symbol,
            severity: 'warning',
            type: 'broker_execution_blocked',
            reason: blockReasons.join(',') || dto.status,
            relatedSignalId: dto.signalId,
            relatedOrderId: orderId,
            executionId: dto.executionId,
            riskDecisionId: dto.riskDecisionId,
            riskPolicyVersion: dto.riskPolicyVersion,
            auditLineage: orderAuditLineage,
            actionTaken: 'blocked'
          }
        },
        { upsert: true }
      );
    }
    if (dto.accountMode === 'demo' && (dto.strategy === 'fast_scalp' || dto.strategy === 'rl_demo' || dto.strategy === 'unified_candidate' || dto.strategy === 'unified_learning_canary')) {
      const signalAt = new Date(signal.timestamp ?? Date.now());
      await this.demoExperiences.markExecution({
        signalId: dto.signalId,
        decisionKey: typeof signal.decisionKey === 'string' ? signal.decisionKey : undefined,
        strategy: dto.strategy as DemoStrategy,
        modelVersion: dto.modelVersion,
        symbol: dto.symbol,
        timeframe: String(signal.timeframe ?? (dto.strategy === 'rl_demo' ? 'M15' : 'M1')),
        timestamp: Number.isNaN(signalAt.getTime()) ? new Date() : signalAt,
        direction: dto.direction,
        confidence: finite(signal.confidence),
        status: dto.status,
        orderId,
        entryPrice,
        lot,
        stopLoss,
        takeProfit,
        blockReasons
      });
    }
    return { recorded: true, orderId, status: dto.status };
  }

  async recordMark(dto: RecordPositionMarkDto): Promise<Record<string, unknown>> {
    const position = await this.positions.findOne({
      brokerPositionTicket: dto.positionTicket,
      status: 'open',
      source: 'demo'
    }).lean() as RecordDocument | null;
    if (!position) {
      return { recorded: false, reason: 'OPEN_DEMO_POSITION_NOT_FOUND' };
    }
    const observedAtRaw = dto.observedAt ? new Date(dto.observedAt) : new Date();
    const observedAt = Number.isNaN(observedAtRaw.getTime())
      ? new Date()
      : observedAtRaw;
    const learning = updateBrokerPositionLearning(
      position,
      dto.unrealizedPnl
    );
    const observedMinute = minuteBucket(observedAt);
    const previousObservationAt = position.lastExitObservationAt
      ? new Date(position.lastExitObservationAt)
      : null;
    const newObservation = !previousObservationAt
      || Number.isNaN(previousObservationAt.getTime())
      || observedMinute.getTime() > minuteBucket(previousObservationAt).getTime();
    const currentUnifiedState = newObservation && this.unifiedDecisions
      ? await this.unifiedDecisions.findOne({
          symbol: position.symbol,
          timestamp: { $lte: observedAt },
          availableTime: { $lte: observedAt },
          processingTime: { $lte: observedAt },
          stateVersion: 'unified-market-v7'
        }).sort({ timestamp: -1 }).select({
          timestamp: 1,
          stateVersion: 1,
          featureSetVersion: 1,
          featureNames: 1,
          features: 1,
          featureVectorHash: 1,
          attribution: 1
        }).lean() as RecordDocument | null
      : null;
    const currentFeatureNames = Array.isArray(currentUnifiedState?.featureNames)
      ? currentUnifiedState.featureNames
      : [];
    const currentFeatures = Array.isArray(currentUnifiedState?.features)
      ? currentUnifiedState.features
      : [];
    const currentStateAgeSeconds = currentUnifiedState?.timestamp
      ? Math.max(0, (observedAt.getTime() - new Date(currentUnifiedState.timestamp).getTime()) / 1_000)
      : null;
    const currentFeatureVectorHash = currentFeatureNames.length === 242
      && currentFeatures.length === 242
      ? createHash('sha256')
        .update(JSON.stringify([currentFeatureNames, currentFeatures]))
        .digest('hex')
      : null;
    const currentAttribution = nested(currentUnifiedState?.attribution);
    const currentAttributionFactors = nested(currentAttribution.factors);
    const currentAttributionDirection = currentAttribution.direction === 'buy'
      || currentAttribution.direction === 'sell'
      ? currentAttribution.direction
      : null;
    const currentAttributionAvailable = currentAttribution.schemaVersion
        === 'trade-factor-snapshot-v4'
      && currentAttributionDirection !== null
      && Number.isFinite(Number(currentAttributionFactors.trendSupport))
      && Number.isFinite(Number(currentAttributionFactors.momentumSupport));
    const currentStateAvailable = currentFeatureNames.length === 242
      && currentFeatures.length === 242
      && currentFeatures.every((value: unknown) => typeof value === 'number' && Number.isFinite(value))
      && typeof currentUnifiedState?.featureVectorHash === 'string'
      && /^[a-f0-9]{64}$/.test(currentUnifiedState.featureVectorHash)
      && currentUnifiedState.featureVectorHash === currentFeatureVectorHash
      && currentUnifiedState?.stateVersion === 'unified-market-v7'
      && currentUnifiedState?.featureSetVersion === 'unified-market-v7'
      && currentAttributionAvailable
      && currentStateAgeSeconds !== null
      && currentStateAgeSeconds <= 120;
    const tickWindowStart = new Date(observedAt.getTime() - 60_000);
    const tickRows = newObservation && this.marketTicks
      ? await this.marketTicks.find({
          symbol: position.symbol,
          eventTime: { $gt: tickWindowStart, $lte: observedAt },
          availableTime: { $lte: observedAt },
          processingTime: { $lte: observedAt }
        }).sort({ eventTime: 1 }).limit(2_000).select({
          eventTime: 1, bid: 1, ask: 1, spreadPrice: 1
        }).lean() as RecordDocument[]
      : [];
    const tickMids = tickRows.flatMap((row) => {
      const bid = finite(row.bid, Number.NaN);
      const ask = finite(row.ask, Number.NaN);
      return Number.isFinite(bid) && Number.isFinite(ask) && bid > 0 && ask >= bid
        ? [(bid + ask) / 2]
        : [];
    });
    const tickMoves = tickMids.slice(1).map((mid, index) => mid - tickMids[index]);
    const nonZeroTickMoves = tickMoves.filter((move) => Math.abs(move) > Number.EPSILON);
    const tickSpreads = tickRows.flatMap((row) => {
      const spread = finite(row.spreadPrice, Number.NaN);
      return Number.isFinite(spread) && spread >= 0 ? [spread] : [];
    });
    const tickDynamicsAvailable = tickMids.length >= 2;
    const tickMeanMove = tickMoves.length
      ? tickMoves.reduce((sum, move) => sum + move, 0) / tickMoves.length
      : 0;
    const tickSignedMoveImbalance = nonZeroTickMoves.length
      ? nonZeroTickMoves.reduce((sum, move) => sum + Math.sign(move), 0)
        / nonZeroTickMoves.length
      : 0;
    const tickMidReturn = tickDynamicsAvailable
      ? (tickMids.at(-1)! / tickMids[0]) - 1
      : 0;
    const weakMoveThresholdR = Math.max(
      .005,
      configNumber(this.config, 'DEMO_PROFIT_PROTECTION_WEAK_MOVE_R', .03)
    );
    const momentum = updateBrokerExitMomentum({
      currentR: learning.currentR,
      // This anchor changes only with the once-per-minute learning row.
      // position.currentR changes on every broker mark and is not a candle
      // momentum anchor.
      lastObservedR: position.lastExitObservedR ?? position.currentR,
      consecutiveWeakBars: position.consecutiveWeakBars,
      momentumEwmaR: position.momentumEwmaR,
      weakMoveThresholdR,
      newObservation
    });
    const {
      directionalDeltaR,
      consecutiveWeakBars,
      momentumEwmaR
    } = momentum;
    const barsHeld = newObservation
      ? Math.max(0, Math.trunc(finite(position.barsHeld))) + 1
      : Math.max(0, Math.trunc(finite(position.barsHeld)));
    const intervalHighR = Math.max(
      learning.currentR,
      finite(position.exitIntervalHighR, learning.currentR)
    );
    const intervalLowR = Math.min(
      learning.currentR,
      finite(position.exitIntervalLowR, learning.currentR)
    );
    const initialStopLoss = finite(
      position.initialStopLoss,
      finite(position.stopLoss)
    );
    const storedBrokerStopLoss = positiveFinite(
      position.brokerStopLoss,
      positiveFinite(position.stopLoss, initialStopLoss)
    );
    // MT5 reports 0 when no broker SL is attached.  A transient zero must not
    // erase the last known protection floor or the original stop geometry.
    const brokerStopLoss = positiveFinite(
      dto.brokerStopLoss,
      storedBrokerStopLoss
    );
    const side = position.direction === 'sell' ? -1 : 1;
    const originalRiskDistance = Math.abs(
      finite(position.entryPrice) - initialStopLoss
    );
    const priceCurrentR = originalRiskDistance > Number.EPSILON
      ? side * (finite(dto.currentPrice) - finite(position.entryPrice))
        / originalRiskDistance
      : 0;
    const targetR = originalRiskDistance > Number.EPSILON
      ? side * (finite(position.takeProfit) - finite(position.entryPrice))
        / originalRiskDistance
      : 0;
    let microstructure = buildExitMicrostructure(
      [],
      position.direction === 'sell' ? 'sell' : 'buy',
      originalRiskDistance
    );
    if (newObservation && originalRiskDistance > Number.EPSILON) {
      const closedCandles = await this.marketCandles.find({
        symbol: position.symbol,
        timeframe: 'M1',
        isClosed: true,
        availableTime: { $lte: observedAt },
        timestamp: { $lt: observedMinute }
      }).sort({ timestamp: -1 }).limit(21).lean() as RecordDocument[];
      microstructure = buildExitMicrostructure(
        closedCandles.reverse().map((candle) => ({
          open: candle.open,
          high: candle.high,
          low: candle.low,
          close: candle.close,
          tickVolume: candle.tickVolume
        })),
        position.direction === 'sell' ? 'sell' : 'buy',
        originalRiskDistance
      );
    }
    const grossUnrealizedPnl = finite(
      dto.grossUnrealizedPnl,
      finite(dto.unrealizedPnl)
    );
    const swapPnl = finite(dto.swapPnl, finite(position.swapPnl));
    const entryTransactionCosts = finite(
      dto.entryTransactionCosts,
      finite(position.entryTransactionCosts)
    );
    const estimatedExitTransactionCosts = finite(
      dto.estimatedExitTransactionCosts,
      finite(position.estimatedExitTransactionCosts)
    );
    const transactionCostEstimateComplete =
      dto.transactionCostEstimateComplete === true
      || position.transactionCostEstimateComplete === true;
    const initialRiskCurrency = Math.abs(
      finite(position.initialRisk, finite(position.estimatedStopRisk))
    );
    const executionCostR = initialRiskCurrency > Number.EPSILON
      ? Math.max(
        0,
        -(entryTransactionCosts
          + estimatedExitTransactionCosts
          + Math.min(0, swapPnl)) / initialRiskCurrency
      )
      : 0;
    const managedDemoStrategy = ['fast_scalp', 'rl_demo', 'unified_candidate', 'unified_learning_canary']
      .includes(String(position.strategy));
    const protection = evaluateAdaptiveProfitProtection(
      {
        direction: position.direction,
        entryPrice: position.entryPrice,
        currentPrice: dto.currentPrice,
        initialStopLoss,
        currentStopLoss: brokerStopLoss,
        currentR: learning.currentR,
        maxFavorableR: learning.maxFavorableR,
        givebackR: learning.givebackR,
        weakBars: consecutiveWeakBars,
        executionCostR,
        transactionCostEstimateComplete,
        microstructureWeaknessScore: microstructure.weaknessScore,
        liquiditySweepAgainstPosition:
          microstructure.liquiditySweepAgainstPosition,
        volumeMomentumDivergence: microstructure.volumeMomentumDivergence,
        microstructureFeatureQuality: microstructure.featureQuality
      },
      {
        enabled: managedDemoStrategy
          && this.config.get<boolean>('DEMO_PROFIT_PROTECTION_ENABLED') !== false,
        activationR: configNumber(
          this.config,
          'DEMO_PROFIT_PROTECTION_ACTIVATION_R',
          .75
        ),
        fullActivationR: configNumber(
          this.config,
          'DEMO_PROFIT_PROTECTION_FULL_ACTIVATION_R',
          1
        ),
        breakevenBufferR: configNumber(
          this.config,
          'DEMO_PROFIT_PROTECTION_BREAKEVEN_BUFFER_R',
          .05
        ),
        minimumTrailGivebackR: configNumber(
          this.config,
          'DEMO_PROFIT_PROTECTION_MIN_TRAIL_GIVEBACK_R',
          .45
        ),
        trailGivebackFraction: configNumber(
          this.config,
          'DEMO_PROFIT_PROTECTION_TRAIL_GIVEBACK_FRACTION',
          .35
        ),
        marketExitGivebackR: configNumber(
          this.config,
          'DEMO_PROFIT_PROTECTION_MARKET_EXIT_GIVEBACK_R',
          .55
        ),
        minimumMarketExitProfitR: configNumber(
          this.config,
          'DEMO_PROFIT_PROTECTION_MIN_EXIT_PROFIT_R',
          .10
        ),
        minimumWeakBars: configNumber(
          this.config,
          'DEMO_PROFIT_PROTECTION_MINIMUM_WEAK_BARS',
          2
        ),
        minimumStopImprovementR: configNumber(
          this.config,
          'DEMO_PROFIT_PROTECTION_MIN_STOP_IMPROVEMENT_R',
          .05
        ),
        earlyWarningActivationR: configNumber(
          this.config,
          'DEMO_PROFIT_PROTECTION_EARLY_WARNING_R',
          .50
        ),
        earlyCriticalGivebackR: configNumber(
          this.config,
          'DEMO_PROFIT_PROTECTION_EARLY_CRITICAL_GIVEBACK_R',
          .30
        )
      }
    );
    const recommendation = protection.action === 'close_profit'
      ? 'protect_profit_exit'
      : protection.action === 'tighten_stop'
        ? 'protect_breakeven'
        : 'hold';
    const factorSnapshot = nested(position.auditLineage?.factorSnapshot);
    const factors = nested(factorSnapshot.factors);
    const contract = nested(factorSnapshot.contract);
    const currentAttributionOrientation = currentAttributionDirection === null
      ? 0
      : currentAttributionDirection === position.direction ? 1 : -1;
    // These are genuine current v7 factor-attribution values, re-oriented to
    // the open position.  Path/momentum proxies remain separate inputs and are
    // never relabelled as current Unified-state factors.
    const currentTrendSupport = currentStateAvailable
      ? currentAttributionOrientation * finite(currentAttributionFactors.trendSupport)
      : 0;
    const currentMomentumSupport = currentStateAvailable
      ? currentAttributionOrientation * finite(currentAttributionFactors.momentumSupport)
      : 0;
    const entryFactorSnapshotValid = factorSnapshot.schemaVersion
        === 'trade-factor-snapshot-v4'
      && factorSnapshot.direction === position.direction
      && Number.isFinite(Number(factors.trendSupport))
      && Number.isFinite(Number(factors.momentumSupport));
    const marketFeatureQuality = Math.min(
      1,
      (.80 * microstructure.featureQuality)
        + (transactionCostEstimateComplete ? .20 : 0)
    );
    const momentumThesisExitShadow = newObservation && managedDemoStrategy
      ? evaluateMomentumThesisExitShadow({
          direction: position.direction === 'sell' ? 'sell' : 'buy',
          currentR: learning.currentR,
          maxFavorableR: learning.maxFavorableR,
          givebackR: learning.givebackR,
          currentStopR: protection.currentStopR,
          executionCostR,
          transactionCostEstimateComplete,
          consecutiveWeakBars,
          momentumEwmaR,
          momentumAccelerationR: microstructure.momentumAccelerationR,
          directionalCloseDeltaR: microstructure.featureQuality > 0
            ? microstructure.directionalCloseDeltaR
            : directionalDeltaR,
          directionalCloseLocation: microstructure.directionalCloseLocation,
          directionalVolumeImpulse: microstructure.directionalVolumeImpulse,
          liquiditySweepAgainstPosition:
            microstructure.liquiditySweepAgainstPosition,
          liquiditySweepWithPosition:
            microstructure.liquiditySweepWithPosition,
          volumeMomentumDivergence: microstructure.volumeMomentumDivergence,
          microstructureWeaknessScore: microstructure.weaknessScore,
          marketFeatureQuality,
          entryTrendSupport: entryFactorSnapshotValid ? finite(factors.trendSupport) : 0,
          entryMomentumSupport: entryFactorSnapshotValid ? finite(factors.momentumSupport) : 0,
          currentTrendSupport,
          currentMomentumSupport,
          currentStateAvailable,
          currentStateAgeSeconds,
          tickDynamicsAvailable,
          tickSignedMoveImbalance,
          tickMidReturn
        }, {
          mode: 'prospective_at_observation',
          observedAt
        })
      : null;
    const latestPositionFields: Record<string, unknown> = {
      unrealizedPnl: finite(dto.unrealizedPnl),
      pnl: finite(dto.unrealizedPnl),
      grossUnrealizedPnl,
      swapPnl,
      entryTransactionCosts,
      estimatedExitTransactionCosts,
      transactionCostEstimateComplete,
      lastPrice: finite(dto.currentPrice),
      initialStopLoss,
      brokerStopLoss,
      stopLoss: brokerStopLoss,
      consecutiveWeakBars,
      momentumEwmaR,
      lastExitRecommendation: recommendation,
      lastExitRecommendationAt: observedAt,
      exitPolicyVersion: protection.policyVersion
    };
    const newMinuteFields = momentumThesisExitShadow
      ? {
          lastMomentumThesisExitShadow: momentumThesisExitShadow,
          lastMomentumThesisExitShadowAt: observedMinute
        }
      : {};
    const markedPositionDocument = await this.positions.findOneAndUpdate(
      { positionId: position.positionId, status: 'open', source: 'demo' },
      buildAtomicBrokerMarkPipeline({
        observedAt,
        observedMinute,
        currentR: learning.currentR,
        unrealizedPnl: finite(dto.unrealizedPnl),
        latestFields: latestPositionFields,
        newMinuteFields
      }),
      { new: true }
    );
    if (!markedPositionDocument) {
      return { recorded: false, reason: 'OPEN_DEMO_POSITION_NOT_FOUND' };
    }
    const markedPosition = typeof (markedPositionDocument as RecordDocument).toObject === 'function'
      ? (markedPositionDocument as RecordDocument).toObject()
      : markedPositionDocument as RecordDocument;
    const persistedBarsHeld = Math.max(
      0,
      Math.trunc(finite(markedPosition.barsHeld, barsHeld))
    );
    const persistedMaxFavorableR = finite(
      markedPosition.maxFavorableR,
      learning.maxFavorableR
    );
    const persistedMaxAdverseR = finite(
      markedPosition.maxAdverseR,
      learning.maxAdverseR
    );
    const persistedGivebackR = finite(markedPosition.givebackR, learning.givebackR);
    if (newObservation && managedDemoStrategy) {
      const observationKey = `demo:${position.positionId}:${observedMinute.toISOString()}`;
      await this.exitLearningObservations.updateOne(
        { observationKey },
        {
          $setOnInsert: {
            observationKey,
            positionId: position.positionId,
            source: 'demo',
            symbol: position.symbol,
            strategy: position.strategy,
            direction: position.direction,
            openedAt: position.openedAt,
            observedAt,
            observationBucket: observedMinute,
            barIndex: persistedBarsHeld,
            policyVersion: protection.policyVersion,
            stateVersion: contract.stateVersion ?? 'broker-demo-state-v2',
            executableClose: finite(dto.currentPrice),
            hypotheticalExitPrice: finite(dto.currentPrice),
            currentPnl: finite(dto.unrealizedPnl),
            grossUnrealizedPnl,
            swapPnl,
            entryTransactionCosts,
            estimatedExitTransactionCosts,
            transactionCostEstimateComplete,
            currentR: learning.currentR,
            maxFavorableR: persistedMaxFavorableR,
            maxAdverseR: persistedMaxAdverseR,
            givebackR: persistedGivebackR,
            intervalHighR,
            intervalLowR,
            currentStopR: protection.currentStopR,
            distanceToStopR: Math.max(0, priceCurrentR - protection.currentStopR),
            distanceToTargetR: Math.max(0, targetR - priceCurrentR),
            executionCostR,
            directionalBodyR: microstructure.directionalBodyR,
            directionalCloseDeltaR: microstructure.featureQuality > 0
              ? microstructure.directionalCloseDeltaR
              : directionalDeltaR,
            rangeR: microstructure.rangeR,
            spreadPoints: 0,
            spreadCostR: 0,
            weakBars: consecutiveWeakBars,
            momentumEwmaR,
            momentumAccelerationR: microstructure.momentumAccelerationR,
            directionalCloseLocation:
              microstructure.directionalCloseLocation,
            volumeZscore: microstructure.volumeZscore,
            volumeAcceleration: microstructure.volumeAcceleration,
            rangeAcceleration: microstructure.rangeAcceleration,
            directionalVolumeImpulse:
              microstructure.directionalVolumeImpulse,
            liquiditySweepAgainstPosition:
              microstructure.liquiditySweepAgainstPosition,
            liquiditySweepWithPosition:
              microstructure.liquiditySweepWithPosition,
            volumeMomentumDivergence:
              microstructure.volumeMomentumDivergence,
            microstructureWeaknessScore: microstructure.weaknessScore,
            entryTrendSupport: finite(factors.trendSupport),
            entryMomentumSupport: finite(factors.momentumSupport),
            entryNewsSupport: finite(factors.newsSupport),
            entryHorizonAgreement: finite(factors.horizonAgreement),
            // No fresh news/indicator snapshot is fetched on every broker
            // tick.  Do not copy entry factors and label them "current":
            // expose only path-derived proxies and leave unavailable sources
            // neutral with an explicit low feature-quality score.
            currentTrendSupport,
            currentMomentumSupport,
            currentNewsSupport: 0,
            currentVolatilityLevel: Math.tanh(
              Math.max(microstructure.rangeR, 0)
            ),
            currentCalendarRisk: 0,
            currentNewsBlackout: false,
            marketFeatureQuality,
            currentStateAvailable,
            currentStateAgeSeconds,
            currentStateContractVersion: 'position-current-unified-state-v1',
            currentStatePointInTimeSafe: true,
            currentStateExecutionAuthority: false,
            currentStateVersion: currentStateAvailable
              ? currentUnifiedState?.stateVersion
              : null,
            currentFeatureSetVersion: currentStateAvailable
              ? currentUnifiedState?.featureSetVersion
              : null,
            currentFeatureNames: currentStateAvailable ? currentFeatureNames : [],
            currentFeatures: currentStateAvailable ? currentFeatures : [],
            currentFeatureVectorHash: currentStateAvailable
              ? currentUnifiedState?.featureVectorHash
              : null,
            currentAttribution: currentStateAvailable
              ? currentUnifiedState?.attribution ?? null
              : null,
            tickDynamicsAvailable,
            tickDynamicsSamples: tickMids.length,
            tickQuoteRatePerSecond: tickMids.length / 60,
            tickSignedMoveImbalance,
            tickMidReturn,
            tickMidRealizedVolatility: tickMoves.length
              ? Math.sqrt(tickMoves.reduce(
                  (sum, move) => sum + ((move - tickMeanMove) ** 2), 0
                ) / tickMoves.length) / Math.max(tickMids[0], Number.EPSILON)
              : 0,
            tickMeanSpreadPrice: tickSpreads.length
              ? tickSpreads.reduce((sum, spread) => sum + spread, 0) / tickSpreads.length
              : 0,
            tickMaxSpreadPrice: tickSpreads.length ? Math.max(...tickSpreads) : 0,
            momentumThesisExitShadow,
            recommendation,
            triggerReasons: protection.reasons,
            hypotheticalExitPnl: finite(dto.unrealizedPnl),
            hypotheticalExitR: learning.currentR,
            maturity: 'pending'
          }
        },
        { upsert: true }
      );
    }
    return {
      recorded: true,
      positionId: position.positionId,
      ...learning,
      barsHeld,
      consecutiveWeakBars,
      momentumEwmaR,
      brokerStopLoss,
      initialStopLoss,
      executionCostR,
      transactionCostEstimateComplete,
      protection,
      momentumThesisExitShadow,
      observedAt
    };
  }

  async recordClose(dto: RecordCloseDto): Promise<Record<string, unknown>> {
    const receivedAt = new Date();
    const response = nested(dto.response);
    const mt5Response = nested(response.mt5_response ?? response.mt5Response ?? response);
    const position = await this.positions.findOne({ brokerPositionTicket: dto.positionTicket, status: 'open' }).lean() as RecordDocument | null;
    if (!position) return { recorded: false, reason: 'OPEN_POSITION_NOT_FOUND' };
    if (dto.status !== 'closed') {
      return { recorded: false, reason: dto.reason ?? 'BROKER_CLOSE_REJECTED', positionId: position.positionId };
    }
    const closeHistoryAvailable = realizedPnlHistoryAvailable(mt5Response);
    if (!closeHistoryAvailable) {
      return {
        recorded: false,
        deferred: true,
        reason: 'BROKER_OUTCOME_NOT_MATURE',
        positionId: position.positionId
      };
    }
    const brokerCloseClock = brokerPositionClosedAt(mt5Response);
    if (brokerCloseClock.status === 'invalid') {
      return {
        recorded: false,
        deferred: true,
        reason: 'BROKER_EXIT_TIME_INVALID',
        positionId: position.positionId
      };
    }
    const pnl = finite(mt5Response.realized_pnl ?? mt5Response.realizedPnl, Number.NaN);
    const exitPrice = finite(mt5Response.exit_price ?? mt5Response.exitPrice ?? mt5Response.price, Number.NaN);
    if (!Number.isFinite(pnl) || !Number.isFinite(exitPrice) || exitPrice <= 0) {
      return {
        recorded: false,
        deferred: true,
        reason: 'BROKER_OUTCOME_NOT_MATURE',
        positionId: position.positionId
      };
    }
    const orderId = String(position.orderId ?? `mt5_order_${position.signalId}`);
    const order = await this.orders.findOne({
      orderId,
      status: 'filled',
      source: position.source
    }).lean() as RecordDocument | null;
    const initialStopLoss = positiveFinite(
      position.initialStopLoss,
      positiveFinite(order?.stopLoss)
    );
    const finalStopLoss = positiveFinite(
      position.brokerStopLoss,
      positiveFinite(position.stopLoss, initialStopLoss)
    );
    const takeProfit = positiveFinite(position.takeProfit, positiveFinite(order?.takeProfit));
    const publicationGeometry = tradeChannelGeometry(
      position.direction,
      position.entryPrice,
      initialStopLoss,
      takeProfit
    );
    const brokerOpenedAt = brokerPositionOpenedAt(order);
    const closedAt = brokerCloseClock.status === 'available'
      ? brokerCloseClock.closedAt
      : receivedAt;
    const closedAtProvenance = brokerCloseClock.status === 'available'
      ? brokerCloseClock.provenance
      : 'api_receipt_after_verified_history_clock_missing';
    if (
      closedAt.getTime() < Date.UTC(2000, 0, 1)
      || closedAt.getTime() > receivedAt.getTime() + 5 * 60_000
      || (brokerOpenedAt !== null && closedAt.getTime() < brokerOpenedAt.getTime())
    ) {
      return {
        recorded: false,
        deferred: true,
        reason: 'BROKER_EXIT_TIME_INVALID',
        positionId: position.positionId
      };
    }
    const transactionCostBreakdown = nested(
      mt5Response.transaction_cost_breakdown
      ?? mt5Response.transactionCostBreakdown
    );
    const realizedTransactionCosts = finite(
      mt5Response.transaction_costs,
      finite(transactionCostBreakdown.total)
    );
    const learning = updateBrokerPositionLearning(position, pnl);
    const exitReasonCategory = normalizeTradeChannelExitReason({
      mt5Outcome: mt5Response,
      requestedReason: dto.reason,
      direction: position.direction,
      entryPrice: position.entryPrice,
      exitPrice,
      initialStopLoss,
      finalStopLoss,
      realizedPnl: pnl
    });
    const exitReasonEvidence = brokerExitReasonEvidence(mt5Response);
    const closedPositionDocument = await this.positions.findOneAndUpdate(
      { positionId: position.positionId, status: 'open' },
      buildAtomicBrokerClosePipeline({
        closedAt,
        currentR: learning.currentR,
        realizedPnl: pnl,
        closeFields: {
          status: 'closed',
          closedAt,
          closedAtProvenance,
          pnl,
          unrealizedPnl: 0,
          lastPrice: exitPrice
        }
      }),
      { new: true }
    );
    if (!closedPositionDocument) {
      return { recorded: false, reason: 'OPEN_POSITION_NOT_FOUND' };
    }
    const closedPosition = typeof (closedPositionDocument as RecordDocument).toObject === 'function'
      ? (closedPositionDocument as RecordDocument).toObject()
      : closedPositionDocument as RecordDocument;
    const authoritativeLearning = {
      currentR: finite(closedPosition.currentR, learning.currentR),
      maxFavorableR: finite(closedPosition.maxFavorableR, learning.maxFavorableR),
      maxAdverseR: finite(closedPosition.maxAdverseR, learning.maxAdverseR),
      peakUnrealizedPnl: finite(
        closedPosition.peakUnrealizedPnl,
        learning.peakUnrealizedPnl
      ),
      troughUnrealizedPnl: finite(
        closedPosition.troughUnrealizedPnl,
        learning.troughUnrealizedPnl
      ),
      givebackR: finite(closedPosition.givebackR, learning.givebackR)
    };
    const maxFavorableAt = closedPosition.maxFavorableAt ?? null;
    const maxAdverseAt = closedPosition.maxAdverseAt ?? null;
    const tradeId = `mt5_trade_${position.positionId}`;
    const tradeChannelPublicationEligible = position.tradeChannelPublicationEligible === true
      && position.tradeChannelPublicationVersion === TRADE_CHANNEL_CONTRACT_VERSION
      && isTradeChannelSource(position.source)
      && isManagedTradeChannelStrategy(position.strategy)
      && publicationGeometry !== null
      && brokerOpenedAt !== null
      && order?.direction === position.direction
      && order?.source === position.source
      && order?.status === 'filled'
      && Number.isInteger(position.brokerPositionTicket)
      && position.brokerPositionTicket > 0
      && finite(position.lot) > 0
      && Number.isFinite(exitPrice)
      && exitPrice > 0
      && closeHistoryAvailable
      && safeTradeChannelEventId(position.positionId) !== null
      && safeTradeChannelEventId(tradeId) !== null;
    await this.trades.updateOne(
      { tradeId },
      { $set: {
        tradeId,
        executionId: position.executionId,
        signalId: position.signalId,
        orderId,
        positionId: position.positionId,
        symbol: position.symbol,
        brokerSymbol: position.brokerSymbol,
        strategy: position.strategy ?? 'standard',
        direction: position.direction,
        lot: position.lot,
        entryPrice: position.entryPrice,
        exitPrice,
        stopLoss: initialStopLoss,
        takeProfit,
        openedAt: brokerOpenedAt ?? position.openedAt,
        closedAt,
        closedAtProvenance,
        pnl,
        fees: realizedTransactionCosts,
        pnlPercent: finite(position.entryPrice) > 0 ? pnl / finite(position.entryPrice) : 0,
        rMultiple: authoritativeLearning.currentR,
        maxFavorableR: authoritativeLearning.maxFavorableR,
        maxAdverseR: authoritativeLearning.maxAdverseR,
        maxFavorableAt,
        maxAdverseAt,
        peakToExitGivebackR: authoritativeLearning.givebackR,
        peakUnrealizedPnl: authoritativeLearning.peakUnrealizedPnl,
        troughUnrealizedPnl: authoritativeLearning.troughUnrealizedPnl,
        barsHeld: Math.max(0, Math.trunc(finite(closedPosition.barsHeld))),
        exitLearningSummary: {
          schemaVersion: 'broker-demo-exit-path-v1',
          policyVersion: 'broker-demo-mark-v1',
          mode: 'telemetry_shadow_only',
          dataSource: 'MT5_POSITION_MARKS',
          currentR: authoritativeLearning.currentR,
          maxFavorableR: authoritativeLearning.maxFavorableR,
          maxAdverseR: authoritativeLearning.maxAdverseR,
          peakToExitGivebackR: authoritativeLearning.givebackR,
          peakUnrealizedPnl: authoritativeLearning.peakUnrealizedPnl,
          troughUnrealizedPnl: authoritativeLearning.troughUnrealizedPnl,
          realizedGrossPnl: finite(mt5Response.gross_realized_pnl),
          realizedTransactionCosts
        },
        result: pnl > 0 ? 'win' : pnl < 0 ? 'loss' : 'breakeven',
        reason: dto.reason ?? 'fast_scalp_time_exit',
        exitReasonCategory,
        exitReasonEvidence: {
          schemaVersion: 'mt5-public-exit-reason-v1',
          source: 'mt5_immutable_exit_deal_history',
          reasonCodes: exitReasonEvidence?.reasonCodes ?? [],
          lastReasonCode: exitReasonEvidence?.lastReasonCode ?? null,
          initialStopLoss,
          finalStopLoss
        },
        modelVersions: position.modelVersions ?? {},
        auditLineage: position.auditLineage ?? {},
        source: position.source,
        realizedPnlHistoryAvailable: closeHistoryAvailable
      }, $setOnInsert: {
        tradeChannelPublicationEligible,
        ...(tradeChannelPublicationEligible
          ? { tradeChannelPublicationVersion: TRADE_CHANNEL_CONTRACT_VERSION }
          : {})
      } },
      { upsert: true }
    );
    await this.matureExitPath(
      String(position.positionId),
      tradeId,
      exitPrice,
      pnl,
      authoritativeLearning.currentR,
      dto.reason ?? 'broker_demo_exit',
      closedAt
    );
    if (position.source === 'demo' && (position.strategy === 'fast_scalp' || position.strategy === 'rl_demo' || position.strategy === 'unified_candidate' || position.strategy === 'unified_learning_canary') && finite(position.entryPrice) > 0 && exitPrice > 0) {
      await this.demoExperiences.markClosed({
        signalId: String(position.signalId),
        positionId: String(position.positionId),
        tradeId,
        entryPrice: finite(position.entryPrice),
        exitPrice,
        pnl,
        closedAt,
        actualCostPayload: mt5Response
      });
    }
    return {
      recorded: true,
      positionId: position.positionId,
      tradeId,
      pnl,
      status: 'closed',
      closedAt: closedAt.toISOString(),
      closedAtProvenance
    };
  }

  private async tradeChannelCandles(
    symbol: string,
    openedAt: Date,
    eventAt: Date,
    eventKind: 'entry' | 'exit'
  ): Promise<Record<string, unknown>> {
    const timeframe: TradeChartTimeframe = eventKind === 'entry'
      ? 'M1'
      : chooseTradeChartTimeframe(openedAt, eventAt);
    const window = tradeChartWindow(openedAt, eventAt, timeframe, eventKind === 'entry' ? 80 : 16);
    const minuteMilliseconds = window.timeframeMinutes * 60_000;
    // The entry/exit marker itself carries the broker price.  Only candles
    // that were fully closed before the event are drawn, so a delayed channel
    // publisher cannot leak future candles into the historical trade map.
    const eventBucket = new Date(Math.floor(eventAt.getTime() / minuteMilliseconds) * minuteMilliseconds);
    const rows = await this.marketCandles.find({
      symbol,
      timeframe,
      isClosed: true,
      timestamp: { $gte: window.start, $lt: eventBucket }
    }).sort({ timestamp: 1 }).limit(240).lean() as RecordDocument[];
    const candles = rows.flatMap((row) => {
      const timestamp = row.timestamp instanceof Date
        ? row.timestamp
        : new Date(row.timestamp);
      const open = finite(row.open, Number.NaN);
      const high = finite(row.high, Number.NaN);
      const low = finite(row.low, Number.NaN);
      const close = finite(row.close, Number.NaN);
      if (
        !Number.isFinite(timestamp.getTime())
        || ![open, high, low, close].every((value) => Number.isFinite(value) && value > 0)
        || high < Math.max(open, close)
        || low > Math.min(open, close)
      ) return [];
      return [{
        timestamp: timestamp.toISOString(),
        open,
        high,
        low,
        close,
        tickVolume: Math.max(0, finite(row.tickVolume))
      }];
    });
    return {
      timeframe,
      dataStatus: candles.length >= 2 ? 'available' : 'insufficient_closed_candles',
      source: 'stored_closed_mt5_candles',
      windowStart: window.start.toISOString(),
      windowEnd: eventAt.toISOString(),
      candles
    };
  }

  private async computeTradeChannelEntryTechnical(
    symbol: string,
    direction: 'buy' | 'sell',
    entryPrice: number,
    openedAt: Date,
    auditLineage: unknown
  ): Promise<TradeChannelTechnicalAnalysis> {
    const entryBucket = minuteBucket(openedAt);
    const boundedStart = new Date(entryBucket.getTime() - (120 * 60_000));
    try {
      const rows = await this.marketCandles.find({
        symbol,
        timeframe: 'M1',
        isClosed: true,
        timestamp: { $gte: boundedStart, $lt: entryBucket }
      }).sort({ timestamp: -1 }).limit(80).lean() as RecordDocument[];
      return buildTradeChannelEntryTechnicalAnalysis({
        direction,
        entryPrice,
        openedAt,
        auditLineage,
        candles: rows.map((row) => ({
          timestamp: row.timestamp,
          open: finite(row.open, Number.NaN),
          high: finite(row.high, Number.NaN),
          low: finite(row.low, Number.NaN),
          close: finite(row.close, Number.NaN)
        }))
      });
    } catch {
      // A publication sidecar must never roll back a broker-filled execution.
      // Persist explicit N/A so the later exit reply retains the same thesis.
      return unavailableTradeChannelEntryTechnicalAnalysis(openedAt);
    }
  }

  private async tradeChannelEntryTechnical(
    positionId: string,
    persisted: unknown,
    symbol: string,
    direction: 'buy' | 'sell',
    entryPrice: number,
    openedAt: Date,
    auditLineage: unknown
  ): Promise<TradeChannelTechnicalAnalysis> {
    const existing = persistedTradeChannelEntryTechnicalAnalysis(persisted, openedAt);
    if (existing) return existing;
    const computed = await this.computeTradeChannelEntryTechnical(
      symbol,
      direction,
      entryPrice,
      openedAt,
      auditLineage
    );
    const update = await this.positions.updateOne(
      {
        positionId,
        tradeChannelEntryTechnicalAnalysis: { $exists: false }
      },
      { $set: { tradeChannelEntryTechnicalAnalysis: computed } }
    );
    if (update.modifiedCount > 0) return computed;
    const owner = await this.positions.findOne(
      { positionId },
      { tradeChannelEntryTechnicalAnalysis: 1 }
    ).lean() as RecordDocument | null;
    return persistedTradeChannelEntryTechnicalAnalysis(
      owner?.tradeChannelEntryTechnicalAnalysis,
      openedAt
    ) ?? unavailableTradeChannelEntryTechnicalAnalysis(openedAt);
  }

  async pendingTradeChannelEvents(
    rawLimit: unknown,
    rawLookbackMinutes: unknown,
    rawSources: unknown
  ): Promise<Record<string, unknown>> {
    const limit = Math.max(1, Math.min(20, Number.parseInt(String(rawLimit ?? ''), 10) || 8));
    const lookbackMinutes = Math.max(
      60,
      Math.min(10_080, Number.parseInt(String(rawLookbackMinutes ?? ''), 10) || 1_440)
    );
    const sources = parseTradeChannelSources(rawSources);
    const candidateFetchLimit = tradeChannelCandidateFetchLimit(limit);
    const cutoff = new Date(Date.now() - lookbackMinutes * 60_000);
    const [positions, trades] = await Promise.all([
      this.positions.find({
        source: { $in: sources },
        tradeChannelPublicationEligible: true,
        tradeChannelPublicationVersion: TRADE_CHANNEL_CONTRACT_VERSION,
        openedAt: { $gte: cutoff },
        tradeChannelEntryDeliveredAt: { $exists: false }
      }).sort({ openedAt: 1 }).limit(candidateFetchLimit).lean() as Promise<RecordDocument[]>,
      this.trades.find({
        source: { $in: sources },
        tradeChannelPublicationEligible: true,
        tradeChannelPublicationVersion: TRADE_CHANNEL_CONTRACT_VERSION,
        realizedPnlHistoryAvailable: true,
        closedAtProvenance: { $in: [
          'mt5_exit_deal_time_msc',
          'mt5_exit_deal_time',
          'api_receipt_after_verified_history_clock_missing'
        ] },
        exitPrice: { $gt: 0 },
        result: { $in: ['win', 'loss', 'breakeven'] },
        closedAt: { $gte: cutoff },
        tradeChannelExitDeliveredAt: { $exists: false }
      }).sort({ closedAt: 1 }).limit(candidateFetchLimit).lean() as Promise<RecordDocument[]>
    ]);
    const exitPositionIds = trades
      .map((trade) => safeTradeChannelEventId(trade.positionId))
      .filter((value): value is string => value !== null);
    const exitPositions = exitPositionIds.length > 0
      ? await this.positions.find({
        positionId: { $in: exitPositionIds },
        source: { $in: sources },
        tradeChannelPublicationEligible: true,
        tradeChannelPublicationVersion: TRADE_CHANNEL_CONTRACT_VERSION
      }).lean() as RecordDocument[]
      : [];
    const positionById = new Map<string, RecordDocument>();
    for (const position of [...positions, ...exitPositions]) {
      const positionId = safeTradeChannelEventId(position.positionId);
      if (positionId) positionById.set(positionId, position);
    }
    const orderIds = [...new Set([...positions, ...exitPositions, ...trades]
      .map((record) => safeTradeChannelEventId(record.orderId))
      .filter((value): value is string => value !== null))];
    const orders = orderIds.length > 0
      ? await this.orders.find({
        orderId: { $in: orderIds },
        source: { $in: sources },
        status: 'filled'
      }).lean() as RecordDocument[]
      : [];
    const orderById = new Map<string, RecordDocument>();
    for (const order of orders) {
      const orderId = safeTradeChannelEventId(order.orderId);
      if (orderId) orderById.set(orderId, order);
    }
    const pending = [
      ...positions.flatMap((position) => {
        const positionId = safeTradeChannelEventId(position.positionId);
        const orderId = safeTradeChannelEventId(position.orderId);
        const order = orderId ? orderById.get(orderId) : undefined;
        const source = position.source;
        const openedAt = brokerPositionOpenedAt(order);
        if (
          !positionId
          || !order
          || !openedAt
          || !isTradeChannelSource(source)
          || !sources.includes(source)
          || order.source !== source
          || order.status !== 'filled'
        ) return [];
        return [{
          kind: 'entry' as const,
          id: positionId,
          eventAt: openedAt,
          openedAt,
          position,
          trade: null,
          order
        }];
      }),
      ...trades.flatMap((trade) => {
        const tradeId = safeTradeChannelEventId(trade.tradeId);
        const position = positionById.get(String(trade.positionId));
        const orderId = safeTradeChannelEventId(trade.orderId ?? position?.orderId);
        const order = orderId ? orderById.get(orderId) : undefined;
        const source = trade.source;
        const closedAt = trade.closedAt instanceof Date ? trade.closedAt : new Date(trade.closedAt);
        const openedAt = brokerPositionOpenedAt(order);
        const entryMessageId = position?.tradeChannelEntryMessageId;
        const entryChannelId = typeof position?.tradeChannelEntryChannelId === 'string'
          ? position.tradeChannelEntryChannelId.trim()
          : '';
        const entryDeliveredAt = position?.tradeChannelEntryDeliveredAt instanceof Date
          ? position.tradeChannelEntryDeliveredAt
          : new Date(position?.tradeChannelEntryDeliveredAt);
        if (
          !tradeId
          || !position
          || !order
          || !openedAt
          || !Number.isFinite(closedAt.getTime())
          || !isTradeChannelSource(source)
          || !sources.includes(source)
          || position.source !== source
          || order.source !== source
          || order.status !== 'filled'
          || trade.realizedPnlHistoryAvailable !== true
          || !isClosedAtProvenance(trade.closedAtProvenance)
          || typeof entryMessageId !== 'number'
          || !Number.isInteger(entryMessageId)
          || entryMessageId < 1
          || entryChannelId.length === 0
          || !Number.isFinite(entryDeliveredAt.getTime())
        ) return [];
        return [{
          kind: 'exit' as const,
          id: tradeId,
          eventAt: closedAt,
          openedAt,
          position,
          trade,
          order
        }];
      })
    ].sort((left, right) => left.eventAt.getTime() - right.eventAt.getTime()).slice(0, limit);

    const rawEvents = await Promise.all(pending.map(async (item): Promise<Record<string, unknown> | null> => {
      const record = item.kind === 'entry' ? item.position : item.trade;
      const position = item.position;
      const order = item.order;
      const source = record.source;
      const direction = record.direction;
      const strategy = record.strategy ?? position.strategy;
      const symbol = String(record.symbol ?? position.symbol ?? '').trim().toUpperCase();
      const positionId = safeTradeChannelEventId(position.positionId);
      const tradeId = item.kind === 'exit' ? safeTradeChannelEventId(item.trade?.tradeId) : null;
      const brokerPositionTicket = position.brokerPositionTicket;
      const lot = finite(record.lot, finite(position.lot, Number.NaN));
      const entryPrice = positiveFinite(record.entryPrice, positiveFinite(position.entryPrice, positiveFinite(order.entryPrice)));
      const initialStopLoss = positiveFinite(position.initialStopLoss, positiveFinite(order.stopLoss));
      const currentStopLoss = positiveFinite(
        position.brokerStopLoss,
        positiveFinite(position.stopLoss, initialStopLoss)
      );
      const takeProfit = positiveFinite(position.takeProfit, positiveFinite(order.takeProfit));
      const geometry = tradeChannelGeometry(direction, entryPrice, initialStopLoss, takeProfit);
      if (
        !isTradeChannelSource(source)
        || !isManagedTradeChannelStrategy(strategy)
        || order.source !== source
        || position.source !== source
        || order.direction !== direction
        || position.direction !== direction
        || !positionId
        || (item.kind === 'exit' && !tradeId)
        || symbol.length === 0
        || typeof brokerPositionTicket !== 'number'
        || !Number.isInteger(brokerPositionTicket)
        || brokerPositionTicket < 1
        || !Number.isFinite(lot)
        || lot <= 0
        || geometry === null
      ) return null;
      const exitPrice = item.kind === 'exit' ? item.trade?.exitPrice : null;
      const pnl = item.kind === 'exit' ? item.trade?.pnl : null;
      if (
        item.kind === 'exit'
        && (
          item.trade?.realizedPnlHistoryAvailable !== true
          || !isClosedAtProvenance(item.trade?.closedAtProvenance)
          || typeof exitPrice !== 'number'
          || !Number.isFinite(exitPrice)
          || exitPrice <= 0
          || typeof pnl !== 'number'
          || !Number.isFinite(pnl)
        )
      ) return null;
      const riskDistance = Math.abs(geometry.entryPrice - geometry.initialStopLoss);
      const rewardDistance = Math.abs(geometry.takeProfit - geometry.entryPrice);
      const modelVersions = nested(position.modelVersions ?? record.modelVersions);
      const modelVersion = typeof order.modelVersion === 'string'
        ? order.modelVersion
        : Object.values(modelVersions).find((value) => typeof value === 'string') ?? null;
      const entryChannelMessageId = typeof position.tradeChannelEntryMessageId === 'number'
        && Number.isInteger(position.tradeChannelEntryMessageId)
        && position.tradeChannelEntryMessageId > 0
        ? position.tradeChannelEntryMessageId
        : null;
      const entryChannelThreadId = typeof position.tradeChannelEntryThreadId === 'number'
        && Number.isInteger(position.tradeChannelEntryThreadId)
        && position.tradeChannelEntryThreadId > 0
        ? position.tradeChannelEntryThreadId
        : null;
      const signalDisclosure = tradeChannelSignalDisclosure(
        nested(position.auditLineage).preEntryPlan
      );
      const [chart, technicalAnalysis] = await Promise.all([
        this.tradeChannelCandles(symbol, item.openedAt, item.eventAt, item.kind),
        this.tradeChannelEntryTechnical(
          positionId,
          position.tradeChannelEntryTechnicalAnalysis,
          symbol,
          geometry.direction,
          geometry.entryPrice,
          item.openedAt,
          position.auditLineage
        )
      ]);
      return {
        contractVersion: TRADE_CHANNEL_CONTRACT_VERSION,
        eventKey: `${item.kind}:${item.id}`,
        kind: item.kind,
        id: item.id,
        positionId,
        tradeId,
        source,
        symbol,
        brokerSymbol: String(position.brokerSymbol ?? order.brokerSymbol ?? symbol),
        brokerPositionTicket,
        strategy: String(strategy),
        modelVersion,
        direction: geometry.direction,
        lot,
        entryPrice: geometry.entryPrice,
        initialStopLoss: geometry.initialStopLoss,
        currentStopLoss,
        takeProfit: geometry.takeProfit,
        effectiveRiskReward: rewardDistance / riskDistance,
        exitPrice,
        exitPriceProvenance: item.kind === 'exit'
          ? 'mt5_immutable_exit_deal_history'
          : null,
        pnl,
        rMultiple: item.kind === 'exit' && Number.isFinite(finite(item.trade?.rMultiple, Number.NaN))
          ? finite(item.trade?.rMultiple)
          : null,
        maxFavorableR: item.kind === 'exit' && Number.isFinite(finite(item.trade?.maxFavorableR, Number.NaN))
          ? finite(item.trade?.maxFavorableR)
          : null,
        maxAdverseR: item.kind === 'exit' && Number.isFinite(finite(item.trade?.maxAdverseR, Number.NaN))
          ? finite(item.trade?.maxAdverseR)
          : null,
        peakToExitGivebackR: item.kind === 'exit' && Number.isFinite(finite(item.trade?.peakToExitGivebackR, Number.NaN))
          ? finite(item.trade?.peakToExitGivebackR)
          : null,
        barsHeld: item.kind === 'exit'
          ? Math.max(0, Math.trunc(finite(item.trade?.barsHeld, finite(position.barsHeld))))
          : Math.max(0, Math.trunc(finite(position.barsHeld))),
        result: item.kind === 'exit' ? String(item.trade?.result ?? '') : 'open',
        exitReasonCategory: item.kind === 'exit'
          && isTradeChannelExitReason(item.trade?.exitReasonCategory)
          ? item.trade.exitReasonCategory
          : item.kind === 'exit'
            ? 'other'
            : null,
        closedAtProvenance: item.kind === 'exit' ? item.trade?.closedAtProvenance : null,
        openedAt: item.openedAt.toISOString(),
        eventAt: item.eventAt.toISOString(),
        ...signalDisclosure,
        entryChannelMessageId,
        entryChannelId: typeof position.tradeChannelEntryChannelId === 'string'
          ? position.tradeChannelEntryChannelId
          : null,
        entryChannelThreadId,
        chart,
        technicalAnalysis
      };
    }));
    const events = rawEvents.filter((event): event is Record<string, unknown> => event !== null);
    return {
      contractVersion: TRADE_CHANNEL_CONTRACT_VERSION,
      generatedAt: new Date().toISOString(),
      sources,
      lookbackMinutes,
      events
    };
  }

  async markTradeChannelDelivered(
    kind: unknown,
    rawId: unknown,
    dto: RecordTradeChannelDeliveryDto
  ): Promise<Record<string, unknown>> {
    const id = safeTradeChannelEventId(rawId);
    if ((kind !== 'entry' && kind !== 'exit') || !id) {
      return { updated: false, reason: 'TRADE_CHANNEL_EVENT_INVALID' };
    }
    const delivery = normalizeTradeChannelDelivery(
      dto.channelId,
      dto.messageId,
      dto.threadId
    );
    if (!delivery) {
      return { updated: false, reason: 'TRADE_CHANNEL_DELIVERY_INVALID' };
    }
    const model = kind === 'entry' ? this.positions : this.trades;
    const idField = kind === 'entry' ? 'positionId' : 'tradeId';
    const deliveredAtField = kind === 'entry'
      ? 'tradeChannelEntryDeliveredAt'
      : 'tradeChannelExitDeliveredAt';
    const messageIdField = kind === 'entry'
      ? 'tradeChannelEntryMessageId'
      : 'tradeChannelExitMessageId';
    const channelIdField = kind === 'entry'
      ? 'tradeChannelEntryChannelId'
      : 'tradeChannelExitChannelId';
    const threadIdField = kind === 'entry'
      ? 'tradeChannelEntryThreadId'
      : 'tradeChannelExitThreadId';
    const eligibilityFilter: Record<string, unknown> = {
      [idField]: id,
      source: { $in: ['demo', 'live'] },
      tradeChannelPublicationEligible: true,
      tradeChannelPublicationVersion: TRADE_CHANNEL_CONTRACT_VERSION,
      [deliveredAtField]: { $exists: false }
    };
    if (kind === 'exit') eligibilityFilter.realizedPnlHistoryAvailable = true;
    const result = await model.updateOne(
      eligibilityFilter,
      { $set: {
        [deliveredAtField]: new Date(),
        [messageIdField]: delivery.messageId,
        [channelIdField]: delivery.channelId,
        [threadIdField]: delivery.threadId
      } }
    );
    if (result.modifiedCount === 1) {
      return {
        updated: true,
        idempotent: false,
        channelId: delivery.channelId,
        messageId: delivery.messageId,
        threadId: delivery.threadId
      };
    }
    const existing = await model.findOne({ [idField]: id }, {
      [deliveredAtField]: 1,
      [messageIdField]: 1,
      [channelIdField]: 1,
      [threadIdField]: 1
    }).lean() as RecordDocument | null;
    const existingThreadId = typeof existing?.[threadIdField] === 'number'
      && Number.isInteger(existing[threadIdField])
      && existing[threadIdField] > 0
      ? existing[threadIdField]
      : null;
    if (
      existing
      && existing[messageIdField] === delivery.messageId
      && String(existing[channelIdField] ?? '') === delivery.channelId
      && existingThreadId === delivery.threadId
    ) return { updated: true, idempotent: true };
    return { updated: false, reason: existing ? 'TRADE_CHANNEL_ALREADY_DELIVERED' : 'TRADE_CHANNEL_EVENT_NOT_FOUND' };
  }

  async status(): Promise<Record<string, unknown>> {
    const [orders, positions, trades] = await Promise.all([
      this.orders.find({ source: { $in: ['demo', 'live'] } }).sort({ createdAt: -1 }).limit(20).lean() as Promise<RecordDocument[]>,
      this.positions.find({ source: { $in: ['demo', 'live'] }, status: 'open' }).sort({ openedAt: -1 }).lean() as Promise<RecordDocument[]>,
      this.trades.find({ source: { $in: ['demo', 'live'] }, result: { $in: ['win', 'loss', 'breakeven'] } }).sort({ closedAt: -1 }).limit(20).lean() as Promise<RecordDocument[]>
    ]);
    return {
      recentOrders: orders.map((order) => ({
        orderId: order.orderId,
        executionId: order.executionId,
        signalId: order.signalId,
        symbol: order.symbol,
        brokerSymbol: order.brokerSymbol,
        strategy: order.strategy ?? 'standard',
        direction: order.direction,
        lot: order.lot,
        entryPrice: order.entryPrice,
        stopLoss: order.stopLoss,
        takeProfit: order.takeProfit,
        status: order.status,
        source: order.source,
        modelVersion: order.modelVersion,
        modelStatus: order.modelStatus,
        blockReasons: order.blockReasons ?? [],
        riskDecisionId: order.riskDecisionId,
        riskPolicyVersion: order.riskPolicyVersion,
        riskAuthorizationHash: order.riskAuthorizationHash,
        requestFingerprint: order.requestFingerprint,
        reconciliationStatus: order.reconciliationStatus,
        idempotentReplay: order.idempotentReplay === true,
        createdAt: order.createdAt
      })),
      openPositions: positions.map((position) => ({ positionId: position.positionId, brokerPositionTicket: position.brokerPositionTicket, signalId: position.signalId, symbol: position.symbol, strategy: position.strategy ?? 'standard', direction: position.direction, lot: position.lot, entryPrice: position.entryPrice, stopLoss: position.stopLoss, initialStopLoss: position.initialStopLoss, brokerStopLoss: position.brokerStopLoss, takeProfit: position.takeProfit, pnl: position.pnl, currentR: position.currentR, maxFavorableR: position.maxFavorableR, maxAdverseR: position.maxAdverseR, givebackR: position.givebackR, barsHeld: position.barsHeld, consecutiveWeakBars: position.consecutiveWeakBars, momentumEwmaR: position.momentumEwmaR, lastExitObservedR: position.lastExitObservedR, lastExitRecommendation: position.lastExitRecommendation, exitPolicyVersion: position.exitPolicyVersion, lastMomentumThesisExitShadow: position.lastMomentumThesisExitShadow ?? null, lastMomentumThesisExitShadowAt: position.lastMomentumThesisExitShadowAt ?? null, lastBrokerMarkAt: position.lastBrokerMarkAt, source: position.source, openedAt: position.openedAt })),
      recentTrades: trades.map((trade) => ({ tradeId: trade.tradeId, signalId: trade.signalId, symbol: trade.symbol, strategy: trade.strategy ?? 'standard', direction: trade.direction, lot: trade.lot, entryPrice: trade.entryPrice, exitPrice: trade.exitPrice, pnl: trade.pnl, pnlPercent: trade.pnlPercent, rMultiple: trade.rMultiple, maxFavorableR: trade.maxFavorableR, maxAdverseR: trade.maxAdverseR, peakToExitGivebackR: trade.peakToExitGivebackR, result: trade.result, reason: trade.reason, source: trade.source, openedAt: trade.openedAt, closedAt: trade.closedAt }))
    };
  }

  async viewer(candleLimitRaw?: string): Promise<Record<string, unknown>> {
    const candleLimit = Math.max(60, Math.min(500, Number.parseInt(candleLimitRaw ?? '240', 10) || 240));
    const status = await this.status();
    const positions = Array.isArray(status.openPositions)
      ? status.openPositions as Record<string, unknown>[]
      : [];
    const recentTrades = Array.isArray(status.recentTrades)
      ? status.recentTrades as Record<string, unknown>[]
      : [];
    const symbols = [...new Set([
      ...positions.map((row) => String(row.symbol ?? '').toUpperCase()),
      ...recentTrades.slice(0, 10).map((row) => String(row.symbol ?? '').toUpperCase())
    ].filter(Boolean))].slice(0, 5);
    const now = Date.now();
    const charts = await Promise.all(symbols.map(async (symbol) => {
      const cached = this.viewerCandleCache.get(symbol);
      let candles = cached && cached.expiresAt > now ? cached.candles : null;
      if (!candles) {
        const rows = await this.marketCandles.find({ symbol, timeframe: 'M1' })
          .sort({ timestamp: -1 })
          .limit(candleLimit)
          .select({ _id: 0, timestamp: 1, open: 1, high: 1, low: 1, close: 1, tickVolume: 1 })
          .lean() as RecordDocument[];
        candles = rows.reverse().map((row) => ({
          timestamp: row.timestamp,
          open: finite(row.open),
          high: finite(row.high),
          low: finite(row.low),
          close: finite(row.close),
          tickVolume: Math.max(0, finite(row.tickVolume))
        }));
        this.viewerCandleCache.set(symbol, { expiresAt: now + 10_000, candles });
        if (this.viewerCandleCache.size > 8) {
          const oldest = this.viewerCandleCache.keys().next().value as string | undefined;
          if (oldest) this.viewerCandleCache.delete(oldest);
        }
      }
      const tick = this.marketTicks
        ? await this.marketTicks.findOne({ symbol }).sort({ eventTime: -1 })
          .select({ _id: 0, eventTime: 1, bid: 1, ask: 1, last: 1 }).lean() as RecordDocument | null
        : null;
      return {
        symbol,
        timeframe: 'M1',
        candleLimit,
        candles,
        tick: tick ? {
          eventTime: tick.eventTime,
          bid: finite(tick.bid),
          ask: finite(tick.ask),
          last: finite(tick.last)
        } : null
      };
    }));
    return {
      contractVersion: 'trade-viewer-live-v1',
      generatedAt: new Date().toISOString(),
      refreshAfterMilliseconds: 2_000,
      readOnly: true,
      bounded: true,
      openPositions: positions,
      recentTrades,
      charts
    };
  }
}

@Controller('execution')
class ExecutionController {
  constructor(private readonly execution: ExecutionService, private readonly config: ConfigService) {}
  private assertInternal(secret: string | undefined): void {
    const expected = this.config.getOrThrow<string>('API_INTERNAL_SECRET');
    const received = secret ?? '';
    if (received.length !== expected.length || !timingSafeEqual(Buffer.from(received), Buffer.from(expected))) throw new ForbiddenException('INTERNAL_SECRET_REQUIRED');
  }
  @Get('status') status(): Promise<Record<string, unknown>> { return this.execution.status(); }
  @Get('viewer') viewer(@Query('candles') candles?: string): Promise<Record<string, unknown>> {
    return this.execution.viewer(candles);
  }
  @Post('record') record(@Body() dto: RecordExecutionDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.execution.record(dto);
  }
  @Post('mark') mark(@Body() dto: RecordPositionMarkDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.execution.recordMark(dto);
  }
  @Post('close') close(@Body() dto: RecordCloseDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.execution.recordClose(dto);
  }
  @Get('trade-channel/pending') tradeChannelPending(
    @Query('limit') limit: string | undefined,
    @Query('lookbackMinutes') lookbackMinutes: string | undefined,
    @Query('sources') sources: string | undefined,
    @Headers('x-internal-secret') secret?: string
  ): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.execution.pendingTradeChannelEvents(limit, lookbackMinutes, sources);
  }
  @Post('trade-channel/:kind/:id/delivered') tradeChannelDelivered(
    @Param('kind') kind: string,
    @Param('id') id: string,
    @Body() dto: RecordTradeChannelDeliveryDto,
    @Headers('x-internal-secret') secret?: string
  ): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.execution.markTradeChannelDelivered(kind, id, dto);
  }
}

@Module({ imports: [ModelsModule, DemoExperienceModule], controllers: [ExecutionController], providers: [ExecutionService] })
export class ExecutionModule {}

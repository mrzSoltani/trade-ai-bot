import { Body, Controller, ForbiddenException, Headers, Injectable, Module, Post } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { evaluateRisk, type RiskInput } from '@forex-ai/risk-rules';
import type { RiskDecision } from '@forex-ai/shared-types';
import { timingSafeEqual } from 'node:crypto';
import { AuthorizeRiskDto, CheckRiskDto } from './risk.dto';
import { createRiskAuthorization, type RiskAuthorization } from './risk-authorization';
import { RuntimeSettingsModule } from '../settings/runtime-settings.module';
import { RuntimeSettingsService } from '../settings/runtime-settings.service';

export type AuthorizedRiskDecision = RiskDecision & { authorization?: RiskAuthorization };

@Injectable()
export class RiskService {
  constructor(private readonly config: ConfigService, private readonly runtime: RuntimeSettingsService) {}
  async evaluate(dto: CheckRiskDto): Promise<RiskDecision> {
    const settings = await this.runtime.values();
    const runtimeBoolean = (key: string, env: string): boolean =>
      typeof settings[key] === 'boolean'
        ? settings[key] === true
        : String(this.config.get(env, false)).toLowerCase() === 'true';
    const runtimeNumber = (key: string, env: string): number => {
      const value = Number(settings[key]);
      return Number.isFinite(value) ? value : this.config.getOrThrow<number>(env);
    };
    const demoUnrestricted = settings.demoUnrestrictedExecutionEnabled === true
      && this.config.get<string>('TRADING_MODE', 'demo') === 'demo'
      && !this.config.get<boolean>('LIVE_TRADING_ENABLED', false);
    const fastScalp = dto.strategy === 'fast_scalp';
    const rlDemo = dto.strategy === 'rl_demo';
    const unifiedCandidate = dto.strategy === 'unified_candidate';
    const learningCanary = dto.strategy === 'unified_learning_canary';
    const unifiedCoordinator = unifiedCandidate || learningCanary;
    const unifiedCandidateExecutionEnabled = runtimeBoolean(
      'unifiedCandidateDemoExecutionEnabled',
      'UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED'
    );
    const unifiedCandidateModelStatusAllowed = unifiedCandidate
      && dto.modelStatus === 'trained_demo_candidate';
    const unifiedCandidateDemoConfigured = unifiedCandidate
      && unifiedCandidateModelStatusAllowed
      && this.config.get<boolean>('UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED', false)
      && unifiedCandidateExecutionEnabled
      && this.config.get<string>('TRADING_MODE', 'demo') === 'demo'
      && !this.config.get<boolean>('LIVE_TRADING_ENABLED', false);
    const learningCanaryConfigured = learningCanary
      && dto.modelStatus === 'rejected_learning_canary'
      && this.config.get<boolean>('UNIFIED_LEARNING_CANARY_ENABLED', false)
      && this.config.get<string>('TRADING_MODE', 'demo') === 'demo'
      && !this.config.get<boolean>('LIVE_TRADING_ENABLED', false)
      && dto.actualIsDemo === true;
    const learningCanaryDrawdownBypass = learningCanaryConfigured
      && this.config.get<boolean>(
        'UNIFIED_LEARNING_CANARY_DEMO_DRAWDOWN_BYPASS_ENABLED',
        false
      );
    const fastScalpDemoExploration = fastScalp
      && dto.modelStatus === 'rejected_exploration'
      && settings.fastScalpDemoExplorationEnabled === true
      && this.config.get<string>('TRADING_MODE', 'demo') === 'demo'
      && !this.config.get<boolean>('LIVE_TRADING_ENABLED', false);
    const spreadAsset = dto.symbol === 'XAUUSD' ? 'XAUUSD' : dto.symbol === 'DJIUSD' ? 'DJIUSD' : 'EURUSD';
    const maxSpreadPoints = this.config.getOrThrow<number>(
      unifiedCoordinator
        ? `UNIFIED_CANDIDATE_DEMO_MAX_SPREAD_${spreadAsset}_POINTS`
        : fastScalp
          ? `FAST_SCALP_MAX_SPREAD_${spreadAsset}_POINTS`
          : rlDemo
            ? `RL_DEMO_MAX_SPREAD_${spreadAsset}_POINTS`
            : `MAX_SPREAD_${spreadAsset}_POINTS`
    );
    const input: RiskInput = {
      autoTradeEnabled: this.config.getOrThrow<boolean>('AUTO_TRADE_ENABLED'), tradingMode: this.config.getOrThrow<string>('TRADING_MODE'), liveTradingEnabled: this.config.getOrThrow<boolean>('LIVE_TRADING_ENABLED'),
      bypassSoftLimits: demoUnrestricted && !unifiedCoordinator,
      bypassDrawdownLimits: learningCanaryDrawdownBypass,
      direction: dto.direction, entryPrice: dto.entryPrice, minimumEffectiveRiskReward: this.config.get<number>('MINIMUM_EFFECTIVE_RISK_REWARD', 2),
      stopLoss: dto.stopLoss, takeProfit: dto.takeProfit, requireTakeProfit: this.config.getOrThrow<boolean>('REQUIRE_TAKE_PROFIT'), spreadPoints: dto.spreadPoints, maxSpreadPoints, isNewsBlackout: dto.isNewsBlackout,
      dailyDrawdown: dto.dailyDrawdown, maxDailyDrawdown: Number(learningCanary ? Math.min(.05, this.config.get<number>('UNIFIED_LEARNING_CANARY_MAX_DAILY_DRAWDOWN', .05)) : unifiedCandidate ? Math.min(.02, runtimeNumber('unifiedCandidateDemoMaxDailyDrawdown', 'UNIFIED_CANDIDATE_DEMO_MAX_DAILY_DRAWDOWN')) : fastScalpDemoExploration ? settings.fastScalpDemoMaxDailyDrawdown : rlDemo ? settings.rlDemoMaxDailyDrawdown : settings.maxDailyDrawdown), totalDrawdown: dto.totalDrawdown, maxTotalDrawdown: Number(learningCanary ? Math.min(.12, this.config.get<number>('UNIFIED_LEARNING_CANARY_MAX_TOTAL_DRAWDOWN', .12)) : unifiedCandidate ? Math.min(.08, runtimeNumber('unifiedCandidateDemoMaxTotalDrawdown', 'UNIFIED_CANDIDATE_DEMO_MAX_TOTAL_DRAWDOWN')) : fastScalpDemoExploration ? settings.fastScalpDemoMaxTotalDrawdown : rlDemo ? settings.rlDemoMaxTotalDrawdown : settings.maxTotalDrawdown),
      openPositions: dto.openPositions, maxOpenPositions: Number(learningCanary ? Math.min(2, this.config.get<number>('UNIFIED_LEARNING_CANARY_MAX_OPEN_POSITIONS', 2)) : unifiedCandidate ? Math.min(1, runtimeNumber('unifiedCandidateDemoMaxOpenPositions', 'UNIFIED_CANDIDATE_DEMO_MAX_OPEN_POSITIONS')) : settings.maxOpenPositions), tradesToday: dto.tradesToday, maxTradesPerDay: Number(learningCanary ? Math.min(48, this.config.get<number>('UNIFIED_LEARNING_CANARY_MAX_TRADES_PER_DAY', 48)) : unifiedCandidate ? Math.min(3, runtimeNumber('unifiedCandidateDemoMaxTradesPerDay', 'UNIFIED_CANDIDATE_DEMO_MAX_TRADES_PER_DAY')) : fastScalpDemoExploration ? settings.fastScalpDemoMaxTradesPerDay : fastScalp ? this.config.getOrThrow<number>('FAST_SCALP_MAX_TRADES_PER_DAY') : rlDemo ? settings.rlDemoMaxTradesPerDay : settings.maxTradesPerDay),
      consecutiveLosses: dto.consecutiveLosses, maxConsecutiveLosses: Number(learningCanary ? Math.min(8, this.config.get<number>('UNIFIED_LEARNING_CANARY_MAX_CONSECUTIVE_LOSSES', 8)) : unifiedCandidate ? Math.min(3, runtimeNumber('unifiedCandidateDemoMaxConsecutiveLosses', 'UNIFIED_CANDIDATE_DEMO_MAX_CONSECUTIVE_LOSSES')) : fastScalpDemoExploration ? settings.fastScalpDemoMaxConsecutiveLosses : rlDemo ? settings.rlDemoMaxConsecutiveLosses : settings.maxConsecutiveLosses), confidence: dto.confidence, minTradeConfidence: Number(learningCanary ? this.config.get<number>('UNIFIED_LEARNING_CANARY_MIN_TRADE_CONFIDENCE', .20) : unifiedCandidate ? runtimeNumber('unifiedCandidateDemoMinTradeConfidence', 'UNIFIED_CANDIDATE_DEMO_MIN_TRADE_CONFIDENCE') : fastScalpDemoExploration ? settings.fastScalpDemoMinTradeConfidence : fastScalp ? this.config.getOrThrow<number>('FAST_SCALP_MIN_TRADE_CONFIDENCE') : rlDemo ? settings.rlDemoMinTradeConfidence : settings.minTradeConfidence),
      aiConfidence: dto.aiConfidence, minSignalConfidence: learningCanary ? this.config.get<number>('UNIFIED_LEARNING_CANARY_MIN_SIGNAL_CONFIDENCE', .20) : unifiedCandidate ? runtimeNumber('unifiedCandidateDemoMinSignalConfidence', 'UNIFIED_CANDIDATE_DEMO_MIN_SIGNAL_CONFIDENCE') : this.config.getOrThrow<number>(fastScalpDemoExploration ? 'FAST_SCALP_DEMO_MIN_SIGNAL_CONFIDENCE' : fastScalp ? 'FAST_SCALP_MIN_SIGNAL_CONFIDENCE' : rlDemo ? 'RL_DEMO_MIN_SIGNAL_CONFIDENCE' : 'MIN_SIGNAL_CONFIDENCE'), marketDataAgeSeconds: dto.marketDataAgeSeconds, maxMarketDataAgeSeconds: this.config.getOrThrow<number>(unifiedCoordinator ? 'UNIFIED_CANDIDATE_DEMO_MARKET_DATA_MAX_AGE_SECONDS' : fastScalp ? 'FAST_SCALP_MARKET_DATA_MAX_AGE_SECONDS' : rlDemo ? 'RL_DEMO_MARKET_DATA_MAX_AGE_SECONDS' : 'STALE_MARKET_DATA_MAX_SECONDS'),
      newsDataAgeSeconds: dto.newsDataAgeSeconds, maxNewsDataAgeSeconds: this.config.getOrThrow<number>('STALE_NEWS_DATA_MAX_SECONDS'), newsRequired: dto.newsRequired, isMartingale: dto.isMartingale, isGrid: dto.isGrid
    };
    const decision = evaluateRisk(input);
    const candidateReasons: string[] = [];
    if (unifiedCandidate && !this.config.get<boolean>('UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED', false)) candidateReasons.push('UNIFIED_CANDIDATE_DEMO_DIRECT_DISABLED');
    if (unifiedCandidate && !unifiedCandidateExecutionEnabled) candidateReasons.push('UNIFIED_CANDIDATE_DEMO_EXECUTION_DISABLED');
    if (unifiedCandidate && !unifiedCandidateModelStatusAllowed) {
      candidateReasons.push('UNIFIED_CANDIDATE_QUALITY_PASSED_STATUS_REQUIRED');
    }
    if (unifiedCandidate && dto.modelStatus === 'rejected_exploration') {
      candidateReasons.push('UNIFIED_CANDIDATE_REJECTED_EXECUTION_FORBIDDEN');
    }
    if (unifiedCandidate && !unifiedCandidateDemoConfigured) {
      if (this.config.get<string>('TRADING_MODE', 'demo') !== 'demo') candidateReasons.push('UNIFIED_CANDIDATE_DEMO_MODE_REQUIRED');
      if (this.config.get<boolean>('LIVE_TRADING_ENABLED', false)) candidateReasons.push('UNIFIED_CANDIDATE_REQUIRES_LIVE_DISABLED');
    }
    if (learningCanary) {
      if (!this.config.get<boolean>('UNIFIED_LEARNING_CANARY_ENABLED', false)) candidateReasons.push('UNIFIED_LEARNING_CANARY_DISABLED');
      if (dto.modelStatus !== 'rejected_learning_canary') candidateReasons.push('UNIFIED_LEARNING_CANARY_STATUS_REQUIRED');
      if (dto.actualIsDemo !== true) candidateReasons.push('MT5_DEMO_ACCOUNT_REQUIRED');
      if (!learningCanaryConfigured) {
        if (this.config.get<string>('TRADING_MODE', 'demo') !== 'demo') candidateReasons.push('UNIFIED_LEARNING_CANARY_DEMO_MODE_REQUIRED');
        if (this.config.get<boolean>('LIVE_TRADING_ENABLED', false)) candidateReasons.push('UNIFIED_LEARNING_CANARY_REQUIRES_LIVE_DISABLED');
      }
      if (!dto.trainingSymbol || dto.trainingSymbol !== dto.symbol) candidateReasons.push('UNIFIED_LEARNING_CANARY_TRAINING_SYMBOL_MISMATCH');
      const riskModelVersion = (dto as Partial<AuthorizeRiskDto>).modelVersion;
      if (!dto.coordinatorBundleId || (riskModelVersion !== undefined && dto.coordinatorBundleId !== riskModelVersion)) candidateReasons.push('UNIFIED_LEARNING_CANARY_BUNDLE_ALIAS_MISMATCH');
      if (!dto.sourceModelVersionsHash) candidateReasons.push('UNIFIED_LEARNING_CANARY_SOURCE_MODELS_HASH_REQUIRED');
      if (!dto.decisionKey) candidateReasons.push('UNIFIED_LEARNING_CANARY_DECISION_KEY_REQUIRED');
      if (!dto.featureVectorHash) candidateReasons.push('UNIFIED_LEARNING_CANARY_FEATURE_VECTOR_HASH_REQUIRED');
      if (dto.stateVersion !== 'unified-market-v7') candidateReasons.push('UNIFIED_LEARNING_CANARY_STATE_VERSION_MISMATCH');
      if (dto.featureCount !== 242) candidateReasons.push('UNIFIED_LEARNING_CANARY_FEATURE_COUNT_MISMATCH');
      if (dto.trainingScopeContract !== 'single-symbol-supervised-v1') candidateReasons.push('UNIFIED_LEARNING_CANARY_TRAINING_SCOPE_MISMATCH');
    }
    const reasons = [...new Set([...decision.reasons, ...candidateReasons])];
    return reasons.length
      ? { allowed: false, reasons, severity: 'critical', recommended_action: 'block' }
      : decision;
  }

  async authorize(dto: AuthorizeRiskDto): Promise<AuthorizedRiskDecision> {
    const decision = await this.evaluate(dto);
    const reasons = [...decision.reasons];
    const configuredMode = this.config.get<string>('TRADING_MODE', 'demo').toLowerCase();
    if (dto.accountMode !== configuredMode) reasons.push('EXECUTION_ACCOUNT_MODE_MISMATCH');
    const now = new Date();
    const snapshotAt = new Date(dto.riskSnapshotTimestamp);
    const snapshotAgeSeconds = (now.getTime() - snapshotAt.getTime()) / 1_000;
    const maxSnapshotAgeSeconds = Math.max(
      1,
      this.config.get<number>('RISK_SNAPSHOT_MAX_AGE_SECONDS', 15)
    );
    if (!Number.isFinite(snapshotAgeSeconds)) reasons.push('RISK_SNAPSHOT_TIMESTAMP_INVALID');
    else if (snapshotAgeSeconds < -5) reasons.push('RISK_SNAPSHOT_CLOCK_INVALID');
    else if (snapshotAgeSeconds > maxSnapshotAgeSeconds) reasons.push('RISK_SNAPSHOT_STALE');
    if (reasons.length > 0) {
      return {
        allowed: false,
        reasons: [...new Set(reasons)],
        severity: 'critical',
        recommended_action: 'block'
      };
    }
    const { authorization } = createRiskAuthorization(
      dto,
      this.config.getOrThrow<string>('API_INTERNAL_SECRET'),
      now,
      this.config.get<number>('EXECUTION_AUTH_TTL_SECONDS', 30)
    );
    return { ...decision, authorization };
  }
}
@Controller('risk')
export class RiskController {
  constructor(private readonly risk: RiskService, private readonly config: ConfigService) {}

  private assertInternal(secret: string | undefined): void {
    const expected = this.config.getOrThrow<string>('API_INTERNAL_SECRET');
    const received = secret ?? '';
    if (received.length !== expected.length || !timingSafeEqual(Buffer.from(received), Buffer.from(expected))) {
      throw new ForbiddenException('INTERNAL_SECRET_REQUIRED');
    }
  }

  @Post('check')
  check(@Body() dto: CheckRiskDto): Promise<RiskDecision> {
    return this.risk.evaluate(dto);
  }

  @Post('authorize')
  authorize(
    @Body() dto: AuthorizeRiskDto,
    @Headers('x-internal-secret') secret?: string
  ): Promise<AuthorizedRiskDecision> {
    this.assertInternal(secret);
    return this.risk.authorize(dto);
  }
}
@Module({ imports: [RuntimeSettingsModule], controllers: [RiskController], providers: [RiskService], exports: [RiskService] })
export class RiskModule {}

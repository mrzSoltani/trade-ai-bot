import { Body, Controller, ForbiddenException, Headers, Injectable, Module, Post } from '@nestjs/common';
import { InjectModel } from '@nestjs/mongoose';
import type { Model } from 'mongoose';
import { ConfigService } from '@nestjs/config';
import { createHash, timingSafeEqual } from 'node:crypto';
import { createId } from '@forex-ai/utils';
import type { Signal } from '@forex-ai/shared-types';
import { ModelsModule } from '../database/models.module';
import { RuntimeSettingsModule } from '../settings/runtime-settings.module';
import { RuntimeSettingsService } from '../settings/runtime-settings.service';
import { sanitizeTradeFactorSnapshot } from '../reports/trade-learning-scorecard';
import { GenerateSignalDto } from './signal.dto';

const explicitTrue = (value: unknown): boolean => String(value ?? '').trim().toLowerCase() === 'true';
const stableCandidateSignalId = (decisionKey: string): string =>
  `ucand_${createHash('sha256').update(decisionKey).digest('hex').slice(0, 32)}`;
const stableLearningCanarySignalId = (decisionKey: string): string =>
  `ulcan_${createHash('sha256').update(decisionKey).digest('hex').slice(0, 32)}`;
const canonicalSourceVersions = (value: Record<string, string> | undefined): Record<string, string> | null => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const keys = Object.keys(value).sort();
  if (keys.join('\u001f') !== ['unified15m', 'unified30m', 'unified5m'].join('\u001f')) return null;
  if (keys.some((key) => typeof value[key] !== 'string' || !value[key]!.trim() || value[key]!.length > 200)) return null;
  return Object.fromEntries(keys.map((key) => [key, value[key]!.trim()]));
};

@Injectable()
export class SignalService {
  constructor(@InjectModel('Signal') private readonly signals: Model<Record<string, unknown>>, private readonly config: ConfigService, private readonly runtime: RuntimeSettingsService) {}
  async generate(dto: GenerateSignalDto): Promise<Signal> {
    // The supervised ensemble is the primary directional alpha. News/macro
    // and regime are context/gating inputs; riskScore is not allowed to create
    // direction and remains an execution constraint.
    const fastScalp = dto.strategy === 'fast_scalp';
    const rlDemo = dto.strategy === 'rl_demo';
    const unifiedCandidate = dto.strategy === 'unified_candidate';
    const learningCanary = dto.strategy === 'unified_learning_canary';
    const unifiedCoordinator = unifiedCandidate || learningCanary;
    const runtime = await this.runtime.values();
    const unifiedCandidateExecutionEnabled = typeof runtime.unifiedCandidateDemoExecutionEnabled === 'boolean'
      ? runtime.unifiedCandidateDemoExecutionEnabled === true
      : explicitTrue(this.config.get('UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED'));
    const fastScalpDemoExploration = fastScalp
      && dto.demoExploration === true
      && runtime.fastScalpDemoExplorationEnabled === true
      && this.config.get<string>('TRADING_MODE', 'demo') === 'demo'
      && !this.config.get<boolean>('LIVE_TRADING_ENABLED', false);
    const unifiedCandidatePaperExploration = unifiedCandidate
      && dto.demoExploration === true
      && explicitTrue(this.config.get('UNIFIED_CANDIDATE_PAPER_ENABLED'))
      && String(this.config.get('TRADING_MODE', 'demo')).toLowerCase() === 'demo'
      && !explicitTrue(this.config.get('LIVE_TRADING_ENABLED', false));
    const unifiedCandidateDemoDirect = unifiedCandidate
      && dto.demoExploration === true
      && explicitTrue(this.config.get('UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED'))
      && unifiedCandidateExecutionEnabled
      && String(this.config.get('TRADING_MODE', 'demo')).toLowerCase() === 'demo'
      && !explicitTrue(this.config.get('LIVE_TRADING_ENABLED', false))
      && explicitTrue(this.config.get('AUTO_TRADE_ENABLED'))
      && !explicitTrue(this.config.get('SIGNAL_ONLY_MODE', true));
    const unifiedCandidateResearchConfigured = unifiedCandidatePaperExploration || unifiedCandidateDemoDirect;
    const unifiedCandidateDemoExecutionConfigured = unifiedCandidateDemoDirect
      && unifiedCandidateExecutionEnabled;
    const learningCanaryConfigured = learningCanary
      && dto.demoExploration === true
      && explicitTrue(this.config.get('UNIFIED_LEARNING_CANARY_ENABLED'))
      && String(this.config.get('TRADING_MODE', 'demo')).toLowerCase() === 'demo'
      && !explicitTrue(this.config.get('LIVE_TRADING_ENABLED', false))
      && explicitTrue(this.config.get('AUTO_TRADE_ENABLED'))
      && !explicitTrue(this.config.get('SIGNAL_ONLY_MODE', true));
    const unifiedCandidateRejectedDemoExploration = unifiedCandidate
      && (dto.reasons ?? []).includes(
        'UNIFIED_CANDIDATE_REJECTED_DEMO_EXPLORATION'
      );
    const weightedScores = unifiedCoordinator ? [
      { value: dto.modelPredictionScore, weight: 1 }
    ] : fastScalp ? [
      { value: dto.modelPredictionScore, weight: .72 },
      { value: dto.technicalScore, weight: .18 },
      { value: dto.newsScore, weight: .05 },
      { value: dto.macroScore, weight: .02 },
      { value: dto.regimeScore, weight: .03 }
    ] : rlDemo ? [
      { value: dto.modelPredictionScore, weight: .80 },
      { value: dto.technicalScore, weight: .12 },
      { value: dto.newsScore, weight: .04 },
      { value: dto.macroScore, weight: .01 },
      { value: dto.regimeScore, weight: .03 }
    ] : [
      { value: dto.modelPredictionScore, weight: .55 },
      { value: dto.technicalScore, weight: .20 },
      { value: dto.newsScore, weight: .12 },
      { value: dto.macroScore, weight: .06 },
      { value: dto.regimeScore, weight: .07 }
    ];
    const finalScore = weightedScores.reduce((sum, score) => sum + (score.value * score.weight), 0);
    const reasons = [...(dto.reasons ?? [])];
    const directionalInputs = [dto.modelPredictionScore, dto.technicalScore, dto.newsScore].filter((score) => Math.abs(score) >= .2);
    const hasStrongConflict = directionalInputs.some((score) => score > 0) && directionalInputs.some((score) => score < 0);
    const modelNewsConflict = Math.abs(dto.modelPredictionScore) >= .2
      && Math.abs(dto.newsScore) >= .2
      && Math.sign(dto.modelPredictionScore) !== Math.sign(dto.newsScore);
    const directionThreshold = unifiedCoordinator ? 0 : fastScalp ? .12 : rlDemo ? .10 : .20;
    let direction: Signal['direction'] = finalScore > directionThreshold ? 'buy' : finalScore < -directionThreshold ? 'sell' : 'no_trade';
    if (unifiedCandidateRejectedDemoExploration) {
      direction = 'no_trade';
      reasons.push('UNIFIED_CANDIDATE_REJECTED_EXECUTION_FORBIDDEN');
    }
    if (hasStrongConflict) {
      if (unifiedCoordinator) { direction = 'wait'; reasons.push('CANDIDATE_CONTEXT_DIRECTION_CONFLICT'); }
      else if (fastScalpDemoExploration && !modelNewsConflict) reasons.push('DEMO_TECHNICAL_DISAGREEMENT_EXPLORATION');
      else { direction = 'wait'; reasons.push('DIRECTIONAL_COMPONENTS_CONFLICT'); }
    }
    if (dto.aiTradePermission === 'no_trade' || dto.aiTradePermission === 'alert_only') { direction = 'no_trade'; reasons.push('AI_PERMISSION_NOT_ELIGIBLE'); }
    if (dto.aiTradePermission === 'wait_for_confirmation') { direction = 'wait'; reasons.push('AI_CONFIRMATION_REQUIRED'); }
    const minimumSignalConfidence = fastScalp
      ? fastScalpDemoExploration
        ? this.config.get<number>('FAST_SCALP_DEMO_MIN_SIGNAL_CONFIDENCE', .45)
        : this.config.get<number>('FAST_SCALP_MIN_SIGNAL_CONFIDENCE', .58)
      : rlDemo
        ? this.config.get<number>('RL_DEMO_MIN_SIGNAL_CONFIDENCE', .22)
        : unifiedCoordinator
          ? 0
          : this.config.getOrThrow<number>('MIN_SIGNAL_CONFIDENCE');
    if (!unifiedCoordinator && dto.confidence < minimumSignalConfidence) { direction = 'no_trade'; reasons.push('SIGNAL_CONFIDENCE_TOO_LOW'); }
    if (unifiedCoordinator) {
      const directionalMass = dto.directionalMass;
      const conditionalConfidence = dto.conditionalConfidence;
      const unconditional = dto.unconditionalDirectionProbability;
      const evidenceComplete = typeof directionalMass === 'number'
        && Number.isFinite(directionalMass)
        && typeof conditionalConfidence === 'number'
        && Number.isFinite(conditionalConfidence)
        && typeof unconditional === 'number'
        && Number.isFinite(unconditional)
        && dto.confidenceBasis === 'unconditional_direction_probability';
      if (!(unifiedCandidateResearchConfigured || learningCanaryConfigured)) {
        direction = 'no_trade';
        reasons.push('CANDIDATE_RESEARCH_CONFIGURATION_BLOCKED');
      }
      if (!evidenceComplete
        || Math.abs(dto.confidence - Number(unconditional)) > 1e-9
        || Math.abs(Math.abs(dto.modelPredictionScore) - Number(unconditional)) > 1e-9) {
        direction = 'no_trade';
        reasons.push('CANDIDATE_CONFIDENCE_EVIDENCE_INVALID');
      }
      if (unifiedCandidateDemoExecutionConfigured && !dto.decisionKey) {
        direction = 'no_trade';
        reasons.push('CANDIDATE_DETERMINISTIC_DECISION_KEY_REQUIRED');
      }
      if (learningCanary) {
        const sourceVersions = canonicalSourceVersions(dto.sourceModelVersions);
        const computedSourceHash = sourceVersions
          ? createHash('sha256').update(JSON.stringify(sourceVersions)).digest('hex')
          : null;
        const lineageComplete = dto.trainingSymbol === dto.symbol.toUpperCase()
          && Boolean(dto.coordinatorBundleId)
          && Boolean(dto.decisionKey)
          && sourceVersions !== null
          && dto.sourceModelVersionsHash === computedSourceHash
          && /^[a-f0-9]{64}$/.test(dto.featureVectorHash ?? '')
          && dto.stateVersion === 'unified-market-v7'
          && dto.featureCount === 242
          && dto.trainingScopeContract === 'single-symbol-supervised-v1'
          && dto.experienceUse === 'explicit_tagged_experience_only';
        if (!lineageComplete) {
          direction = 'no_trade';
          reasons.push('UNIFIED_LEARNING_CANARY_LINEAGE_INVALID');
        }
      }
      const minimumMass = Math.max(0, Math.min(1, Number(this.config.get('UNIFIED_CANDIDATE_PAPER_MIN_DIRECTIONAL_MASS', .35))));
      const minimumConditional = Math.max(.5, Math.min(1, Number(this.config.get('UNIFIED_CANDIDATE_PAPER_MIN_CONDITIONAL_CONFIDENCE', .56))));
      const minimumMargin = Math.max(0, Math.min(1, Number(this.config.get('UNIFIED_CANDIDATE_PAPER_MIN_DIRECTIONAL_MARGIN', .03))));
      const directionalMargin = Math.abs((2 * Number(unconditional)) - Number(directionalMass));
      if (Number(directionalMass) < minimumMass) {
        direction = 'no_trade';
        reasons.push('CANDIDATE_DIRECTIONAL_MASS_BELOW_THRESHOLD');
      }
      if (Number(conditionalConfidence) < minimumConditional) {
        direction = 'no_trade';
        reasons.push('CANDIDATE_CONDITIONAL_CONFIDENCE_BELOW_THRESHOLD');
      }
      if (!Number.isFinite(directionalMargin) || directionalMargin < minimumMargin) {
        direction = 'no_trade';
        reasons.push('CANDIDATE_DIRECTIONAL_MARGIN_BELOW_THRESHOLD');
      }
    }
    const demoExplorationAllowed = fastScalpDemoExploration || unifiedCandidateResearchConfigured || learningCanaryConfigured;
    if (dto.demoExploration === true && !demoExplorationAllowed) { direction = 'no_trade'; reasons.push('DEMO_EXPLORATION_CONFIGURATION_BLOCKED'); }
    const signal: Signal = {
      signal_id: learningCanary && dto.decisionKey
        ? stableLearningCanarySignalId(dto.decisionKey)
        : unifiedCandidate && dto.decisionKey
          ? stableCandidateSignalId(dto.decisionKey)
          : createId(fastScalp ? 'fscalp' : unifiedCandidate ? 'ucand' : learningCanary ? 'ulcan' : 'sig'), symbol: dto.symbol, timeframe: dto.timeframe, timestamp: new Date().toISOString(), direction, confidence: dto.confidence,
      technical_score: dto.technicalScore, news_score: dto.newsScore, macro_score: dto.macroScore, regime_score: dto.regimeScore, risk_score: dto.riskScore, model_prediction_score: dto.modelPredictionScore, final_score: finalScore,
      risk_status: 'blocked', risk_block_reasons: unifiedCandidate && !unifiedCandidateDemoExecutionConfigured ? ['PAPER_ONLY_RISK_GUARD_BLOCKED'] : learningCanary && !learningCanaryConfigured ? ['LEARNING_CANARY_RISK_GUARD_BLOCKED'] : ['RISK_CHECK_REQUIRED'], reason: reasons, invalidation_conditions: ['Risk limits changed', 'Market regime changes', 'High impact news window'], source_model_versions: dto.sourceModelVersions ?? {}, strategy: dto.strategy,
      directional_mass: unifiedCoordinator ? dto.directionalMass : undefined,
      conditional_confidence: unifiedCoordinator ? dto.conditionalConfidence : undefined,
      unconditional_direction_probability: unifiedCoordinator ? dto.unconditionalDirectionProbability : undefined,
      confidence_basis: unifiedCoordinator ? dto.confidenceBasis : undefined
    };
    const factorSnapshotDirection = dto.factorSnapshot?.direction === 'sell' ? 'sell' : 'buy';
    const factorSnapshot = unifiedCoordinator && dto.factorSnapshot
      ? sanitizeTradeFactorSnapshot(dto.factorSnapshot, factorSnapshotDirection)
      : null;
    const document = { signalId: signal.signal_id, decisionKey: dto.decisionKey, symbol: signal.symbol, timeframe: signal.timeframe, strategy: signal.strategy, timestamp: new Date(signal.timestamp), direction: signal.direction, confidence: signal.confidence, technicalScore: signal.technical_score, newsScore: signal.news_score, macroScore: signal.macro_score, regimeScore: signal.regime_score, riskScore: signal.risk_score, modelPredictionScore: signal.model_prediction_score, finalScore: signal.final_score, riskStatus: signal.risk_status, riskBlockReasons: signal.risk_block_reasons, reason: signal.reason, invalidationConditions: signal.invalidation_conditions, sourceModelVersions: signal.source_model_versions, directionalMass: signal.directional_mass, conditionalConfidence: signal.conditional_confidence, unconditionalDirectionProbability: signal.unconditional_direction_probability, confidenceBasis: signal.confidence_basis, auditLineage: learningCanary ? { decisionKey: dto.decisionKey, factorSnapshot, lane: 'unified_learning_canary', source: 'rejected_model_demo_experience', modelPromotionEligible: false, approvedPerformanceEligible: false, qualityGatePassed: false, explorationOnly: true, automaticApprovalAllowed: false, trainingUse: 'explicit_tagged_experience_only', trainingSymbol: dto.trainingSymbol, coordinatorBundleId: dto.coordinatorBundleId, modelVersionSemantics: 'coordinator_bundle_alias', sourceModelVersions: dto.sourceModelVersions, sourceModelVersionsHash: dto.sourceModelVersionsHash, featureVectorHash: dto.featureVectorHash, stateVersion: dto.stateVersion, featureCount: dto.featureCount, trainingScopeContract: dto.trainingScopeContract, actualDemoAccountVerification: 'required_at_every_execution_boundary', riskGuardAllowed: learningCanaryConfigured, mt5OrderAllowed: learningCanaryConfigured, userFacingSignal: false, internalExecutionIntent: true } : unifiedCandidate ? { decisionKey: dto.decisionKey, factorSnapshot, lane: unifiedCandidateRejectedDemoExploration ? 'candidate_demo_rejected_exploration' : unifiedCandidateDemoExecutionConfigured ? 'candidate_demo_direct' : 'candidate_paper', source: 'unified_candidate_exploration', modelPromotionEligible: false, qualityGatePassed: !unifiedCandidateRejectedDemoExploration, rejectedExploration: unifiedCandidateRejectedDemoExploration, demoExecutionConfigured: unifiedCandidateDemoExecutionConfigured, actualDemoAccountVerification: 'required_at_mt5_boundary', riskGuardAllowed: unifiedCandidateDemoExecutionConfigured, mt5OrderAllowed: unifiedCandidateDemoExecutionConfigured, userFacingSignal: false, internalExecutionIntent: true } : undefined };
    if (dto.candleExecutionKey) {
      (document as Record<string, unknown>).candleExecutionKey = dto.candleExecutionKey;
    }
    if (unifiedCoordinator && dto.decisionKey) {
      await this.signals.updateOne({ signalId: signal.signal_id }, { $setOnInsert: document }, { upsert: true });
    } else {
      await this.signals.create(document);
    }
    return signal;
  }
}
@Controller('signals')
export class SignalsController {
  constructor(private readonly signals: SignalService, private readonly config: ConfigService) {}
  private assertInternal(secret: string | undefined): void {
    const expected = this.config.getOrThrow<string>('API_INTERNAL_SECRET');
    const received = secret ?? '';
    if (received.length !== expected.length || !timingSafeEqual(Buffer.from(received), Buffer.from(expected))) throw new ForbiddenException('INTERNAL_SECRET_REQUIRED');
  }
  @Post('generate') generate(@Body() dto: GenerateSignalDto, @Headers('x-internal-secret') secret?: string): Promise<Signal> {
    this.assertInternal(secret);
    return this.signals.generate(dto);
  }
}
@Module({ imports: [ModelsModule, RuntimeSettingsModule], controllers: [SignalsController], providers: [SignalService], exports: [SignalService] })
export class SignalsModule {}

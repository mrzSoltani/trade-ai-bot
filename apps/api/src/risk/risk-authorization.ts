import { createHash, createHmac, randomUUID } from 'node:crypto';
import type { AuthorizeRiskDto } from './risk.dto';

export const RISK_AUTHORIZATION_POLICY_VERSION = 'pretrade-risk-v3';

export interface RiskAuthorizationClaims {
  version: 1;
  policyVersion: typeof RISK_AUTHORIZATION_POLICY_VERSION;
  riskDecisionId: string;
  nonce: string;
  issuedAt: number;
  expiresAt: number;
  allowed: true;
  accountMode: 'demo' | 'live';
  actualIsDemo?: boolean;
  signalId: string;
  symbol: string;
  direction: 'buy' | 'sell';
  lot: number;
  entryPrice: number;
  stopLoss: number;
  takeProfit: number;
  confidence: number;
  modelVersion: string;
  modelStatus: string;
  strategy: string;
  trainingSymbol?: string;
  coordinatorBundleId?: string;
  sourceModelVersionsHash?: string;
  decisionKey?: string;
  featureVectorHash?: string;
  stateVersion?: string;
  featureCount?: number;
  trainingScopeContract?: string;
  executionComment: string;
  riskSnapshotTimestamp: string;
  requestHash: string;
}

export interface RiskAuthorization {
  token: string;
  executionId: string;
  riskDecisionId: string;
  policyVersion: typeof RISK_AUTHORIZATION_POLICY_VERSION;
  issuedAt: string;
  expiresAt: string;
  requestHash: string;
}

const boundRequest = (dto: AuthorizeRiskDto): Record<string, unknown> => ({
  executionId: dto.executionId,
  signalId: dto.signalId,
  accountMode: dto.accountMode,
  actualIsDemo: dto.actualIsDemo,
  symbol: dto.symbol,
  direction: dto.direction,
  lot: dto.lot,
  entryPrice: dto.entryPrice,
  stopLoss: dto.stopLoss,
  takeProfit: dto.takeProfit,
  confidence: dto.confidence,
  modelVersion: dto.modelVersion,
  modelStatus: dto.modelStatus,
  strategy: dto.strategy,
  trainingSymbol: dto.trainingSymbol,
  coordinatorBundleId: dto.coordinatorBundleId,
  sourceModelVersionsHash: dto.sourceModelVersionsHash,
  decisionKey: dto.decisionKey,
  featureVectorHash: dto.featureVectorHash,
  stateVersion: dto.stateVersion,
  featureCount: dto.featureCount,
  trainingScopeContract: dto.trainingScopeContract,
  executionComment: dto.executionComment,
  riskSnapshotTimestamp: dto.riskSnapshotTimestamp
});

export function createRiskAuthorization(
  dto: AuthorizeRiskDto,
  secret: string,
  now = new Date(),
  ttlSeconds = 30
): { authorization: RiskAuthorization; claims: RiskAuthorizationClaims } {
  const boundedTtl = Math.max(5, Math.min(60, Math.trunc(ttlSeconds)));
  const issuedAt = Math.trunc(now.getTime() / 1_000);
  const expiresAt = issuedAt + boundedTtl;
  const requestHash = createHash('sha256').update(JSON.stringify(boundRequest(dto))).digest('hex');
  const riskDecisionId = `risk_v1_${randomUUID()}`;
  const claims: RiskAuthorizationClaims = {
    version: 1,
    policyVersion: RISK_AUTHORIZATION_POLICY_VERSION,
    riskDecisionId,
    nonce: dto.executionId,
    issuedAt,
    expiresAt,
    allowed: true,
    accountMode: dto.accountMode,
    actualIsDemo: dto.actualIsDemo,
    signalId: dto.signalId,
    symbol: dto.symbol,
    direction: dto.direction,
    lot: dto.lot,
    entryPrice: dto.entryPrice,
    stopLoss: dto.stopLoss,
    takeProfit: dto.takeProfit,
    confidence: dto.confidence,
    modelVersion: dto.modelVersion,
    modelStatus: dto.modelStatus,
    strategy: dto.strategy,
    trainingSymbol: dto.trainingSymbol,
    coordinatorBundleId: dto.coordinatorBundleId,
    sourceModelVersionsHash: dto.sourceModelVersionsHash,
    decisionKey: dto.decisionKey,
    featureVectorHash: dto.featureVectorHash,
    stateVersion: dto.stateVersion,
    featureCount: dto.featureCount,
    trainingScopeContract: dto.trainingScopeContract,
    executionComment: dto.executionComment,
    riskSnapshotTimestamp: dto.riskSnapshotTimestamp,
    requestHash
  };
  const payload = Buffer.from(JSON.stringify(claims), 'utf8').toString('base64url');
  const signature = createHmac('sha256', secret).update(payload).digest('base64url');
  return {
    claims,
    authorization: {
      token: `${payload}.${signature}`,
      executionId: dto.executionId,
      riskDecisionId,
      policyVersion: RISK_AUTHORIZATION_POLICY_VERSION,
      issuedAt: new Date(issuedAt * 1_000).toISOString(),
      expiresAt: new Date(expiresAt * 1_000).toISOString(),
      requestHash
    }
  };
}

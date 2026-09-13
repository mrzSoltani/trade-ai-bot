import { createHash, randomUUID } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import path from 'node:path';
import {
  assertSpecialistShadowScope,
  specialistStatus,
  type SpecialistShadowStatus
} from './specialist-shadow-contract';
import {
  validateL2Snapshots,
  type L2Snapshot
} from './specialist-readiness';
import {
  FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION,
  NEXT_OPEN_FILL_POLICY
} from './bounded-expert-coordinator';
import {
  assertUnifiedSymbolAwareDataset,
  fetchUnifiedMarketDataset,
  UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
  UNIFIED_MARKET_FEATURE_COUNT,
  UNIFIED_STATE_VERSION,
  type UnifiedFetchedMarketDataset
} from './unified-market-training';
import {
  getUnifiedCurrentDecisionState,
  UNIFIED_CURRENT_COST_MODEL_VERSION
} from './unified-current-decision-state';
import { runJsonChildProcess } from './json-child-process';
import {
  attachHistoricalOpinions,
  mineCandlestickSharpContext,
  parseHistoricalOpinionEnvelope,
  summarizeCandlestickSharpContext,
  type CandlestickSharpContext,
  type HistoricalOpinionEnvelope
} from './candlestick-sharp-context';

type RawCandle = {
  timestamp?: unknown;
  sourceTimestamp?: unknown;
  open?: unknown;
  high?: unknown;
  low?: unknown;
  close?: unknown;
  tickVolume?: unknown;
  spread?: unknown;
};
type CandleResponse = { candles?: RawCandle[] } | RawCandle[];

export type SpecialistCandleHistory = {
  symbol: string;
  sourceStartPosition?: number;
  timestamps: string[];
  opens: number[];
  highs: number[];
  lows: number[];
  closes: number[];
  tickVolumes: number[];
  spreads: number[];
};

export const SPECIALIST_DECISION_CONTRACT_VERSION =
  'unified-exact-first-passage-decision-v1' as const;
export const SPECIALIST_COST_MODEL_VERSION =
  UNIFIED_CURRENT_COST_MODEL_VERSION;
export const SPECIALIST_FEATURE_LINEAGE_CONTRACT_VERSION =
  'heterogeneous-expert-feature-lineage-v1' as const;
export const VISION_UNIFIED_SUPERVISION_CONTRACT_VERSION =
  'vision-unified-supervision-v1' as const;
export const VISION_LEGACY_PORTABLE_ARTIFACT_CONTRACT_VERSION =
  'vision-portable-patch-ridge-v1' as const;
export const VISION_TRAINABLE_PORTABLE_ARTIFACT_CONTRACT_VERSION =
  'vision-portable-tiny-vit-numpy-v2' as const;
export const VISION_SUPERVISION_CHECKSUM_CONTRACT_VERSION =
  'vision-supervision-sha256-f64be-v1' as const;

export type VisionUnifiedSupervisionRow = {
  sourceWindowId: string;
  unifiedSourceWindowId: string;
  sourceWindowTemporalRole: 'recent_regime' | 'historical_replay' | null;
  decisionTimestamp: string;
  labelMaturityAt: string;
  labelDirection: -1 | 0 | 1;
  longReturn: number;
  shortReturn: number;
  transactionCost: number;
  riskDistance: number;
  targetDistance: number;
  minimumRiskReward: number;
  price: number;
  features: number[];
};

export type VisionUnifiedSupervision = {
  contractVersion: typeof VISION_UNIFIED_SUPERVISION_CONTRACT_VERSION;
  supervisionChecksumContractVersion: typeof VISION_SUPERVISION_CHECKSUM_CONTRACT_VERSION;
  trainingScopeContract: 'single-symbol-supervised-v1';
  trainingSymbol: string;
  stateVersion: typeof UNIFIED_STATE_VERSION;
  featureSetVersion: typeof UNIFIED_STATE_VERSION;
  featureCount: typeof UNIFIED_MARKET_FEATURE_COUNT;
  featureNames: string[];
  datasetVersion: string;
  manifestId: string;
  labelContractVersion: typeof UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION;
  fillPolicy: typeof NEXT_OPEN_FILL_POLICY;
  costModelVersion: typeof SPECIALIST_COST_MODEL_VERSION;
  horizonMinutes: 5;
  maturedRowsOnly: true;
  maturityPolicy: 'decision_timestamp_plus_full_horizon_v1';
  sourceWindowContract: 'specialist_ohlcv_window_joined_to_unified_label_by_exact_decision_timestamp_v1';
  rows: VisionUnifiedSupervisionRow[];
  supervisionChecksum: string;
};

export type VisionUnifiedSupervisionResult = {
  supervision: VisionUnifiedSupervision | null;
  blockers: string[];
};

/** Keep the 242-vector only in sharp-event context rows, not every Python fit row. */
export function compactVisionUnifiedSupervision(
  supervision: VisionUnifiedSupervision
): Record<string, unknown> {
  const { supervisionChecksum: _checksum, rows, ...header } = supervision;
  const compactRows = rows.map(({
    features: _features,
    price: _price,
    sourceWindowTemporalRole: _temporalRole,
    ...row
  }) => row);
  const payload = { ...header, rows: compactRows };
  return {
    ...payload,
    supervisionChecksum: visionUnifiedSupervisionChecksum(payload)
  };
}

/**
 * Exact market-decision geometry shared with the Unified coordinator.
 * `coordinatorStateVersion` is provenance only: a specialist never claims its
 * heterogeneous feature vector is the Unified coordinator feature state.
 */
export type SpecialistDecisionContract = {
  contractVersion: typeof SPECIALIST_DECISION_CONTRACT_VERSION;
  symbol: string;
  timeframe: 'M1';
  timestamp: string;
  horizonMinutes: 5 | 15 | 30;
  labelContractVersion: typeof UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION;
  fillPolicy: typeof NEXT_OPEN_FILL_POLICY;
  costModelVersion: typeof SPECIALIST_COST_MODEL_VERSION;
  feedbackContractVersion: typeof FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION;
  feedbackMaturityAt: string;
  decisionPrice: number;
  riskDistance: number;
  targetDistance: number;
  transactionCost: number;
  minimumRiskReward: number;
  coordinatorStateVersion: string;
  coordinatorFeatureSetVersion: string;
  datasetVersion: string;
  manifestId: string;
};

export type SpecialistShadowSnapshot = {
  schemaVersion: 'specialist-shadow-snapshot-v1';
  generatedAt: string;
  stage: 'research_shadow';
  executionAllowed: false;
  fit: {
    contractVersion: 'specialist-input-fingerprint-v1';
    inputFingerprint: string;
    action: 'fit' | 'skipped_unchanged';
    reason: 'INPUT_CHANGED_OR_NO_CHECKPOINT' | 'EXACT_INPUT_FINGERPRINT_UNCHANGED';
    previousGeneratedAt: string | null;
  };
  outputs: SpecialistShadowStatus[];
  summary: {
    predicted: number;
    ready: number;
    blocked: number;
    failed: number;
    predictionsRecorded: number;
    predictionsUnchanged?: number;
  };
};

export type SpecialistCurrentInferenceResult = {
  contractVersion: 'specialist-current-inference-v1';
  generatedAt: string;
  sourceSnapshotGeneratedAt: string | null;
  stage: 'research_shadow';
  executionAllowed: false;
  outputs: SpecialistShadowStatus[];
  summary: {
    artifacts: number;
    predicted: number;
    blocked: number;
    failed: number;
    predictionsRecorded: number;
    predictionsUnchanged: number;
    reasons: string[];
  };
};

export type SpecialistOperationalSummary = {
  algorithm: string;
  symbols: string[];
  blockers: string[];
  predicted: number;
  ready: number;
  blocked: number;
  failed: number;
};

export type CandlestickSharpOperationalMetrics = {
  sharpContextAvailable: true;
  sharpContextRows: number;
  sharpJoinedSamples: number;
  sharpContinuation: number;
  sharpReversal: number;
  sharpTrap: number;
  sharpStalled: number;
  opinionRequestedEvents: number;
  opinionAvailableEvents: number;
  opinionMissingEvents: number;
  opinionCount: number;
  opinionDecisionAvailable: number;
  opinionJoinedAfterDecisionWithin60s: number;
  opinionCoverageRate: number;
  opinionAssociationOnly: true;
  sharpExecutionAllowed: false;
};

const nonnegativeInteger = (value: unknown): number | null =>
  typeof value === 'number' && Number.isInteger(value) && value >= 0 ? value : null;

/** Bounded heartbeat projection; full episode rows never enter agent telemetry. */
export function summarizeCandlestickSharpOperationalMetrics(
  outputs: readonly SpecialistShadowStatus[]
): CandlestickSharpOperationalMetrics | null {
  const totals = {
    rows: 0, joined: 0, continuation: 0, reversal: 0, trap: 0, stalled: 0,
    requested: 0, available: 0, missing: 0, opinions: 0,
    decisionAvailable: 0, afterDecision: 0
  };
  let accepted = 0;
  for (const output of outputs) {
    if (output.algorithm !== 'candlestick_vision') continue;
    const evidence = record(output.trainingEvidence);
    const sharp = record(evidence.sharpMoveContext);
    const artifactLineage = record(output.artifactLineage);
    const outcomes = record(sharp.outcomes);
    const coverage = record(sharp.opinionCoverage);
    const values = {
      rows: nonnegativeInteger(sharp.rows),
      continuation: nonnegativeInteger(outcomes.continuation),
      reversal: nonnegativeInteger(outcomes.reversal),
      trap: nonnegativeInteger(outcomes.trap),
      stalled: nonnegativeInteger(outcomes.stalled),
      requested: nonnegativeInteger(coverage.requestedEvents),
      available: nonnegativeInteger(coverage.availableEvents),
      missing: nonnegativeInteger(coverage.missingEvents),
      opinions: nonnegativeInteger(coverage.opinions),
      decisionAvailable: nonnegativeInteger(coverage.decisionAvailable),
      afterDecision: nonnegativeInteger(coverage.joinedAfterDecisionWithin60s)
    };
    if (
      sharp.contractVersion !== 'candlestick-vision-sharp-context-v1'
      || typeof sharp.contextChecksum !== 'string'
      || !/^[a-f0-9]{64}$/.test(sharp.contextChecksum)
      || (typeof artifactLineage.sharpContextChecksum === 'string'
        && artifactLineage.sharpContextChecksum !== sharp.contextChecksum)
      || sharp.associationOnly !== true || sharp.executionAuthority !== false
      || Object.values(values).some((value) => value === null)
      || values.rows !== values.continuation! + values.reversal! + values.trap! + values.stalled!
      || values.requested !== values.available! + values.missing!
      || values.opinions !== values.decisionAvailable! + values.afterDecision!
    ) continue;
    const pythonEvidence = record(output.trainingEvidence);
    const joined = nonnegativeInteger(pythonEvidence.sharpEpisodeJoinedSamples) ?? 0;
    totals.rows += values.rows!;
    totals.joined += joined;
    totals.continuation += values.continuation!;
    totals.reversal += values.reversal!;
    totals.trap += values.trap!;
    totals.stalled += values.stalled!;
    totals.requested += values.requested!;
    totals.available += values.available!;
    totals.missing += values.missing!;
    totals.opinions += values.opinions!;
    totals.decisionAvailable += values.decisionAvailable!;
    totals.afterDecision += values.afterDecision!;
    accepted += 1;
  }
  if (accepted === 0) return null;
  return {
    sharpContextAvailable: true,
    sharpContextRows: totals.rows,
    sharpJoinedSamples: totals.joined,
    sharpContinuation: totals.continuation,
    sharpReversal: totals.reversal,
    sharpTrap: totals.trap,
    sharpStalled: totals.stalled,
    opinionRequestedEvents: totals.requested,
    opinionAvailableEvents: totals.available,
    opinionMissingEvents: totals.missing,
    opinionCount: totals.opinions,
    opinionDecisionAvailable: totals.decisionAvailable,
    opinionJoinedAfterDecisionWithin60s: totals.afterDecision,
    opinionCoverageRate: totals.requested > 0 ? totals.available / totals.requested : 0,
    opinionAssociationOnly: true,
    sharpExecutionAllowed: false
  };
}

export function summarizeSpecialistOutputs(
  outputs: readonly SpecialistShadowStatus[]
): SpecialistOperationalSummary[] {
  const grouped = new Map<string, SpecialistOperationalSummary>();
  for (const output of outputs) {
    const algorithm = String(output.algorithm || 'unknown_specialist');
    const current = grouped.get(algorithm) ?? {
      algorithm,
      symbols: [],
      blockers: [],
      predicted: 0,
      ready: 0,
      blocked: 0,
      failed: 0
    };
    if (typeof output.symbol === 'string' && output.symbol.trim()) {
      current.symbols.push(output.symbol.trim().toUpperCase());
    }
    current.blockers.push(...(output.readiness?.blockers ?? []));
    if (output.status === 'predicted') current.predicted += 1;
    else if (output.status === 'ready') current.ready += 1;
    else if (output.status === 'blocked') current.blocked += 1;
    else if (output.status === 'failed') current.failed += 1;
    grouped.set(algorithm, current);
  }
  return [...grouped.values()].map((summary) => ({
    ...summary,
    symbols: [...new Set(summary.symbols)].sort(),
    blockers: [...new Set(summary.blockers)].slice(0, 12)
  }));
}

const root = (): string => path.resolve(__dirname, '..', '..', '..');
const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const tradingBase = (): string => (process.env.TRADING_ENGINE_URL ?? 'http://localhost:5002').replace(/\/$/, '');
const internalSecret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const finite = (value: unknown): number | null => {
  if (value === null || value === undefined || value === '' || typeof value === 'boolean') return null;
  const parsed = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(parsed) ? parsed : null;
};
const record = (value: unknown): Record<string, unknown> =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};
const exactContractText = (value: unknown, maximum = 240): string | null => {
  const text = String(value ?? '').trim();
  return text
    && text.length <= maximum
    && /^[A-Za-z0-9_.:+/-]+$/.test(text)
    ? text
    : null;
};
const exactIso = (value: unknown): string | null => {
  const parsed = new Date(String(value ?? ''));
  return Number.isFinite(parsed.getTime()) ? parsed.toISOString() : null;
};
const timestamp = (value: unknown): number | null => {
  if (typeof value === 'number' && Number.isFinite(value)) {
    const parsed = Math.abs(value) < 100_000_000_000 ? value * 1_000 : value;
    return Number.isFinite(parsed) && parsed > 0 ? parsed : null;
  }
  if (typeof value !== 'string' || !value.trim()) return null;
  const numeric = Number(value);
  if (Number.isFinite(numeric) && /^\d+(?:\.\d+)?$/.test(value.trim())) {
    const parsed = Math.abs(numeric) < 100_000_000_000 ? numeric * 1_000 : numeric;
    return parsed > 0 ? parsed : null;
  }
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) ? parsed : null;
};
export function validateSpecialistDecisionContract(
  value: SpecialistDecisionContract,
  expected: { symbol: string; timestamp: string; horizonMinutes: number }
): boolean {
  const expectedTimestamp = exactIso(expected.timestamp);
  const maturityAt = exactIso(value.feedbackMaturityAt);
  const decisionAt = exactIso(value.timestamp);
  const expectedMaturity = decisionAt
    ? new Date(Date.parse(decisionAt) + value.horizonMinutes * 60_000).toISOString()
    : null;
  return value.contractVersion === SPECIALIST_DECISION_CONTRACT_VERSION
    && value.symbol === expected.symbol.trim().toUpperCase()
    && value.timeframe === 'M1'
    && decisionAt !== null
    && decisionAt === expectedTimestamp
    && (value.horizonMinutes === 5
      || value.horizonMinutes === 15
      || value.horizonMinutes === 30)
    && value.horizonMinutes === expected.horizonMinutes
    && value.labelContractVersion === UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION
    && value.fillPolicy === NEXT_OPEN_FILL_POLICY
    && value.costModelVersion === SPECIALIST_COST_MODEL_VERSION
    && value.feedbackContractVersion === FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION
    && maturityAt === expectedMaturity
    && Number.isFinite(value.decisionPrice)
    && value.decisionPrice > 0
    && Number.isFinite(value.riskDistance)
    && value.riskDistance > 0
    && Number.isFinite(value.targetDistance)
    && value.targetDistance >= value.riskDistance * value.minimumRiskReward
    && Number.isFinite(value.transactionCost)
    && value.transactionCost >= 0
    && Number.isFinite(value.minimumRiskReward)
    && value.minimumRiskReward >= 2
    && exactContractText(value.coordinatorStateVersion) !== null
    && exactContractText(value.coordinatorFeatureSetVersion) !== null
    && exactContractText(value.datasetVersion) !== null
    && exactContractText(value.manifestId) !== null;
}

export function prepareSpecialistCandleHistory(
  symbol: string,
  input: readonly RawCandle[]
): SpecialistCandleHistory | null {
  const parsed = input.flatMap((row) => {
    const sourceAt = timestamp(row.sourceTimestamp);
    const rawAt = timestamp(row.timestamp);
    if (
      sourceAt !== null
      && rawAt !== null
      && Math.abs(sourceAt - rawAt) > 1_000
    ) return [];
    const at = sourceAt ?? rawAt;
    const open = finite(row.open);
    const high = finite(row.high);
    const low = finite(row.low);
    const close = finite(row.close);
    const tickVolume = finite(row.tickVolume);
    const spread = finite(row.spread) ?? 0;
    if (
      at === null || open === null || high === null || low === null || close === null
      || tickVolume === null || open <= 0 || low <= 0 || close <= 0
      || high < Math.max(open, close) || low > Math.min(open, close)
      || tickVolume < 0 || spread < 0
    ) return [];
    return [{ at, open, high, low, close, tickVolume, spread }];
  }).sort((left, right) => left.at - right.at);
  if (parsed.length < 96) return null;
  for (let index = 1; index < parsed.length; index += 1) {
    if (parsed[index]!.at <= parsed[index - 1]!.at) return null;
  }
  return {
    symbol: symbol.trim().toUpperCase(),
    timestamps: parsed.map((row) => new Date(row.at).toISOString()),
    opens: parsed.map((row) => row.open),
    highs: parsed.map((row) => row.high),
    lows: parsed.map((row) => row.low),
    closes: parsed.map((row) => row.close),
    tickVolumes: parsed.map((row) => row.tickVolume),
    spreads: parsed.map((row) => row.spread)
  };
}

async function fetchHistory(
  symbol: string,
  limit: number,
  startPosition = 0
): Promise<SpecialistCandleHistory | null> {
  const response = await fetch(
    `${tradingBase()}/candles?symbol=${encodeURIComponent(symbol)}&timeframe=M1&limit=${limit}&include_current=false&start_pos=${Math.max(0, Math.trunc(startPosition))}`,
    { signal: AbortSignal.timeout(90_000) }
  );
  if (!response.ok) return null;
  const payload = await response.json().catch(() => null) as CandleResponse | null;
  const rows = Array.isArray(payload)
    ? payload
    : Array.isArray(payload?.candles)
      ? payload.candles
      : [];
  const history = prepareSpecialistCandleHistory(symbol, rows);
  return history ? { ...history, sourceStartPosition: startPosition } : null;
}

async function fetchHistoricalPrequentialOpinions(
  symbol: string,
  timestamps: string[]
): Promise<HistoricalOpinionEnvelope> {
  const response = await fetch(
    `${apiBase()}/v1/models/predictions/historical-prequential-opinions`,
    {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'x-internal-secret': internalSecret()
      },
      body: JSON.stringify({ symbol, timestamps }),
      signal: AbortSignal.timeout(20_000)
    }
  );
  const envelope = record(await response.json().catch(() => null));
  if (!response.ok || envelope.success === false) {
    throw new Error('HISTORICAL_PREQUENTIAL_OPINIONS_FETCH_FAILED');
  }
  return parseHistoricalOpinionEnvelope(
    envelope.data ?? envelope,
    symbol,
    timestamps
  );
}

/**
 * Resolve the exact point-in-time row used by the Unified decision clock.
 * Absence or any contract drift returns null; callers must fail closed rather
 * than estimate a fill, risk distance, label, cost, or maturity timestamp.
 */
async function fetchSpecialistDecisionContract(
  symbol: string,
  decisionTimestamp: string,
  horizonMinutes: number,
  waitTimeoutMs = 90_000
): Promise<SpecialistDecisionContract | null> {
  if (![5, 15, 30].includes(horizonMinutes)) return null;
  const normalizedTimestamp = exactIso(decisionTimestamp);
  if (!normalizedTimestamp) return null;
  const state = await getUnifiedCurrentDecisionState(
    symbol,
    horizonMinutes as 5 | 15 | 30,
    normalizedTimestamp,
    { waitTimeoutMs }
  );
  if (!state) return null;
  const candidate: SpecialistDecisionContract = {
    contractVersion: SPECIALIST_DECISION_CONTRACT_VERSION,
    symbol: symbol.trim().toUpperCase(),
    timeframe: 'M1',
    timestamp: state.timestamp,
    horizonMinutes: horizonMinutes as 5 | 15 | 30,
    labelContractVersion: UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
    fillPolicy: NEXT_OPEN_FILL_POLICY,
    costModelVersion: SPECIALIST_COST_MODEL_VERSION,
    feedbackContractVersion: FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION,
    feedbackMaturityAt: state.feedbackMaturityAt,
    decisionPrice: state.decisionPrice,
    riskDistance: state.riskDistance,
    targetDistance: state.targetDistance,
    transactionCost: state.transactionCost,
    minimumRiskReward: state.minimumRiskReward,
    coordinatorStateVersion: state.stateVersion,
    coordinatorFeatureSetVersion: state.featureSetVersion,
    datasetVersion: state.datasetVersion,
    manifestId: state.manifestId
  };
  return validateSpecialistDecisionContract(candidate, {
    symbol,
    timestamp: state.timestamp,
    horizonMinutes
  }) ? candidate : null;
}

/**
 * Remove every candle newer than the Unified event candle. A specialist may
 * keep its heterogeneous features, but it must not see even one bar beyond
 * the exact coordinator decision timestamp whose feedback contract it uses.
 */
export function alignSpecialistHistoryToDecisionContract(
  history: SpecialistCandleHistory,
  decisionContract: SpecialistDecisionContract
): SpecialistCandleHistory | null {
  if (history.symbol !== decisionContract.symbol) return null;
  return alignSpecialistHistoryToDecisionTimestamp(
    history,
    decisionContract.timestamp
  );
}

function alignSpecialistHistoryToDecisionTimestamp(
  history: SpecialistCandleHistory,
  decisionTimestamp: string
): SpecialistCandleHistory | null {
  const decisionAt = timestamp(decisionTimestamp);
  if (decisionAt === null) return null;
  const eventAt = decisionAt - 60_000;
  const matches = history.timestamps.flatMap((value, index) =>
    timestamp(value) === eventAt ? [index] : []
  );
  if (matches.length !== 1 || matches[0]! < 95) return null;
  const end = matches[0]! + 1;
  return {
    ...history,
    timestamps: history.timestamps.slice(0, end),
    opens: history.opens.slice(0, end),
    highs: history.highs.slice(0, end),
    lows: history.lows.slice(0, end),
    closes: history.closes.slice(0, end),
    tickVolumes: history.tickVolumes.slice(0, end),
    spreads: history.spreads.slice(0, end)
  };
}

type SpecialistAlignedDecisionState = {
  timestamp: string;
  histories: SpecialistCandleHistory[];
  contracts: Map<string, SpecialistDecisionContract>;
};

/**
 * Resolve one exact clock shared by every requested symbol. This is required
 * by Cross-Asset GNN and also gives Diffusion/Vision the same audit join key.
 * The lookup monotonically walks backward through real Unified rows until all
 * symbols meet; no timestamp, fill, cost or risk geometry is synthesized.
 */
async function resolveAlignedSpecialistDecisionState(
  histories: readonly SpecialistCandleHistory[],
  resolveContract: SpecialistShadowDependencies['decisionContract'],
  horizonMinutes: 5 | 15 | 30
): Promise<SpecialistAlignedDecisionState | null> {
  if (!histories.length) return null;
  const upperBounds = histories.flatMap((history) => {
    const endAt = historyEndAt(history);
    return endAt === null
      ? []
      : [[history.symbol, new Date(endAt + 60_000).toISOString()] as const];
  });
  if (upperBounds.length !== histories.length) return null;
  let commonTimestamp = upperBounds.reduce((oldest, [, value]) =>
    Date.parse(value) < Date.parse(oldest) ? value : oldest,
  upperBounds[0]![1]);
  for (let round = 0; round <= histories.length + 1; round += 1) {
    const resolved = await Promise.all(histories.map(async (history) => {
      const upperBound = upperBounds.find(([symbol]) => symbol === history.symbol)?.[1];
      const requested = upperBound && Date.parse(upperBound) < Date.parse(commonTimestamp)
        ? upperBound
        : commonTimestamp;
      const contract = await resolveContract(
        history.symbol,
        requested,
        horizonMinutes
      );
      if (!contract || !validateSpecialistDecisionContract(contract, {
        symbol: history.symbol,
        timestamp: contract.timestamp,
        horizonMinutes
      }) || Date.parse(contract.timestamp) > Date.parse(requested)) return null;
      return contract;
    }));
    if (resolved.some((contract) => contract === null)) return null;
    const contracts = resolved as SpecialistDecisionContract[];
    const nextTimestamp = contracts.reduce((oldest, contract) =>
      Date.parse(contract.timestamp) < Date.parse(oldest)
        ? contract.timestamp
        : oldest,
    contracts[0]!.timestamp);
    if (contracts.every((contract) => contract.timestamp === nextTimestamp)) {
      const aligned = histories.map((history) => {
        const contract = contracts.find((item) => item.symbol === history.symbol);
        return contract
          ? alignSpecialistHistoryToDecisionContract(history, contract)
          : null;
      });
      if (aligned.some((history) => history === null)) return null;
      return {
        timestamp: nextTimestamp,
        histories: aligned as SpecialistCandleHistory[],
        contracts: new Map(contracts.map((contract) => [
          contract.symbol,
          contract
        ]))
      };
    }
    if (Date.parse(nextTimestamp) >= Date.parse(commonTimestamp)) return null;
    commonTimestamp = nextTimestamp;
  }
  return null;
}

export function specialistHistoryWindowOffsets(
  historyBars: number,
  windowBars: number,
  windowCount: number
): number[] {
  const history = Math.max(1, Math.floor(historyBars));
  const size = Math.max(1, Math.min(history, Math.floor(windowBars)));
  const count = Math.max(1, Math.min(8, Math.floor(windowCount)));
  const maximumOffset = Math.max(0, history - size);
  if (count === 1 || maximumOffset === 0) return [0];
  // Probe a guaranteed recent non-overlapping ladder as well as the deepest
  // requested replay points.  A broker with only partial backfill must not
  // return two distant windows while seven perfectly usable recent windows
  // are silently skipped.
  const recent = Array.from(
    { length: count },
    (_, index) => Math.min(maximumOffset, index * size)
  );
  const deep = Array.from(
    { length: count },
    (_, index) => Math.round(index * maximumOffset / (count - 1))
  );
  return [...new Set([...recent, ...deep])].sort((left, right) => left - right);
}

export function selectSpecialistHistoryWindows(
  windows: readonly SpecialistCandleHistory[],
  maximumWindows: number
): SpecialistCandleHistory[] {
  const limit = Math.max(1, Math.min(8, Math.trunc(maximumWindows)));
  const unique: SpecialistCandleHistory[] = [];
  const seenClocks = new Set<string>();
  for (const window of [...windows].sort((left, right) =>
    (left.sourceStartPosition ?? 0) - (right.sourceStartPosition ?? 0))) {
    if (window.timestamps.length < 96) continue;
    // Any overlap would let the same decision/target leak into two temporal
    // roles. Reject that candidate window rather than deduplicating labels
    // after the split.
    if (window.timestamps.some((clock) => seenClocks.has(clock))) continue;
    unique.push(window);
    window.timestamps.forEach((clock) => seenClocks.add(clock));
  }
  if (unique.length <= limit) return unique;
  const selected = [...new Set(Array.from(
    { length: limit },
    (_, index) => Math.round(index * (unique.length - 1) / (limit - 1))
  ))].map((index) => unique[index]!);
  return selected;
}

async function runSpecialistCli(
  payload: Record<string, unknown>,
  expectedAlgorithm: 'diffusion_scenarios' | 'cross_asset_gnn' | 'candlestick_vision'
): Promise<SpecialistShadowStatus> {
  const projectRoot = root();
  const python = process.env.PYTHON_EXECUTABLE
    ?? path.join(projectRoot, '.venv312', 'Scripts', 'python.exe');
  const workingDirectory = path.join(projectRoot, 'services', 'specialist-models');
  if (!existsSync(python)) {
    return Promise.resolve(specialistStatus(
      expectedAlgorithm,
      'blocked',
      ['SPECIALIST_PYTHON_RUNTIME_NOT_FOUND']
    ));
  }
  const trainingTimeoutSeconds = Math.max(
    180,
    Math.min(
      3_600,
      Number.parseInt(process.env.SPECIALIST_TRAINING_CLI_TIMEOUT_SECONDS ?? '1800', 10)
        || 1_800
    )
  );
  const result = await runJsonChildProcess({
    command: python,
    args: ['-m', 'app.cli'],
    cwd: workingDirectory,
    env: { ...process.env, PYTHONUNBUFFERED: '1' },
    payload,
    timeoutMs: trainingTimeoutSeconds * 1_000
  });
  if (result.timedOut) {
    return specialistStatus(expectedAlgorithm, 'failed', ['SPECIALIST_CPU_JOB_TIMEOUT']);
  }
  try {
    const parsed = JSON.parse(result.stdout) as unknown;
    assertSpecialistShadowScope(parsed, expectedAlgorithm);
    return parsed;
  } catch {
    const compact = (value: string, fallback: string): string => {
      const sanitized = value
        .replace(/[\r\n\t]+/g, ' ')
        .replace(/[^\x20-\x7e]/g, '?')
        .trim();
      return (sanitized || fallback).slice(-240);
    };
    throw new Error(
      `SPECIALIST_CLI_${expectedAlgorithm.toUpperCase()}_${result.code ?? 'UNKNOWN'}`
      + `:SIGNAL_${result.signal ?? 'NONE'}`
      + `:STDOUT_${compact(result.stdout, 'EMPTY')}`
      + `:STDERR_${compact(result.stderr, 'EMPTY')}`
    );
  }
}

const runDiffusionCli = (payload: Record<string, unknown>): Promise<SpecialistShadowStatus> =>
  runSpecialistCli(payload, 'diffusion_scenarios');
const runGnnCli = (payload: Record<string, unknown>): Promise<SpecialistShadowStatus> =>
  runSpecialistCli(payload, 'cross_asset_gnn');
const runVisionCli = (payload: Record<string, unknown>): Promise<SpecialistShadowStatus> =>
  runSpecialistCli(payload, 'candlestick_vision');

async function runSpecialistStableInferenceCli(
  payload: Record<string, unknown>
): Promise<SpecialistShadowStatus[]> {
  const projectRoot = root();
  const python = process.env.PYTHON_EXECUTABLE
    ?? path.join(projectRoot, '.venv312', 'Scripts', 'python.exe');
  const workingDirectory = path.join(projectRoot, 'services', 'specialist-models');
  if (!existsSync(python)) {
    return Promise.reject(new Error('SPECIALIST_PYTHON_RUNTIME_NOT_FOUND'));
  }
  const configuredTimeout = Number.parseInt(
    process.env.SPECIALIST_CURRENT_INFERENCE_TIMEOUT_SECONDS ?? '20',
    10
  );
  const result = await runJsonChildProcess({
    command: python,
    args: ['-m', 'app.cli'],
    cwd: workingDirectory,
    // This is a tiny current-row advisory calculation, not a fit.  Giving its
    // NumPy import a BLAS/OpenMP pool made cold starts contend with the active
    // research trainer and routinely consume the entire 20-second budget.
    // One native thread is both faster under contention and keeps the live
    // coordinator's CPU available.
    env: {
      ...process.env,
      PYTHONUNBUFFERED: '1',
      OMP_NUM_THREADS: '1',
      MKL_NUM_THREADS: '1',
      OPENBLAS_NUM_THREADS: '1',
      NUMEXPR_NUM_THREADS: '1',
      VECLIB_MAXIMUM_THREADS: '1',
      BLIS_NUM_THREADS: '1'
    },
    payload,
    timeoutMs: Math.max(10, Math.min(45, configuredTimeout || 20)) * 1_000
  });
  if (result.timedOut) {
    return specialistCurrentInferenceDeferredOutputs(payload);
  }
  try {
    const envelope = record(JSON.parse(result.stdout) as unknown);
    if (
      result.code !== 0
      || envelope.contractVersion !== 'specialist-stable-inference-bundle-v1'
      || envelope.stage !== 'research_shadow'
      || envelope.researchOnly !== true
      || envelope.shadowOnly !== true
      || envelope.executionAllowed !== false
      || finite(envelope.effectiveDecisionWeight) !== 0
      || !Array.isArray(envelope.outputs)
    ) throw new Error('SPECIALIST_CURRENT_INFERENCE_ENVELOPE_INVALID');
    const outputs = envelope.outputs as SpecialistShadowStatus[];
    outputs.forEach((output) => assertSpecialistShadowScope(output));
    return outputs;
  } catch {
    throw new Error(
      `SPECIALIST_CURRENT_INFERENCE_CLI_${result.code ?? 'UNKNOWN'}:${result.stderr.slice(-240)}`
    );
  }
}

export const SPECIALIST_CURRENT_INFERENCE_DEFERRED_TIMEOUT =
  'SPECIALIST_CURRENT_INFERENCE_DEFERRED_RESOURCE_TIMEOUT' as const;

/**
 * A missed zero-authority advisory deadline is an honest deferral, not a
 * model/execution failure.  Preserve each artifact's identity for telemetry,
 * keep its weight at exactly zero, and let the Unified baseline continue.
 */
export function specialistCurrentInferenceDeferredOutputs(
  payload: Record<string, unknown>
): SpecialistShadowStatus[] {
  const artifacts = Array.isArray(payload.artifacts) ? payload.artifacts : [];
  return artifacts.flatMap((rawArtifact) => {
    const source = record(rawArtifact);
    const algorithm = String(source.algorithm ?? '');
    if (
      algorithm !== 'diffusion_scenarios'
      && algorithm !== 'cross_asset_gnn'
      && algorithm !== 'candlestick_vision'
    ) return [];
    return [{
      ...specialistStatus(
        algorithm,
        'blocked',
        [SPECIALIST_CURRENT_INFERENCE_DEFERRED_TIMEOUT]
      ),
      symbol: source.symbol,
      timeframe: 'M1',
      horizon: '5m',
      modelVersion: source.modelVersion,
      modelType: source.modelType,
      architecture: source.architecture,
      stableInferenceContractVersion:
        'specialist-portable-artifact-current-m1-v1'
    }];
  });
}

export function specialistCurrentInferenceWasDeferred(
  result: SpecialistCurrentInferenceResult
): boolean {
  return result.summary.reasons.includes(
    SPECIALIST_CURRENT_INFERENCE_DEFERRED_TIMEOUT
  );
}

export const VISION_SHARP_DECISION_PROBABILITY_CONTRACT =
  'candlestick-vision-sharp-decision-probability-v1' as const;

/** Persist only a real Tiny-ViT sharp head evaluated at this exact clock. */
export function visionSharpDecisionProbability(
  output: SpecialistShadowStatus
): Record<string, unknown> | null {
  if (output.algorithm !== 'candlestick_vision' || output.status !== 'predicted') return null;
  const interpretation = record(output.interpretability);
  const episode = record(interpretation.sharpEpisodeResearch);
  const descriptor = record(episode.currentCausalDescriptor);
  const probabilities = record(episode.outcomeProbabilities);
  const lineage = record(output.artifactLineage);
  const decisionTimestamp = exactIso(output.timestamp);
  const descriptorTimestamp = exactIso(
    descriptor.decisionTimestamp ?? descriptor.timestamp
  );
  const modelChecksum = exactContractText(lineage.modelChecksum);
  const inputContractVersion = exactContractText(record(output.inputContract).version);
  const values = {
    continuation: finite(probabilities.continuation),
    reversal: finite(probabilities.reversal),
    trap: finite(probabilities.trap),
    stalled: finite(probabilities.stalled)
  };
  const total = Object.values(values).reduce<number>(
    (sum, value) => sum + (value ?? 0),
    0
  );
  if (
    interpretation.contractVersion !== 'candlestick-vision-explanation-v1'
    || interpretation.causalExplanationOnly !== true
    || episode.contractVersion !== 'candlestick-vision-sharp-context-v1'
    || episode.status !== 'active_episode'
    || episode.outcomeFieldsAreTargetOnly !== true
    || episode.historicalOutcomesUsedAtInference !== false
    || episode.executionAuthority !== false
    || !decisionTimestamp || descriptorTimestamp !== decisionTimestamp
    || !modelChecksum || !/^[a-f0-9]{64}$/.test(modelChecksum)
    || !inputContractVersion
    || Object.values(values).some((value) => value === null || value < 0 || value > 1)
    || Math.abs(total - 1) > 1e-6
  ) return null;
  const outcomeProbabilities = Object.fromEntries(
    Object.entries(values).map(([key, value]) => [key, value! / total])
  );
  const core = {
    contractVersion: VISION_SHARP_DECISION_PROBABILITY_CONTRACT,
    decisionTimestamp,
    modelVersion: String(output.modelVersion ?? ''),
    modelChecksum,
    inputContractVersion,
    descriptor,
    outcomeProbabilities,
    // Conditional on a causally detected active episode; never derived from
    // the model's directional logits.
    sharpProbabilityDefinition: 'conditional_active_episode_non_stalled_probability_v1',
    sharpProbability: 1 - Number(outcomeProbabilities.stalled),
    trapProbability: Number(outcomeProbabilities.trap),
    pointInTimeSafe: true,
    researchOnly: true,
    executionAuthority: false,
    usedInRanking: false
  };
  return {
    ...core,
    evidenceChecksum: createHash('sha256').update(JSON.stringify(core)).digest('hex')
  };
}

export function buildSpecialistPredictionRecord(
  output: SpecialistShadowStatus,
  decisionContract: SpecialistDecisionContract
): Record<string, unknown> {
  assertSpecialistShadowScope(output);
  if (output.status !== 'predicted') {
    throw new Error('SPECIALIST_MODELPREDICTION_STATUS_NOT_PREDICTED');
  }
  const probabilities = output.probabilities && typeof output.probabilities === 'object'
    ? output.probabilities as Record<string, unknown>
    : {};
  const prediction = finite(output.prediction);
  const confidence = finite(output.confidence);
  const probabilityUp = finite(probabilities['1']);
  const probabilityDown = finite(probabilities['-1']);
  const probabilityNoTrade = finite(probabilities['0']);
  const horizonMatch = String(output.horizon ?? '').trim().toLowerCase().match(/^(5|15|30)m$/);
  const horizonMinutes = horizonMatch ? Number.parseInt(horizonMatch[1]!, 10) : 0;
  const normalizedTimestamp = exactIso(output.timestamp);
  const inputContract = record(output.inputContract);
  const inputContractVersion = exactContractText(inputContract.version);
  const inputHorizon = finite(inputContract.horizon);
  const probabilityTotal = (probabilityUp ?? 0)
    + (probabilityDown ?? 0)
    + (probabilityNoTrade ?? 0);
  if (
    typeof output.modelVersion !== 'string'
    || typeof output.modelType !== 'string'
    || typeof output.symbol !== 'string'
    || String(output.timeframe ?? '').trim().toUpperCase() !== 'M1'
    || normalizedTimestamp === null
    || horizonMinutes === 0
    || ![-1, 0, 1].includes(prediction ?? 99)
    || confidence === null || confidence < 0 || confidence > 1
    || probabilityUp === null || probabilityDown === null || probabilityNoTrade === null
    || probabilityUp < 0 || probabilityUp > 1
    || probabilityDown < 0 || probabilityDown > 1
    || probabilityNoTrade < 0 || probabilityNoTrade > 1
    || !(probabilityTotal > 0) || Math.abs(probabilityTotal - 1) > .08
    || inputContractVersion === null
    || inputContract.pointInTimeSafe !== true
    || inputHorizon !== horizonMinutes
  ) throw new Error('SPECIALIST_MODELPREDICTION_CONTRACT_INVALID');
  if (!validateSpecialistDecisionContract(decisionContract, {
    symbol: output.symbol,
    timestamp: normalizedTimestamp,
    horizonMinutes
  })) throw new Error('SPECIALIST_EXACT_FIRST_PASSAGE_DECISION_CONTRACT_INVALID');
  const scenario = output.scenarioDistribution && typeof output.scenarioDistribution === 'object'
    ? output.scenarioDistribution as Record<string, unknown>
    : {};
  const rawInterpretability = record(output.interpretability);
  const namedPatterns = Object.fromEntries(
    Object.entries(record(rawInterpretability.namedPatterns))
      .slice(0, 16)
      .flatMap(([key, value]) => {
        const normalizedKey = key.trim().replace(/[^A-Za-z0-9_-]/g, '').slice(0, 48);
        const normalizedValue = finite(value);
        return normalizedKey && normalizedValue !== null
          && normalizedValue >= 0 && normalizedValue <= 1
          ? [[normalizedKey, normalizedValue]]
          : [];
      })
  );
  const timeBlockImportance = Array.isArray(rawInterpretability.timeBlockImportance)
    ? rawInterpretability.timeBlockImportance.slice(0, 8).flatMap((value) => {
        const normalized = finite(value);
        return normalized !== null && normalized >= 0 && normalized <= 1
          ? [normalized]
          : [];
      })
    : [];
  const mostAttendedTimeBlock = finite(rawInterpretability.mostAttendedTimeBlock);
  const interpretability = rawInterpretability.contractVersion === 'candlestick-vision-explanation-v1'
    && rawInterpretability.causalExplanationOnly === true
    && rawInterpretability.promotionAuthority === false
    ? {
        contractVersion: 'candlestick-vision-explanation-v1',
        causalExplanationOnly: true,
        promotionAuthority: false,
        namedPatterns,
        timeBlockImportance,
        mostAttendedTimeBlock: mostAttendedTimeBlock !== null
          && Number.isInteger(mostAttendedTimeBlock)
          && mostAttendedTimeBlock >= 0
          && mostAttendedTimeBlock < 8
          ? mostAttendedTimeBlock
          : null
      }
    : null;
  const visionSharpDecisionEvidence = visionSharpDecisionProbability(output);
  const algorithm = output.algorithm;
  const estimator = algorithm === 'diffusion_scenarios'
    ? 'conditional_ridge_denoiser_ddpm'
    : algorithm === 'cross_asset_gnn'
      ? 'train_only_signed_sgc_ridge'
      : inputContractVersion === 'causal-candle-raster-tiny-vit-exact-first-passage-v2'
        ? 'causal_trainable_tiny_vit_raw_ohlcv_residual_v2'
        : 'causal_raster_patch_attention_ridge_legacy_v1';
  const specialistTransactionCostReturn = finite(output.transactionCostReturn)
    ?? finite(scenario.transactionCostReturn)
    ?? 0;
  const stateVersion = `${algorithm}:${inputContractVersion}:state-v1`;
  const featureSetVersion = `${algorithm}:${inputContractVersion}:feature-set-v1`;
  return {
    modelVersion: output.modelVersion,
    modelType: output.modelType,
    symbol: decisionContract.symbol,
    timeframe: 'M1',
    timestamp: decisionContract.timestamp,
    horizon: `${horizonMinutes}m`,
    prediction,
    probabilityUp: probabilityUp / probabilityTotal,
    probabilityDown: probabilityDown / probabilityTotal,
    probabilityNoTrade: probabilityNoTrade / probabilityTotal,
    confidence,
    featuresUsed: finite(inputContract.contextLength)
      ?? finite(inputContract.featuresUsed)
      ?? 64,
    metadata: {
      source: algorithm,
      algorithm,
      estimator,
      architecture: output.architecture ?? null,
      modelStatus: output.status,
      contractVersion: output.contractVersion,
      stateVersion,
      featureSetVersion,
      featureLineageContractVersion: SPECIALIST_FEATURE_LINEAGE_CONTRACT_VERSION,
      timestampSemantics: 'completed_candle_close',
      researchOnly: true,
      shadowOnly: true,
      executionAllowed: false,
      executionEligible: false,
      effectiveDecisionWeight: 0,
      feedbackEligible: true,
      feedbackContractVersion: FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION,
      feedbackMaturityPolicy: 'decision_timestamp_plus_full_horizon_v1',
      feedbackMaturityAt: decisionContract.feedbackMaturityAt,
      labelContractVersion: decisionContract.labelContractVersion,
      fillPolicy: decisionContract.fillPolicy,
      costModelVersion: decisionContract.costModelVersion,
      decisionPrice: decisionContract.decisionPrice,
      riskDistance: decisionContract.riskDistance,
      targetDistance: decisionContract.targetDistance,
      minimumRiskReward: decisionContract.minimumRiskReward,
      transactionCost: decisionContract.transactionCost,
      transactionCostReturn: decisionContract.transactionCost,
      specialistTransactionCostReturn,
      inputContract,
      trainingEvidence: output.trainingEvidence ?? {},
      artifactLineage: output.artifactLineage ?? {},
      scenarioDistribution: output.scenarioDistribution ?? {},
      interpretability,
      visionSharpDecisionEvidence,
      decisionContract: {
        contractVersion: decisionContract.contractVersion,
        datasetVersion: decisionContract.datasetVersion,
        manifestId: decisionContract.manifestId,
        coordinatorStateVersion: decisionContract.coordinatorStateVersion,
        coordinatorFeatureSetVersion: decisionContract.coordinatorFeatureSetVersion,
        coordinatorFeatureStateClaimedByExpert: false
      },
      feedbackUse: 'exact_first_passage_model_prediction_maturity_labeler',
      compatibilityScope:
        'exact_symbol_timeframe_timestamp_horizon_label_fill_cost_feedback_with_expert_local_features'
    }
  };
}

export type SpecialistPredictionPersistence = 'recorded' | 'unchanged' | 'failed';

const specialistPredictionPersistence = (
  value: boolean | SpecialistPredictionPersistence
): SpecialistPredictionPersistence => value === true
  ? 'recorded'
  : value === false
    ? 'failed'
    : value;

async function recordSpecialistPrediction(
  output: SpecialistShadowStatus,
  decisionContract: SpecialistDecisionContract
): Promise<SpecialistPredictionPersistence> {
  const body = buildSpecialistPredictionRecord(output, decisionContract);
  const response = await fetch(`${apiBase()}/v1/models/predictions`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      'x-internal-secret': internalSecret()
    },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(20_000)
  });
  const envelope = record(await response.json().catch(() => null));
  const data = record(envelope.data ?? envelope);
  if (!response.ok || envelope.success === false) return 'failed';
  if (data.recorded === true) return 'recorded';
  if (data.unchanged === true || data.created === false) return 'unchanged';
  return 'failed';
}

const historyEndAt = (history: SpecialistCandleHistory): number | null =>
  timestamp(history.timestamps.at(-1));

export function estimateHistoryOffsetForEndTime(
  histories: readonly SpecialistCandleHistory[],
  targetEndAt: number
): number | null {
  const points = histories.flatMap((history) => {
    const offset = history.sourceStartPosition;
    const endAt = historyEndAt(history);
    return typeof offset === 'number' && Number.isFinite(offset) && endAt !== null
      ? [{ offset: Math.max(0, Math.trunc(offset)), endAt }]
      : [];
  }).sort((left, right) => left.offset - right.offset);
  if (!points.length || !Number.isFinite(targetEndAt)) return null;
  const exact = points.find((point) => Math.abs(point.endAt - targetEndAt) <= 60_000);
  if (exact) return exact.offset;
  for (let index = 1; index < points.length; index += 1) {
    const newer = points[index - 1]!;
    const older = points[index]!;
    if (
      newer.endAt >= targetEndAt
      && targetEndAt >= older.endAt
      && newer.endAt > older.endAt
    ) {
      const ratio = (newer.endAt - targetEndAt) / (newer.endAt - older.endAt);
      return Math.max(0, Math.round(
        newer.offset + ratio * (older.offset - newer.offset)
      ));
    }
  }
  return points.reduce((best, point) =>
    Math.abs(point.endAt - targetEndAt) < Math.abs(best.endAt - targetEndAt)
      ? point
      : best
  ).offset;
}

async function alignedGraphReplayWindows(
  symbolList: readonly string[],
  replayBySymbol: ReadonlyMap<string, SpecialistCandleHistory[]>,
  limit: number,
  load: SpecialistShadowDependencies['history']
): Promise<Array<Record<string, unknown>>> {
  const referenceSymbol = symbolList.find((symbol) =>
    (replayBySymbol.get(symbol) ?? []).length > 0
  );
  if (!referenceSymbol) return [];
  const referenceWindows = [...(replayBySymbol.get(referenceSymbol) ?? [])]
    .sort((left, right) =>
      (left.sourceStartPosition ?? 0) - (right.sourceStartPosition ?? 0));
  const result: Array<Record<string, unknown>> = [];
  for (const [anchorIndex, reference] of referenceWindows.entries()) {
    const targetEndAt = historyEndAt(reference);
    if (targetEndAt === null) continue;
    const assets: Array<Record<string, unknown>> = [];
    for (const symbol of symbolList) {
      const candidates = [...(replayBySymbol.get(symbol) ?? [])];
      for (let attempt = 0; attempt < 2; attempt += 1) {
        const closest = candidates.reduce<SpecialistCandleHistory | null>((best, item) => {
          const itemEnd = historyEndAt(item);
          const bestEnd = best ? historyEndAt(best) : null;
          if (itemEnd === null) return best;
          return !best || bestEnd === null
            || Math.abs(itemEnd - targetEndAt) < Math.abs(bestEnd - targetEndAt)
            ? item
            : best;
        }, null);
        const closestEnd = closest ? historyEndAt(closest) : null;
        if (closestEnd !== null && Math.abs(closestEnd - targetEndAt) <= 5 * 60_000) break;
        const estimatedOffset = estimateHistoryOffsetForEndTime(candidates, targetEndAt);
        if (
          estimatedOffset === null
          || candidates.some((item) => item.sourceStartPosition === estimatedOffset)
        ) break;
        const aligned = await load(symbol, limit, estimatedOffset);
        if (!aligned) break;
        candidates.push(aligned);
      }
      const selected = candidates.reduce<SpecialistCandleHistory | null>((best, item) => {
        const itemEnd = historyEndAt(item);
        const bestEnd = best ? historyEndAt(best) : null;
        if (itemEnd === null) return best;
        return !best || bestEnd === null
          || Math.abs(itemEnd - targetEndAt) < Math.abs(bestEnd - targetEndAt)
          ? item
          : best;
      }, null);
      if (selected) assets.push({
        symbol,
        sourceStartPosition: selected.sourceStartPosition ?? null,
        timestamps: selected.timestamps,
        closes: selected.closes
      });
    }
    if (assets.length >= 3) result.push({
      sourceWindowId: `cross-assets:m1:aligned:${anchorIndex}:${new Date(targetEndAt).toISOString()}`,
      referenceSymbol,
      targetEndAt: new Date(targetEndAt).toISOString(),
      alignmentContract: 'interpolated_start_position_then_exact_timestamp_intersection_v1',
      assets
    });
  }
  return result;
}

function visionReplayWindows(
  history: SpecialistCandleHistory,
  replayBySymbol: ReadonlyMap<string, SpecialistCandleHistory[]>
): Array<Record<string, unknown>> {
  return [...(replayBySymbol.get(history.symbol) ?? [history])]
    .sort((left, right) =>
      (left.sourceStartPosition ?? 0) - (right.sourceStartPosition ?? 0))
    .map((window) => ({
      sourceWindowId: `${history.symbol}:m1:start_pos:${window.sourceStartPosition ?? 0}`,
      sourceStartPosition: window.sourceStartPosition ?? 0,
      timestamps: window.timestamps,
      opens: window.opens,
      highs: window.highs,
      lows: window.lows,
      closes: window.closes,
      tickVolumes: window.tickVolumes
    }));
}

const supervisionChecksumJsonValue = (value: unknown): unknown => {
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) throw new Error('VISION_SUPERVISION_CHECKSUM_NONFINITE_NUMBER');
    const buffer = Buffer.allocUnsafe(8);
    buffer.writeDoubleBE(Object.is(value, -0) ? 0 : value);
    return `f64be:${buffer.toString('hex')}`;
  }
  if (Array.isArray(value)) return value.map(supervisionChecksumJsonValue);
  if (!value || typeof value !== 'object') return value;
  return Object.fromEntries(Object.entries(value as Record<string, unknown>)
    .sort(([left], [right]) => left < right ? -1 : left > right ? 1 : 0)
    .map(([key, item]) => [key, supervisionChecksumJsonValue(item)]));
};

export const visionUnifiedSupervisionChecksum = (value: unknown): string =>
  createHash('sha256')
    .update(JSON.stringify(supervisionChecksumJsonValue(value)))
    .digest('hex');

export function buildVisionUnifiedSupervision(
  dataset: UnifiedFetchedMarketDataset,
  windows: readonly SpecialistCandleHistory[],
  trainingSymbol: string,
  now: Date
): VisionUnifiedSupervisionResult {
  const symbol = trainingSymbol.trim().toUpperCase();
  try {
    assertUnifiedSymbolAwareDataset(dataset, symbol);
  } catch {
    return { supervision: null, blockers: ['VISION_UNIFIED_SUPERVISION_DATASET_INVALID'] };
  }
  if (
    dataset.featureSetVersion !== UNIFIED_STATE_VERSION
    || dataset.featureNames.length !== UNIFIED_MARKET_FEATURE_COUNT
    || dataset.labelContractVersion !== UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION
    || dataset.costModelVersion !== SPECIALIST_COST_MODEL_VERSION
    || !dataset.datasetVersion
    || !dataset.manifestId
  ) return { supervision: null, blockers: ['VISION_UNIFIED_SUPERVISION_LINEAGE_INVALID'] };

  const sourceByDecision = new Map<number, string>();
  let overlap = false;
  for (const window of windows) {
    const sourceWindowId = `${symbol}:m1:start_pos:${window.sourceStartPosition ?? 0}`;
    for (const clock of window.timestamps) {
      const openAt = Date.parse(clock);
      if (!Number.isFinite(openAt)) continue;
      const decisionAt = openAt + 60_000;
      if (sourceByDecision.has(decisionAt)) overlap = true;
      else sourceByDecision.set(decisionAt, sourceWindowId);
    }
  }
  if (overlap) {
    return { supervision: null, blockers: ['VISION_SUPERVISION_OHLCV_WINDOWS_OVERLAP'] };
  }
  const seen = new Set<string>();
  const rows = dataset.rows.flatMap((row): VisionUnifiedSupervisionRow[] => {
    const decisionAt = Date.parse(row.timestamp);
    const maturityAt = Date.parse(row.labelMaturityAt);
    const sourceWindowId = sourceByDecision.get(decisionAt);
    const key = `${sourceWindowId ?? ''}:${row.timestamp}`;
    if (
      row.symbol !== symbol
      || !sourceWindowId
      || seen.has(key)
      || !Number.isFinite(decisionAt)
      || !Number.isFinite(maturityAt)
      || maturityAt < decisionAt + 5 * 60_000
      || maturityAt > now.getTime()
      || !(row.riskDistance > 0)
      || !(row.targetDistance > 0)
      || !(row.minimumRiskReward >= 2)
      || !(row.price > 0)
      || row.features.length !== UNIFIED_MARKET_FEATURE_COUNT
      || row.transactionCost < 0
      || ![
        row.price, row.longReturn, row.shortReturn, row.transactionCost,
        ...row.features
      ]
        .every((value) => Number.isFinite(value))
    ) return [];
    seen.add(key);
    return [{
      sourceWindowId,
      unifiedSourceWindowId: row.sourceWindowId ?? '',
      sourceWindowTemporalRole: row.sourceWindowTemporalRole ?? null,
      decisionTimestamp: new Date(decisionAt).toISOString(),
      labelMaturityAt: new Date(maturityAt).toISOString(),
      labelDirection: row.label,
      longReturn: row.longReturn,
      shortReturn: row.shortReturn,
      transactionCost: row.transactionCost,
      riskDistance: row.riskDistance,
      targetDistance: row.targetDistance,
      minimumRiskReward: row.minimumRiskReward,
      price: row.price,
      features: [...row.features]
    }];
  }).sort((left, right) =>
    Date.parse(left.decisionTimestamp) - Date.parse(right.decisionTimestamp)
    || left.sourceWindowId.localeCompare(right.sourceWindowId));
  if (rows.length < 1_200) {
    return { supervision: null, blockers: ['VISION_EXACT_MATURE_SUPERVISION_INSUFFICIENT'] };
  }
  const withoutChecksum: Omit<VisionUnifiedSupervision, 'supervisionChecksum'> = {
    contractVersion: VISION_UNIFIED_SUPERVISION_CONTRACT_VERSION,
    supervisionChecksumContractVersion: VISION_SUPERVISION_CHECKSUM_CONTRACT_VERSION,
    trainingScopeContract: 'single-symbol-supervised-v1' as const,
    trainingSymbol: symbol,
    stateVersion: UNIFIED_STATE_VERSION,
    featureSetVersion: UNIFIED_STATE_VERSION,
    featureCount: UNIFIED_MARKET_FEATURE_COUNT,
    featureNames: [...dataset.featureNames],
    datasetVersion: dataset.datasetVersion,
    manifestId: dataset.manifestId,
    labelContractVersion: UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
    fillPolicy: NEXT_OPEN_FILL_POLICY,
    costModelVersion: SPECIALIST_COST_MODEL_VERSION,
    horizonMinutes: 5 as const,
    maturedRowsOnly: true as const,
    maturityPolicy: 'decision_timestamp_plus_full_horizon_v1' as const,
    sourceWindowContract: 'specialist_ohlcv_window_joined_to_unified_label_by_exact_decision_timestamp_v1' as const,
    rows
  };
  const supervisionChecksum = visionUnifiedSupervisionChecksum(withoutChecksum);
  return {
    supervision: { ...withoutChecksum, supervisionChecksum },
    blockers: []
  };
}

async function loadTrueL2Snapshots(): Promise<L2Snapshot[]> {
  const configured = process.env.SPECIALIST_TRUE_L2_SNAPSHOT_PATH?.trim();
  if (!configured) return [];
  const absolute = path.isAbsolute(configured) ? configured : path.join(root(), configured);
  try {
    const stats = await readFile(absolute, 'utf8');
    if (stats.length > 16 * 1024 * 1024) return [];
    const parsed = JSON.parse(stats) as unknown;
    if (Array.isArray(parsed)) return parsed as L2Snapshot[];
    if (parsed && typeof parsed === 'object' && Array.isArray((parsed as { snapshots?: unknown }).snapshots)) {
      return (parsed as { snapshots: L2Snapshot[] }).snapshots;
    }
    return [];
  } catch {
    return [];
  }
}

async function persistSnapshot(snapshot: SpecialistShadowSnapshot): Promise<void> {
  const target = path.join(root(), 'storage', 'runtime', 'specialist-shadow-status.json');
  const temporary = `${target}.${process.pid}.${Date.now()}.${randomUUID()}.tmp`;
  await mkdir(path.dirname(target), { recursive: true });
  await writeFile(temporary, `${JSON.stringify(snapshot, null, 2)}\n`, {
    encoding: 'utf8',
    flag: 'wx'
  });
  try {
    await replaceSpecialistSnapshotFile(temporary, target);
  } finally {
    await unlink(temporary).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== 'ENOENT') throw error;
    });
  }
}

async function loadSpecialistSnapshot(): Promise<SpecialistShadowSnapshot | null> {
  const target = path.join(root(), 'storage', 'runtime', 'specialist-shadow-status.json');
  try {
    const raw = await readFile(target, 'utf8');
    if (raw.length > 16 * 1024 * 1024) return null;
    const parsed = JSON.parse(raw) as Partial<SpecialistShadowSnapshot>;
    if (
      parsed.schemaVersion !== 'specialist-shadow-snapshot-v1'
      || parsed.stage !== 'research_shadow'
      || parsed.executionAllowed !== false
      || !Array.isArray(parsed.outputs)
      || !parsed.fit
      || parsed.fit.contractVersion !== 'specialist-input-fingerprint-v1'
      || !/^[a-f0-9]{64}$/.test(parsed.fit.inputFingerprint)
    ) return null;
    parsed.outputs.forEach((output) => assertSpecialistShadowScope(output));
    return parsed as SpecialistShadowSnapshot;
  } catch {
    return null;
  }
}

const RETRYABLE_WINDOWS_RENAME_ERRORS = new Set(['EPERM', 'EACCES', 'EBUSY']);

/** Preserve the old valid JSON while a transient Windows reader lock clears. */
export async function replaceSpecialistSnapshotFile(
  source: string,
  destination: string,
  renameFile: (from: string, to: string) => Promise<void> = rename,
  wait: (milliseconds: number) => Promise<void> = (milliseconds) =>
    new Promise((resolveWait) => setTimeout(resolveWait, milliseconds))
): Promise<void> {
  const maximumAttempts = 9;
  for (let attempt = 0; attempt < maximumAttempts; attempt += 1) {
    try {
      await renameFile(source, destination);
      return;
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code ?? '';
      if (!RETRYABLE_WINDOWS_RENAME_ERRORS.has(code) || attempt === maximumAttempts - 1) throw error;
      await wait(Math.min(1_000, 25 * (2 ** attempt)));
    }
  }
}

export type SpecialistShadowDependencies = {
  history: (
    symbol: string,
    limit: number,
    startPosition?: number
  ) => Promise<SpecialistCandleHistory | null>;
  diffusion: (payload: Record<string, unknown>) => Promise<SpecialistShadowStatus>;
  gnn: (payload: Record<string, unknown>) => Promise<SpecialistShadowStatus>;
  vision: (payload: Record<string, unknown>) => Promise<SpecialistShadowStatus>;
  visionDataset?: (
    symbol: string,
    limit: number
  ) => Promise<UnifiedFetchedMarketDataset>;
  historicalOpinions?: (
    symbol: string,
    timestamps: string[]
  ) => Promise<HistoricalOpinionEnvelope>;
  decisionContract: (
    symbol: string,
    timestamp: string,
    horizonMinutes: number
  ) => Promise<SpecialistDecisionContract | null>;
  record: (
    output: SpecialistShadowStatus,
    decisionContract: SpecialistDecisionContract
  ) => Promise<boolean | SpecialistPredictionPersistence>;
  l2: () => Promise<L2Snapshot[]>;
  previous?: () => Promise<SpecialistShadowSnapshot | null>;
  persist: (snapshot: SpecialistShadowSnapshot) => Promise<void>;
  now: () => Date;
};

const defaults: SpecialistShadowDependencies = {
  history: fetchHistory,
  diffusion: runDiffusionCli,
  gnn: runGnnCli,
  vision: runVisionCli,
  visionDataset: (symbol, limit) => fetchUnifiedMarketDataset(5, limit, symbol),
  historicalOpinions: fetchHistoricalPrequentialOpinions,
  decisionContract: fetchSpecialistDecisionContract,
  record: recordSpecialistPrediction,
  l2: loadTrueL2Snapshots,
  previous: loadSpecialistSnapshot,
  persist: persistSnapshot,
  now: () => new Date()
};

export type SpecialistCurrentInferenceDependencies = {
  history: SpecialistShadowDependencies['history'];
  decisionContract: SpecialistShadowDependencies['decisionContract'];
  record: SpecialistShadowDependencies['record'];
  previous: () => Promise<SpecialistShadowSnapshot | null>;
  infer: (payload: Record<string, unknown>) => Promise<SpecialistShadowStatus[]>;
  now: () => Date;
};

const currentInferenceDefaults: SpecialistCurrentInferenceDependencies = {
  history: fetchHistory,
  // Start/warm the shared current-row single flight, but never make the
  // coordinator wait a second full dataset timeout merely for advisory
  // specialists. The Unified baseline consumes the same promise immediately
  // afterwards and remains the only required decision path.
  decisionContract: (symbol, timestamp, horizonMinutes) =>
    fetchSpecialistDecisionContract(
      symbol,
      timestamp,
      horizonMinutes,
      Math.max(
        500,
        Math.min(
          10_000,
          Number.parseInt(
            process.env.SPECIALIST_CURRENT_CONTRACT_WAIT_MS ?? '2500',
            10
          ) || 2_500
        )
      )
    ),
  record: recordSpecialistPrediction,
  previous: loadSpecialistSnapshot,
  infer: runSpecialistStableInferenceCli,
  now: () => new Date()
};

const currentSpecialistAlgorithms = [
  'diffusion_scenarios',
  'cross_asset_gnn',
  'candlestick_vision'
] as const;

const failedCurrentOutput = (
  output: SpecialistShadowStatus,
  reason: string
): SpecialistShadowStatus => ({
  ...specialistStatus(output.algorithm, 'failed', [reason]),
  symbol: output.symbol,
  timeframe: output.timeframe,
  horizon: output.horizon,
  timestamp: output.timestamp,
  modelVersion: output.modelVersion,
  modelType: output.modelType,
  stableInferenceContractVersion: output.stableInferenceContractVersion
});

/**
 * Reuse only checksum-protected artifacts that were fitted and passed their
 * own locked-OOS specialist gate. This path performs no fitting, selection or
 * execution; it writes exact-current M1 opinions for later mature feedback.
 */
export async function runSpecialistCurrentInference(
  dependencies: SpecialistCurrentInferenceDependencies = currentInferenceDefaults,
  environment: NodeJS.ProcessEnv = process.env
): Promise<SpecialistCurrentInferenceResult> {
  const now = dependencies.now();
  const previous = await dependencies.previous();
  const seen = new Set<string>();
  const sources = (previous?.outputs ?? []).flatMap((output) => {
    const inputContract = record(output.inputContract);
    const portableArtifact = record(output.portableArtifact);
    const symbol = String(output.symbol ?? '').trim().toUpperCase();
    const modelVersion = exactContractText(output.modelVersion, 512);
    const modelType = exactContractText(output.modelType, 240);
    const supported = currentSpecialistAlgorithms.includes(
      output.algorithm as (typeof currentSpecialistAlgorithms)[number]
    );
    const key = `${output.algorithm}:${symbol}`;
    if (
      output.status !== 'predicted'
      || !supported
      || !symbol
      || !modelVersion
      || !modelType
      || inputContract.pointInTimeSafe !== true
      || !/^[a-f0-9]{64}$/.test(String(portableArtifact.artifactChecksum ?? ''))
      || seen.has(key)
    ) return [];
    seen.add(key);
    return [{
      algorithm: output.algorithm,
      symbol,
      modelVersion,
      modelType,
      architecture: typeof output.architecture === 'string'
        ? output.architecture
        : null,
      inputContract,
      artifactLineage: record(output.artifactLineage),
      portableArtifact
    }];
  }).slice(0, 24);

  const empty = (reasons: string[]): SpecialistCurrentInferenceResult => ({
    contractVersion: 'specialist-current-inference-v1',
    generatedAt: now.toISOString(),
    sourceSnapshotGeneratedAt: previous?.generatedAt ?? null,
    stage: 'research_shadow',
    executionAllowed: false,
    outputs: [],
    summary: {
      artifacts: sources.length,
      predicted: 0,
      blocked: 0,
      failed: 0,
      predictionsRecorded: 0,
      predictionsUnchanged: 0,
      reasons
    }
  });
  if (!sources.length) {
    return empty(['SPECIALIST_PORTABLE_ARTIFACT_NOT_READY']);
  }

  const symbolCandidates = sources.flatMap((source) => {
    const portable = record(source.portableArtifact);
    const graphSymbols = Array.isArray(portable.symbols)
      ? portable.symbols.map((value) => String(value ?? '').trim().toUpperCase())
      : [];
    return [source.symbol, ...graphSymbols];
  });
  const configuredSymbols = (
    environment.SPECIALIST_SHADOW_SYMBOLS
    ?? environment.TRADE_SYMBOLS
    ?? ''
  ).split(',').map((value) => value.trim().toUpperCase());
  const symbols = [...new Set([...symbolCandidates, ...configuredSymbols])]
    .filter((value) => value && value.length <= 24)
    .slice(0, 8);
  const maximumArtifactContext = sources.reduce((maximum, source) => Math.max(
    maximum,
    Math.trunc(finite(record(source.portableArtifact).contextLength) ?? 0)
  ), 0);
  const configuredLimit = Number.parseInt(
    environment.SPECIALIST_CURRENT_INFERENCE_HISTORY_LIMIT ?? '320',
    10
  ) || 320;
  const historyLimit = Math.max(
    128,
    Math.min(1_000, Math.max(configuredLimit, maximumArtifactContext + 2))
  );
  const loaded = await Promise.all(symbols.map(async (symbol) => ({
    symbol,
    history: await dependencies.history(symbol, historyLimit, 0)
  })));
  const loadedHistories = loaded.flatMap(({ history }) => history ? [history] : []);
  const bySymbol = new Map(loadedHistories.map((history) => [history.symbol, history]));
  const targetSymbols = [...new Set(sources.map((source) => source.symbol))];
  const targetHistories = targetSymbols.flatMap((symbol) => {
    const history = bySymbol.get(symbol);
    return history ? [history] : [];
  });
  let alignedState: SpecialistAlignedDecisionState | null = null;
  try {
    alignedState = targetHistories.length === targetSymbols.length
      ? await resolveAlignedSpecialistDecisionState(
        targetHistories,
        dependencies.decisionContract,
        5
      )
      : null;
  } catch {
    alignedState = null;
  }
  if (!alignedState) {
    return empty(['SPECIALIST_EXACT_CURRENT_DECISION_CONTRACT_UNAVAILABLE']);
  }
  // Graph assets that do not own a target artifact still must end on the same
  // event candle. They need no fabricated decision contract of their own.
  const histories = loadedHistories.flatMap((history) => {
    const aligned = alignSpecialistHistoryToDecisionTimestamp(
      history,
      alignedState!.timestamp
    );
    return aligned ? [aligned] : [];
  });
  const decisionContracts = alignedState.contracts;
  const maximumStateAgeSeconds = Math.max(
    60,
    Math.min(
      900,
      Number.parseInt(environment.SPECIALIST_MAX_STATE_AGE_SECONDS ?? '180', 10)
        || 180
    )
  );
  const outputs = await dependencies.infer({
    operation: 'specialist_stable_inference_bundle',
    now: now.toISOString(),
    maxStateAgeSeconds: maximumStateAgeSeconds,
    assets: histories.map((history) => ({
      symbol: history.symbol,
      timestamps: history.timestamps,
      opens: history.opens,
      highs: history.highs,
      lows: history.lows,
      closes: history.closes,
      tickVolumes: history.tickVolumes
    })),
    decisionContracts: Object.fromEntries(decisionContracts),
    artifacts: sources
  });
  const sourceByScope = new Map(sources.map((source) => [
    `${source.algorithm}:${source.symbol}`,
    source
  ]));
  const persisted: SpecialistShadowStatus[] = [];
  let predictionsRecorded = 0;
  let predictionsUnchanged = 0;
  for (const output of outputs) {
    assertSpecialistShadowScope(output);
    if (output.status !== 'predicted') {
      persisted.push(output);
      continue;
    }
    const symbol = String(output.symbol ?? '').trim().toUpperCase();
    const source = sourceByScope.get(`${output.algorithm}:${symbol}`);
    const contract = decisionContracts.get(symbol);
    if (
      !source
      || !contract
      || output.modelVersion !== source.modelVersion
      || exactIso(output.timestamp) !== contract.timestamp
    ) {
      persisted.push(failedCurrentOutput(
        output,
        'SPECIALIST_STABLE_MODEL_VERSION_OR_DECISION_CLOCK_MISMATCH'
      ));
      continue;
    }
    try {
      const persistence = specialistPredictionPersistence(
        await dependencies.record(output, contract)
      );
      if (persistence === 'recorded') {
        predictionsRecorded += 1;
        persisted.push({ ...output, predictionPersistence: 'recorded' });
      } else if (persistence === 'unchanged') {
        predictionsUnchanged += 1;
        persisted.push({ ...output, predictionPersistence: 'unchanged' });
      } else {
        persisted.push(failedCurrentOutput(
          output,
          'SPECIALIST_MODELPREDICTION_PERSIST_FAILED'
        ));
      }
    } catch {
      persisted.push(failedCurrentOutput(
        output,
        'SPECIALIST_MODELPREDICTION_PERSIST_FAILED'
      ));
    }
  }
  const reasons = [...new Set(persisted.flatMap((output) =>
    output.readiness?.blockers ?? []
  ))].slice(0, 16);
  return {
    contractVersion: 'specialist-current-inference-v1',
    generatedAt: now.toISOString(),
    sourceSnapshotGeneratedAt: previous?.generatedAt ?? null,
    stage: 'research_shadow',
    executionAllowed: false,
    outputs: persisted,
    summary: {
      artifacts: sources.length,
      predicted: persisted.filter((output) => output.status === 'predicted').length,
      blocked: persisted.filter((output) => output.status === 'blocked').length,
      failed: persisted.filter((output) => output.status === 'failed').length,
      predictionsRecorded,
      predictionsUnchanged,
      reasons
    }
  };
}

export async function runSpecialistShadow(
  dependencies: SpecialistShadowDependencies = defaults,
  environment: NodeJS.ProcessEnv = process.env
): Promise<SpecialistShadowSnapshot> {
  const symbolList = (
    environment.SPECIALIST_SHADOW_SYMBOLS
    ?? environment.TRADE_SYMBOLS
    ?? 'EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD'
  ).split(',').map((value) => value.trim().toUpperCase()).filter((value, index, values) => value && values.indexOf(value) === index).slice(0, 8);
  const limit = Math.max(640, Math.min(5_000, Number.parseInt(environment.SPECIALIST_M1_HISTORY_LIMIT ?? '1800', 10) || 1_800));
  const historyBars = Math.max(
    limit,
    Math.min(
      500_000,
      Number.parseInt(environment.SPECIALIST_M1_HISTORY_BARS ?? '100000', 10)
        || 100_000
    )
  );
  const historyWindowCount = Math.max(
    1,
    Math.min(
      8,
      Number.parseInt(environment.SPECIALIST_M1_HISTORY_WINDOWS ?? '4', 10)
        || 4
    )
  );
  const historyOffsets = specialistHistoryWindowOffsets(
    historyBars,
    limit,
    historyWindowCount
  );
  let histories: SpecialistCandleHistory[] = [];
  const replayBySymbol = new Map<string, SpecialistCandleHistory[]>();
  const unavailable: string[] = [];
  for (const symbol of symbolList) {
    const windows: SpecialistCandleHistory[] = [];
    for (const offset of historyOffsets) {
      const history = await dependencies.history(symbol, limit, offset);
      if (history) windows.push(history);
    }
    const selectedWindows = selectSpecialistHistoryWindows(windows, historyWindowCount);
    const current = selectedWindows.find((history) => history.sourceStartPosition === 0)
      ?? selectedWindows[0]
      ?? null;
    if (current) {
      histories.push(current);
      replayBySymbol.set(symbol, selectedWindows);
    } else unavailable.push(symbol);
  }
  const l2Snapshots = await dependencies.l2();
  const outputs: SpecialistShadowStatus[] = [];
  let recorded = 0;
  let unchanged = 0;
  const persistPredictedOutput = async (
    output: SpecialistShadowStatus,
    decisionContract: SpecialistDecisionContract
  ): Promise<SpecialistShadowStatus> => {
    if (output.status !== 'predicted') return output;
    const persistence = specialistPredictionPersistence(
      await dependencies.record(output, decisionContract)
    );
    if (persistence === 'recorded') {
      recorded += 1;
      return { ...output, predictionPersistence: 'recorded' };
    }
    if (persistence === 'unchanged') {
      unchanged += 1;
      return { ...output, predictionPersistence: 'unchanged' };
    }
    return {
      ...output,
      status: 'failed',
      readiness: {
        ...output.readiness,
        ready: false,
        blockers: [
          ...output.readiness.blockers,
          'SPECIALIST_MODELPREDICTION_PERSIST_FAILED'
        ]
      }
    };
  };
  const now = dependencies.now();
  let alignedState: SpecialistAlignedDecisionState | null = null;
  try {
    alignedState = await resolveAlignedSpecialistDecisionState(
      histories,
      dependencies.decisionContract,
      5
    );
  } catch {
    // Missing or malformed decision geometry must leave the specialist at
    // zero influence; a local estimate is not an exact coordinator contract.
  }
  const decisionContracts = alignedState?.contracts
    ?? new Map<string, SpecialistDecisionContract>();
  if (alignedState) {
    histories = alignedState.histories;
    const alignedBySymbol = new Map(
      histories.map((history) => [history.symbol, history])
    );
    for (const [symbol, windows] of replayBySymbol) {
      const aligned = alignedBySymbol.get(symbol);
      if (!aligned) continue;
      replayBySymbol.set(symbol, windows.map((window) =>
        (window.sourceStartPosition ?? 0) === 0 ? aligned : window
      ));
    }
  }
  const maximumStateAgeSeconds = Math.max(
    60,
    Math.min(
      900,
      Number.parseInt(environment.SPECIALIST_MAX_STATE_AGE_SECONDS ?? '180', 10)
        || 180
    )
  );
  const visionEnabled = (environment.SPECIALIST_VISION_ENABLED ?? 'true').toLowerCase() === 'true';
  const visionSupervisionLimit = Math.max(
    5_000,
    Math.min(
      30_000,
      Number.parseInt(environment.SPECIALIST_VISION_SUPERVISION_LIMIT ?? '15000', 10)
        || 15_000
    )
  );
  const visionSupervisionBySymbol = new Map<string, VisionUnifiedSupervisionResult>();
  for (const history of histories) {
    if (!visionEnabled || !dependencies.visionDataset) continue;
    try {
      const dataset = await dependencies.visionDataset(history.symbol, visionSupervisionLimit);
      visionSupervisionBySymbol.set(
        history.symbol,
        buildVisionUnifiedSupervision(
          dataset,
          replayBySymbol.get(history.symbol) ?? [history],
          history.symbol,
          now
        )
      );
    } catch {
      visionSupervisionBySymbol.set(history.symbol, {
        supervision: null,
        blockers: ['VISION_UNIFIED_SUPERVISION_FETCH_FAILED']
      });
    }
  }
  const sharpContextBySymbol = new Map<string, CandlestickSharpContext>();
  const maximumOpinionEvents = Math.max(
    0,
    Math.min(
      4_096,
      Number.parseInt(environment.SPECIALIST_VISION_OPINION_EVENT_LIMIT ?? '4096', 10)
        || 4_096
    )
  );
  for (const history of histories) {
    const supervision = visionSupervisionBySymbol.get(history.symbol)?.supervision;
    if (!visionEnabled || !supervision) continue;
    try {
      let context = mineCandlestickSharpContext(
        history.symbol,
        replayBySymbol.get(history.symbol) ?? [history],
        supervision
      );
      const allTimestamps = context.rows.map((row) => row.decisionTimestamp);
      const selectedTimestamps = allTimestamps.length <= maximumOpinionEvents
        ? allTimestamps
        : Array.from({ length: maximumOpinionEvents }, (_, index) =>
          allTimestamps[Math.floor(index * allTimestamps.length / maximumOpinionEvents)]!)
            .filter((value, index, values) => values.indexOf(value) === index);
      const opinionEnvelopes: HistoricalOpinionEnvelope[] = [];
      if (dependencies.historicalOpinions) {
        for (let start = 0; start < selectedTimestamps.length; start += 256) {
          const timestamps = selectedTimestamps.slice(start, start + 256);
          try {
            opinionEnvelopes.push(await dependencies.historicalOpinions(
              history.symbol,
              timestamps
            ));
          } catch {
            // Opinion association is an optional historical audit.  A missing
            // chunk must never erase the causal sharp-event labels or block the
            // primary Vision fit, and is represented honestly as partial.
          }
        }
      }
      context = attachHistoricalOpinions(
        context,
        opinionEnvelopes,
        dependencies.historicalOpinions ? selectedTimestamps.length : 0
      );
      sharpContextBySymbol.set(history.symbol, context);
    } catch {
      // The Python boundary will receive no sharp context and retain its
      // exact-supervision direction task.  We never synthesize a replacement.
    }
  }
  const fingerprintPayload = {
    contractVersion: 'specialist-input-fingerprint-v1',
    codeCommit: environment.CODE_COMMIT ?? 'unknown',
    contracts: {
      decision: SPECIALIST_DECISION_CONTRACT_VERSION,
      feedback: FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION,
      label: UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
      fill: NEXT_OPEN_FILL_POLICY,
      cost: SPECIALIST_COST_MODEL_VERSION,
      featureLineage: SPECIALIST_FEATURE_LINEAGE_CONTRACT_VERSION
    },
    config: {
      symbolList,
      limit,
      historyBars,
      historyWindowCount,
      historyOffsets,
      maximumStateAgeSeconds,
      diffusionContextLength: environment.SPECIALIST_DIFFUSION_CONTEXT_LENGTH ?? '64',
      diffusionSteps: environment.SPECIALIST_DIFFUSION_STEPS ?? '8',
      diffusionScenarios: environment.SPECIALIST_DIFFUSION_SCENARIOS ?? '96',
      gnnEnabled: environment.SPECIALIST_GNN_ENABLED ?? 'true',
      gnnContextLength: environment.SPECIALIST_GNN_CONTEXT_LENGTH ?? '32',
      visionEnabled: environment.SPECIALIST_VISION_ENABLED ?? 'true',
      visionSampleStride: environment.SPECIALIST_VISION_SAMPLE_STRIDE ?? '1',
      visionEpochs: environment.SPECIALIST_VISION_EPOCHS ?? '18',
      visionSupervisionLimit,
      visionOpinionEventLimit: maximumOpinionEvents
    },
    histories: [...replayBySymbol.entries()]
      .sort(([left], [right]) => left.localeCompare(right))
      .map(([symbol, windows]) => ({
        symbol,
        windows: [...windows]
          .sort((left, right) => (left.sourceStartPosition ?? 0) - (right.sourceStartPosition ?? 0))
          .map((window) => ({
            sourceStartPosition: window.sourceStartPosition ?? 0,
            timestamps: window.timestamps,
            opens: window.opens,
            highs: window.highs,
            lows: window.lows,
            closes: window.closes,
            tickVolumes: window.tickVolumes,
            spreads: window.spreads
          })),
        stale: (() => {
          const latestOpenAt = historyEndAt(
            histories.find((history) => history.symbol === symbol) ?? windows[0]!
          );
          return latestOpenAt === null
            || now.getTime() - (latestOpenAt + 60_000) > maximumStateAgeSeconds * 1_000;
        })()
      })),
    decisionContracts: [...decisionContracts.entries()]
      .sort(([left], [right]) => left.localeCompare(right)),
    visionSupervision: [...visionSupervisionBySymbol.entries()]
      .sort(([left], [right]) => left.localeCompare(right))
      .map(([symbol, value]) => ({
        symbol,
        supervisionChecksum: value.supervision?.supervisionChecksum ?? null,
        rows: value.supervision?.rows.length ?? 0,
        blockers: value.blockers
      })),
    visionSharpContext: [...sharpContextBySymbol.entries()]
      .sort(([left], [right]) => left.localeCompare(right))
      .map(([symbol, value]) => ({
        symbol,
        contextChecksum: value.contextChecksum,
        rows: value.rows.length,
        opinionCoverage: value.opinionCoverage
      })),
    l2Snapshots
  };
  const inputFingerprint = createHash('sha256')
    .update(JSON.stringify(fingerprintPayload))
    .digest('hex');
  const previous = await dependencies.previous?.() ?? null;
  if (previous?.fit.inputFingerprint === inputFingerprint) {
    const snapshot: SpecialistShadowSnapshot = {
      ...previous,
      generatedAt: now.toISOString(),
      fit: {
        contractVersion: 'specialist-input-fingerprint-v1',
        inputFingerprint,
        action: 'skipped_unchanged',
        reason: 'EXACT_INPUT_FINGERPRINT_UNCHANGED',
        previousGeneratedAt: previous.generatedAt
      },
      summary: {
        ...previous.summary,
        predictionsRecorded: 0,
        predictionsUnchanged: 0
      }
    };
    await dependencies.persist(snapshot);
    return snapshot;
  }
  for (const history of histories) {
    const decisionContract = decisionContracts.get(history.symbol);
    if (!decisionContract) {
      outputs.push({
        ...specialistStatus('diffusion_scenarios', 'blocked', [
          'SPECIALIST_EXACT_FIRST_PASSAGE_DECISION_CONTRACT_UNAVAILABLE'
        ]),
        symbol: history.symbol
      });
      continue;
    }
    const transactionCostReturn = decisionContract.transactionCost;
    try {
      const output = await dependencies.diffusion({
        operation: 'diffusion_train_predict',
        symbol: history.symbol,
        timestamps: history.timestamps,
        closes: history.closes,
        historicalWindows: (replayBySymbol.get(history.symbol) ?? [history])
          .sort((left, right) => Date.parse(left.timestamps[0]!) - Date.parse(right.timestamps[0]!))
          .map((window) => ({
            sourceWindowId: `${history.symbol}:m1:start_pos:${window.sourceStartPosition ?? 0}`,
            sourceStartPosition: window.sourceStartPosition ?? 0,
            timestamps: window.timestamps,
            closes: window.closes
          })),
        contextLength: Math.max(32, Math.min(256, Number.parseInt(environment.SPECIALIST_DIFFUSION_CONTEXT_LENGTH ?? '64', 10) || 64)),
        horizon: 5,
        diffusionSteps: Math.max(4, Math.min(24, Number.parseInt(environment.SPECIALIST_DIFFUSION_STEPS ?? '8', 10) || 8)),
        scenarioCount: Math.max(32, Math.min(512, Number.parseInt(environment.SPECIALIST_DIFFUSION_SCENARIOS ?? '96', 10) || 96)),
        transactionCostReturn,
        decisionPrice: decisionContract.decisionPrice,
        riskDistance: decisionContract.riskDistance,
        targetDistance: decisionContract.targetDistance,
        minimumRiskReward: decisionContract.minimumRiskReward,
        decisionContract,
        maxStateAgeSeconds: Math.max(60, Math.min(900, Number.parseInt(environment.SPECIALIST_MAX_STATE_AGE_SECONDS ?? '180', 10) || 180)),
        now: dependencies.now().toISOString(),
        seed: 42
      });
      assertSpecialistShadowScope(output, 'diffusion_scenarios');
      outputs.push(await persistPredictedOutput(output, decisionContract));
    } catch (error) {
      outputs.push(specialistStatus('diffusion_scenarios', 'failed', [
        error instanceof Error ? error.message.slice(0, 180) : 'DIFFUSION_SHADOW_FAILED'
      ], { symbol: history.symbol }));
    }
  }
  for (const symbol of unavailable) {
    outputs.push({
      ...specialistStatus('diffusion_scenarios', 'blocked', ['CLOSED_M1_HISTORY_UNAVAILABLE'], { symbol }),
      symbol
    });
  }

  const nowIso = now.toISOString();
  const graphWindows = await alignedGraphReplayWindows(
    symbolList,
    replayBySymbol,
    limit,
    dependencies.history
  );
  const gnnEnabled = (environment.SPECIALIST_GNN_ENABLED ?? 'true').toLowerCase() === 'true';
  for (const history of histories) {
    if (!gnnEnabled) {
      outputs.push({
        ...specialistStatus('cross_asset_gnn', 'blocked', ['GNN_DISABLED_BY_CONFIG']),
        symbol: history.symbol
      });
      continue;
    }
    const decisionContract = decisionContracts.get(history.symbol);
    if (!decisionContract) {
      outputs.push({
        ...specialistStatus('cross_asset_gnn', 'blocked', [
          'SPECIALIST_EXACT_FIRST_PASSAGE_DECISION_CONTRACT_UNAVAILABLE'
        ]),
        symbol: history.symbol
      });
      continue;
    }
    try {
      const output = await dependencies.gnn({
        operation: 'cross_asset_gnn_train_predict',
        symbol: history.symbol,
        historicalWindows: graphWindows,
        contextLength: Math.max(
          16,
          Math.min(
            128,
            Number.parseInt(environment.SPECIALIST_GNN_CONTEXT_LENGTH ?? '32', 10)
              || 32
          )
        ),
        horizon: 5,
        transactionCostReturn: decisionContract.transactionCost,
        decisionPrice: decisionContract.decisionPrice,
        riskDistance: decisionContract.riskDistance,
        targetDistance: decisionContract.targetDistance,
        minimumRiskReward: decisionContract.minimumRiskReward,
        decisionContract,
        maxStateAgeSeconds: maximumStateAgeSeconds,
        now: nowIso,
        seed: 42
      });
      assertSpecialistShadowScope(output, 'cross_asset_gnn');
      outputs.push(await persistPredictedOutput(output, decisionContract));
    } catch (error) {
      outputs.push({
        ...specialistStatus('cross_asset_gnn', 'failed', [
          error instanceof Error ? error.message.slice(0, 180) : 'GNN_SHADOW_FAILED'
        ]),
        symbol: history.symbol
      });
    }
  }
  for (const symbol of unavailable) {
    outputs.push({
      ...specialistStatus('cross_asset_gnn', 'blocked', ['CLOSED_M1_HISTORY_UNAVAILABLE']),
      symbol
    });
  }

  for (const history of histories) {
    if (!visionEnabled) {
      outputs.push({
        ...specialistStatus('candlestick_vision', 'blocked', ['VISION_DISABLED_BY_CONFIG']),
        symbol: history.symbol
      });
      continue;
    }
    const decisionContract = decisionContracts.get(history.symbol);
    if (!decisionContract) {
      outputs.push({
        ...specialistStatus('candlestick_vision', 'blocked', [
          'SPECIALIST_EXACT_FIRST_PASSAGE_DECISION_CONTRACT_UNAVAILABLE'
        ]),
        symbol: history.symbol
      });
      continue;
    }
    try {
      const supervision = visionSupervisionBySymbol.get(history.symbol);
      const sharpContext = sharpContextBySymbol.get(history.symbol) ?? null;
      const output = await dependencies.vision({
        operation: 'candlestick_vision_train_predict',
        symbol: history.symbol,
        historicalWindows: visionReplayWindows(history, replayBySymbol),
        contextLength: 64,
        horizon: 5,
        sampleStride: Math.max(
          1,
          Math.min(
            15,
            Number.parseInt(environment.SPECIALIST_VISION_SAMPLE_STRIDE ?? '1', 10)
              || 1
          )
        ),
        epochs: Math.max(
          8,
          Math.min(
            36,
            Number.parseInt(environment.SPECIALIST_VISION_EPOCHS ?? '18', 10)
              || 18
          )
        ),
        supervision: supervision?.supervision
          ? compactVisionUnifiedSupervision(supervision.supervision)
          : null,
        supervisionBlockers: supervision?.blockers ?? [
          'VISION_EXACT_UNIFIED_SUPERVISION_UNAVAILABLE'
        ],
        sharpMoveContext: sharpContext,
        transactionCostReturn: decisionContract.transactionCost,
        decisionPrice: decisionContract.decisionPrice,
        riskDistance: decisionContract.riskDistance,
        targetDistance: decisionContract.targetDistance,
        minimumRiskReward: decisionContract.minimumRiskReward,
        decisionContract,
        maxStateAgeSeconds: maximumStateAgeSeconds,
        now: nowIso,
        seed: 42
      });
      assertSpecialistShadowScope(output, 'candlestick_vision');
      const sharpMoveSummary = sharpContext
        ? {
          contractVersion: sharpContext.contractVersion,
          definitionVersion: sharpContext.definitionVersion,
          contextChecksum: sharpContext.contextChecksum,
          ...summarizeCandlestickSharpContext(sharpContext),
          associationOnly: true,
          executionAuthority: false
        }
        : null;
      const enrichedOutput: SpecialistShadowStatus = sharpMoveSummary
        ? {
          ...output,
          trainingEvidence: {
            ...record(output.trainingEvidence),
            sharpMoveContext: sharpMoveSummary
          }
        }
        : output;
      outputs.push(await persistPredictedOutput(enrichedOutput, decisionContract));
    } catch (error) {
      const sharpContext = sharpContextBySymbol.get(history.symbol) ?? null;
      outputs.push({
        ...specialistStatus('candlestick_vision', 'failed', [
          error instanceof Error ? error.message.slice(0, 180) : 'VISION_SHADOW_FAILED'
        ]),
        symbol: history.symbol,
        ...(sharpContext ? {
          trainingEvidence: {
            sharpMoveContext: {
              contractVersion: sharpContext.contractVersion,
              definitionVersion: sharpContext.definitionVersion,
              contextChecksum: sharpContext.contextChecksum,
              ...summarizeCandlestickSharpContext(sharpContext),
              associationOnly: true,
              executionAuthority: false
            }
          }
        } : {})
      });
    }
  }
  for (const symbol of unavailable) {
    outputs.push({
      ...specialistStatus('candlestick_vision', 'blocked', ['CLOSED_M1_HISTORY_UNAVAILABLE']),
      symbol
    });
  }

  outputs.push(validateL2Snapshots(l2Snapshots, 10));
  outputs.forEach((output) => assertSpecialistShadowScope(output));
  const snapshot: SpecialistShadowSnapshot = {
    schemaVersion: 'specialist-shadow-snapshot-v1',
    generatedAt: now.toISOString(),
    stage: 'research_shadow',
    executionAllowed: false,
    fit: {
      contractVersion: 'specialist-input-fingerprint-v1',
      inputFingerprint,
      action: 'fit',
      reason: 'INPUT_CHANGED_OR_NO_CHECKPOINT',
      previousGeneratedAt: previous?.generatedAt ?? null
    },
    outputs,
    summary: {
      predicted: outputs.filter((output) => output.status === 'predicted').length,
      ready: outputs.filter((output) => output.status === 'ready').length,
      blocked: outputs.filter((output) => output.status === 'blocked').length,
      failed: outputs.filter((output) => output.status === 'failed').length,
      predictionsRecorded: recorded,
      predictionsUnchanged: unchanged
    }
  };
  await dependencies.persist(snapshot);
  return snapshot;
}

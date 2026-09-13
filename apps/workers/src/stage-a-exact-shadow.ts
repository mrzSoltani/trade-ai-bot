import { createHash, randomUUID } from 'node:crypto';
import { mkdir, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import path from 'node:path';
import {
  OPPORTUNITY_HYBRID_INPUT_VERSION,
  OPPORTUNITY_LABEL_CONTRACT_VERSION,
  OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES
} from './impulse-precursor-training';

export { OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES };

export const STAGE_A_SHADOW_PREDICTION_CONTRACT =
  'stage-a-shadow-decision-prediction-v1' as const;
export const STAGE_A_EXACT_EVIDENCE_CONTRACT =
  'impulse-precursor-decision-evidence-v1' as const;

type Direction = 'buy' | 'sell';
type Input = {
  decisionKey: string;
  symbol: string;
  trainingSymbol: string;
  direction: Direction;
  decisionAt: string;
  stateTimestamp: string;
  featureNames: string[];
  features: number[];
  featureVectorHash: string;
  marketStructureFeatureNames: string[];
  marketStructureFeatures: number[];
};
export type StageAForwardInput = Omit<Input,
  'decisionKey' | 'direction' | 'decisionAt'>;
export type StageAForwardResult = {
  status: 'predicted' | 'unavailable';
  availableAt: string;
  blocker: string | null;
  stateTimestamp: string;
  featureVectorHash: string;
  marketStructureFeatureVectorHash: string | null;
  hybridFeatureVectorHash: string | null;
  impulseProbability: number | null;
  modelVersion: string | null;
  artifactChecksum: string | null;
  artifactCreatedAt: string | null;
};

type Envelope<T> = { success?: boolean; data?: T; error?: string | null };
type Artifact = {
  contractVersion?: unknown;
  modelVersion?: unknown;
  modelType?: unknown;
  trainingSymbol?: unknown;
  algorithm?: unknown;
  artifactHash?: unknown;
  featureSet?: unknown;
  stateVersion?: unknown;
  featureSetVersion?: unknown;
  labelContract?: unknown;
  promotionGate?: unknown;
  createdAt?: unknown;
  pointInTimeSelection?: unknown;
  researchOnly?: unknown;
  executionAuthority?: unknown;
};
type Prediction = {
  model_version?: unknown;
  probabilities?: unknown;
  features_used?: unknown;
  feature_names?: unknown;
  lineage?: unknown;
};

const PROJECT_ROOT = path.resolve(__dirname, '../../..');
const inFlight = new Set<string>();
let persistenceTail: Promise<void> = Promise.resolve();
export const STAGE_A_SHADOW_LOG_RETENTION_CONTRACT =
  'stage-a-shadow-bounded-atomic-log-v1' as const;
const maximumLogRecords = (): number => Math.max(100, Math.min(
  20_000,
  Number.parseInt(process.env.STAGE_A_EXACT_SHADOW_MAX_RECORDS ?? '5000', 10) || 5000
));
const record = (value: unknown): Record<string, unknown> =>
  value && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};
const exactIso = (value: unknown): string | null => {
  const parsed = new Date(String(value ?? ''));
  return Number.isFinite(parsed.getTime()) ? parsed.toISOString() : null;
};
const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;
const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const inferenceBase = (): string =>
  (process.env.MODEL_INFERENCE_URL ?? 'http://localhost:5003').replace(/\/$/, '');
const secret = (): string => process.env.API_INTERNAL_SECRET
  ?? 'change_me_internal_secret_please_change';

export const stageAExactShadowLogPath = (
  configured = process.env.STAGE_A_EXACT_SHADOW_LOG_PATH
    ?? './storage/runtime/stage-a-exact-shadow-predictions.ndjson'
): string => path.isAbsolute(configured)
  ? path.resolve(configured)
  : path.resolve(PROJECT_ROOT, configured);

function exactStringArray(value: unknown): string[] {
  return Array.isArray(value)
    ? value.filter((item): item is string => typeof item === 'string')
    : [];
}

function inputBlocker(input: Input): string | null {
  const symbol = input.symbol.trim().toUpperCase();
  const trainingSymbol = input.trainingSymbol.trim().toUpperCase();
  const decisionAt = exactIso(input.decisionAt);
  const stateTimestamp = exactIso(input.stateTimestamp);
  const primaryHash = createHash('sha256')
    .update(JSON.stringify([input.featureNames, input.features]))
    .digest('hex');
  if (
    !input.decisionKey.trim() || !symbol || trainingSymbol !== symbol
    || !decisionAt || !stateTimestamp || Date.parse(stateTimestamp) > Date.parse(decisionAt)
    || Date.parse(decisionAt) - Date.parse(stateTimestamp) > 5 * 60_000
    || !/^[a-f0-9]{64}$/.test(input.featureVectorHash)
    || input.featureVectorHash !== primaryHash
    || input.featureNames.length !== 242 || input.features.length !== 242
    || input.features.some((value) => !Number.isFinite(value))
  ) return 'STAGEA_EXACT_PRIMARY_INPUT_INVALID';
  if (
    input.marketStructureFeatureNames.length !== OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES.length
    || input.marketStructureFeatures.length !== OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES.length
    || input.marketStructureFeatureNames.some(
      (name, index) => name !== OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES[index]
    )
    || input.marketStructureFeatures.some((value) => !Number.isFinite(value))
  ) return 'STAGEA_EXACT_HYBRID_INPUT_UNAVAILABLE';
  return null;
}

async function fetchArtifact(
  symbol: string,
  decisionAt: string,
  signal: AbortSignal = AbortSignal.timeout(10_000)
): Promise<Artifact | null> {
  const query = new URLSearchParams({ symbol, decisionAt });
  const response = await fetch(
    `${apiBase()}/v1/models/opportunity-stage-a/latest-exact-artifact?${query.toString()}`,
    {
      headers: { 'x-internal-secret': secret() },
      signal
    }
  );
  const envelope = await response.json().catch(() => null) as Envelope<Artifact> | null;
  if (!response.ok || envelope?.success !== true) return null;
  return envelope.data ?? null;
}

export async function computeStageAForwardShadow(
  input: StageAForwardInput
): Promise<StageAForwardResult> {
  // Keep the coordinator path strictly non-blocking: even validation and
  // hashing start in a later microtask, after the caller has received the
  // pending promise.
  await Promise.resolve();
  const startedAt = new Date().toISOString();
  const unavailable = (blocker: string): StageAForwardResult => ({
    status: 'unavailable', availableAt: new Date().toISOString(), blocker,
    stateTimestamp: input.stateTimestamp,
    featureVectorHash: input.featureVectorHash,
    marketStructureFeatureVectorHash: null,
    hybridFeatureVectorHash: null,
    impulseProbability: null,
    modelVersion: null,
    artifactChecksum: null,
    artifactCreatedAt: null
  });
  const synthetic: Input = {
    ...input,
    decisionKey: 'stage-a-forward-precompute',
    direction: 'buy',
    decisionAt: startedAt
  };
  const blocker = inputBlocker(synthetic);
  if (blocker) return unavailable(blocker);
  const timeoutMs = Math.max(100, Math.min(
    2_000,
    Number.parseInt(process.env.STAGE_A_FORWARD_COMPUTE_TIMEOUT_MS ?? '750', 10) || 750
  ));
  const signal = AbortSignal.timeout(timeoutMs);
  try {
    const artifact = await fetchArtifact(input.symbol, startedAt, signal);
    const artifactBlocker = validateArtifact(artifact, synthetic);
    if (artifactBlocker) return unavailable(artifactBlocker);
    const combinedFeatureNames = [
      ...input.featureNames,
      ...input.marketStructureFeatureNames
    ];
    const combinedFeatures = [...input.features, ...input.marketStructureFeatures];
    const marketStructureFeatureVectorHash = createHash('sha256')
      .update(JSON.stringify([
        input.marketStructureFeatureNames,
        input.marketStructureFeatures
      ]))
      .digest('hex');
    const hybridFeatureVectorHash = createHash('sha256')
      .update(JSON.stringify([combinedFeatureNames, combinedFeatures]))
      .digest('hex');
    const response = await fetch(`${inferenceBase()}/predict/technical`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        model_version: artifact!.modelVersion,
        model_type: 'unified_opportunity_5m',
        features: combinedFeatures,
        feature_names: combinedFeatureNames,
        timestamp: input.stateTimestamp,
        symbol: input.symbol,
        timeframe: 'M1'
      }),
      signal
    });
    const prediction = await response.json().catch(() => null) as Prediction | null;
    const probabilities = record(prediction?.probabilities);
    const impulseProbability = finite(probabilities['1']);
    const returnedNames = exactStringArray(prediction?.feature_names);
    const lineage = record(prediction?.lineage);
    if (
      !response.ok || prediction?.model_version !== artifact!.modelVersion
      || prediction?.features_used !== 272
      || returnedNames.length !== 272
      || returnedNames.some((name, index) => name !== combinedFeatureNames[index])
      || impulseProbability === null || impulseProbability < 0 || impulseProbability > 1
      || String(lineage.training_symbol ?? '').trim().toUpperCase() !== input.symbol
    ) return unavailable('STAGEA_EXACT_INFERENCE_CONTRACT_INVALID');
    return {
      status: 'predicted', availableAt: new Date().toISOString(), blocker: null,
      stateTimestamp: input.stateTimestamp,
      featureVectorHash: input.featureVectorHash,
      marketStructureFeatureVectorHash,
      hybridFeatureVectorHash,
      impulseProbability,
      modelVersion: String(artifact!.modelVersion),
      artifactChecksum: String(artifact!.artifactHash),
      artifactCreatedAt: exactIso(artifact!.createdAt)
    };
  } catch (error) {
    return unavailable((error as Error).name === 'TimeoutError'
      ? 'STAGEA_FORWARD_COMPUTE_TIMEOUT'
      : 'STAGEA_FORWARD_COMPUTE_FAILED');
  }
}

export async function materializeStageAForwardEvidence(input: {
  result: StageAForwardResult;
  decisionKey: string;
  symbol: string;
  trainingSymbol: string;
  direction: Direction;
  decisionTimestamp: string;
}): Promise<boolean> {
  const decisionAt = exactIso(input.decisionTimestamp);
  const result = input.result;
  if (
    result.status !== 'predicted' || !decisionAt
    || Date.parse(result.availableAt) > Date.parse(decisionAt)
    || result.impulseProbability === null || !result.modelVersion
    || !result.artifactChecksum || !result.marketStructureFeatureVectorHash
    || !result.hybridFeatureVectorHash
  ) return false;
  const core = {
    contractVersion: STAGE_A_SHADOW_PREDICTION_CONTRACT,
    decisionKey: input.decisionKey,
    symbol: input.symbol,
    trainingSymbol: input.trainingSymbol,
    direction: input.direction,
    decisionTimestamp: decisionAt,
    stateTimestamp: result.stateTimestamp,
    availableAt: result.availableAt,
    status: 'predicted',
    pointInTimeSafeInputs: true,
    predictionAvailableBeforeDecision: true,
    stateVersion: 'unified-market-v7',
    featureVectorHash: result.featureVectorHash,
    marketStructureFeatureVectorHash: result.marketStructureFeatureVectorHash,
    hybridFeatureVectorHash: result.hybridFeatureVectorHash,
    impulseProbability: result.impulseProbability,
    modelVersion: result.modelVersion,
    artifactChecksum: result.artifactChecksum,
    artifactCreatedAt: result.artifactCreatedAt,
    labelContractVersion: OPPORTUNITY_LABEL_CONTRACT_VERSION,
    inputContractVersion: OPPORTUNITY_HYBRID_INPUT_VERSION,
    researchOnly: true,
    executionAuthority: false,
    usedInRanking: false
  };
  await persistStageAShadowLogRecord({
    ...core,
    evidenceChecksum: createHash('sha256').update(JSON.stringify(core)).digest('hex')
  });
  return true;
}

function validateArtifact(artifact: Artifact | null, input: Input): string | null {
  if (!artifact) return 'STAGEA_PREQUENTIAL_ARTIFACT_UNAVAILABLE';
  const createdAt = exactIso(artifact.createdAt);
  const decisionAt = exactIso(input.decisionAt)!;
  const featureSet = exactStringArray(artifact.featureSet);
  const label = record(artifact.labelContract);
  const gate = record(artifact.promotionGate);
  if (
    artifact.contractVersion !== 'opportunity-stage-a-exact-artifact-v1'
    || artifact.modelType !== 'unified_opportunity_5m'
    || String(artifact.trainingSymbol ?? '').trim().toUpperCase() !== input.symbol
    || typeof artifact.modelVersion !== 'string' || !artifact.modelVersion
    || !/^[a-f0-9]{64}$/.test(String(artifact.artifactHash ?? ''))
    || artifact.stateVersion !== OPPORTUNITY_HYBRID_INPUT_VERSION
    || artifact.featureSetVersion !== OPPORTUNITY_HYBRID_INPUT_VERSION
    || label.version !== OPPORTUNITY_LABEL_CONTRACT_VERSION
    || gate.passed !== true
    || artifact.pointInTimeSelection !== true
    || artifact.researchOnly !== true || artifact.executionAuthority !== false
    || !createdAt || Date.parse(createdAt) > Date.parse(decisionAt)
    || featureSet.length !== 272
    || featureSet.some((name, index) => name !== [
      ...input.featureNames,
      ...input.marketStructureFeatureNames
    ][index])
  ) return 'STAGEA_PREQUENTIAL_ARTIFACT_CONTRACT_INVALID';
  return null;
}

export async function persistStageAShadowLogRecord(
  value: Record<string, unknown>
): Promise<void> {
  const target = stageAExactShadowLogPath();
  const operation = persistenceTail.then(async () => {
    await mkdir(path.dirname(target), { recursive: true });
    let lines: string[] = [];
    let corruptRecords = 0;
    try {
      const raw = await readFile(target, 'utf8');
      // A prior crash may leave a partial final line. Only individually valid
      // JSON objects survive compaction; no corrupt bytes enter evidence.
      for (const line of raw.split(/\r?\n/).filter(Boolean)) {
        try {
          const parsed = JSON.parse(line) as unknown;
          if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) lines.push(line);
          else corruptRecords += 1;
        } catch { corruptRecords += 1; }
      }
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') corruptRecords += 1;
    }
    const limit = maximumLogRecords();
    const droppedRecords = Math.max(0, lines.length + 1 - limit);
    lines = lines.slice(Math.max(0, lines.length - (limit - 1)));
    const stored = {
      ...value,
      storageRetention: {
        contractVersion: STAGE_A_SHADOW_LOG_RETENTION_CONTRACT,
        maximumRecords: limit,
        droppedRecords,
        corruptRecords,
        atomicRewrite: true
      }
    };
    lines.push(JSON.stringify(stored));
    const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
    await writeFile(temporary, `${lines.join('\n')}\n`, { encoding: 'utf8', flag: 'wx' });
    try {
      await rename(temporary, target);
    } finally {
      await unlink(temporary).catch((error: NodeJS.ErrnoException) => {
        if (error.code !== 'ENOENT') throw error;
      });
    }
  });
  persistenceTail = operation.catch(() => undefined);
  return operation;
}

/**
 * Non-authoritative Stage-A producer. The caller intentionally does not await
 * it; failure cannot delay or alter the Unified decision/order/risk path.
 */
export async function recordStageAExactShadowPrediction(input: Input): Promise<void> {
  if ((process.env.STAGE_A_EXACT_SHADOW_ENABLED ?? 'true').toLowerCase() !== 'true') return;
  if (inFlight.has(input.decisionKey) || inFlight.size >= 32) return;
  inFlight.add(input.decisionKey);
  try {
    const blocker = inputBlocker(input);
    if (blocker) {
      await persistStageAShadowLogRecord({
        contractVersion: STAGE_A_SHADOW_PREDICTION_CONTRACT,
        decisionKey: input.decisionKey,
        symbol: input.symbol,
        direction: input.direction,
        decisionTimestamp: input.decisionAt,
        stateTimestamp: input.stateTimestamp,
        availableAt: new Date().toISOString(),
        status: 'unavailable',
        blocker,
        researchOnly: true,
        executionAuthority: false
      });
      return;
    }
    const artifact = await fetchArtifact(input.symbol, input.decisionAt);
    const artifactBlocker = validateArtifact(artifact, input);
    if (artifactBlocker) {
      await persistStageAShadowLogRecord({
        contractVersion: STAGE_A_SHADOW_PREDICTION_CONTRACT,
        decisionKey: input.decisionKey,
        symbol: input.symbol,
        direction: input.direction,
        decisionTimestamp: input.decisionAt,
        stateTimestamp: input.stateTimestamp,
        availableAt: new Date().toISOString(),
        status: 'unavailable',
        blocker: artifactBlocker,
        researchOnly: true,
        executionAuthority: false
      });
      return;
    }
    const combinedFeatureNames = [
      ...input.featureNames,
      ...input.marketStructureFeatureNames
    ];
    const combinedFeatures = [...input.features, ...input.marketStructureFeatures];
    const hybridFeatureVectorHash = createHash('sha256')
      .update(JSON.stringify([combinedFeatureNames, combinedFeatures]))
      .digest('hex');
    const response = await fetch(`${inferenceBase()}/predict/technical`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        model_version: artifact!.modelVersion,
        model_type: 'unified_opportunity_5m',
        features: combinedFeatures,
        feature_names: combinedFeatureNames,
        timestamp: input.stateTimestamp,
        symbol: input.symbol,
        timeframe: 'M1'
      }),
      signal: AbortSignal.timeout(45_000)
    });
    const prediction = await response.json().catch(() => null) as Prediction | null;
    const probabilities = record(prediction?.probabilities);
    const impulseProbability = finite(probabilities['1']);
    const returnedNames = exactStringArray(prediction?.feature_names);
    const lineage = record(prediction?.lineage);
    if (
      !response.ok || prediction?.model_version !== artifact!.modelVersion
      || prediction?.features_used !== 272
      || returnedNames.length !== 272
      || returnedNames.some((name, index) => name !== combinedFeatureNames[index])
      || impulseProbability === null || impulseProbability < 0 || impulseProbability > 1
      || String(lineage.training_symbol ?? '').trim().toUpperCase() !== input.symbol
    ) throw new Error('STAGEA_EXACT_INFERENCE_CONTRACT_INVALID');
    const availableAt = new Date().toISOString();
    const core = {
      contractVersion: STAGE_A_SHADOW_PREDICTION_CONTRACT,
      decisionKey: input.decisionKey,
      symbol: input.symbol,
      trainingSymbol: input.trainingSymbol,
      direction: input.direction,
      decisionTimestamp: input.decisionAt,
      stateTimestamp: input.stateTimestamp,
      availableAt,
      status: 'predicted',
      pointInTimeSafeInputs: true,
      predictionAvailableBeforeDecision:
        Date.parse(availableAt) <= Date.parse(input.decisionAt),
      stateVersion: 'unified-market-v7',
      featureVectorHash: input.featureVectorHash,
      marketStructureFeatureVectorHash: createHash('sha256')
        .update(JSON.stringify([
          input.marketStructureFeatureNames,
          input.marketStructureFeatures
        ]))
        .digest('hex'),
      hybridFeatureVectorHash,
      impulseProbability,
      modelVersion: artifact!.modelVersion,
      artifactChecksum: artifact!.artifactHash,
      artifactCreatedAt: exactIso(artifact!.createdAt),
      labelContractVersion: OPPORTUNITY_LABEL_CONTRACT_VERSION,
      inputContractVersion: OPPORTUNITY_HYBRID_INPUT_VERSION,
      researchOnly: true,
      executionAuthority: false,
      usedInRanking: false
    };
    await persistStageAShadowLogRecord({
      ...core,
      evidenceChecksum: createHash('sha256').update(JSON.stringify(core)).digest('hex')
    });
  } finally {
    inFlight.delete(input.decisionKey);
  }
}

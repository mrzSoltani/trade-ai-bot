import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  computeStageAForwardShadow,
  materializeStageAForwardEvidence,
  OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES,
  persistStageAShadowLogRecord
} from '../src/stage-a-exact-shadow';

const primaryNames = Array.from({ length: 242 }, (_, index) => `feature_${index}`);
const primaryValues = Array.from({ length: 242 }, () => 0);
const featureVectorHash = createHash('sha256')
  .update(JSON.stringify([primaryNames, primaryValues]))
  .digest('hex');

test('qualifying Stage-A forward result is materialized on the exact issuance clock', async () => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'stage-a-exact-'));
  const target = path.join(directory, 'evidence.ndjson');
  const previous = process.env.STAGE_A_EXACT_SHADOW_LOG_PATH;
  process.env.STAGE_A_EXACT_SHADOW_LOG_PATH = target;
  try {
    const written = await materializeStageAForwardEvidence({
      result: {
        status: 'predicted',
        availableAt: '2026-08-21T12:00:00.500Z',
        blocker: null,
        stateTimestamp: '2026-08-21T12:00:00.000Z',
        featureVectorHash,
        marketStructureFeatureVectorHash: 'a'.repeat(64),
        hybridFeatureVectorHash: 'b'.repeat(64),
        impulseProbability: .73,
        modelVersion: 'stage-a-xau-v1',
        artifactChecksum: 'c'.repeat(64),
        artifactCreatedAt: '2026-08-21T11:00:00.000Z'
      },
      decisionKey: 'unified:XAUUSD:decision-1',
      symbol: 'XAUUSD',
      trainingSymbol: 'XAUUSD',
      direction: 'buy',
      decisionTimestamp: '2026-08-21T12:00:00.750Z'
    });
    assert.equal(written, true);
    const row = JSON.parse((await readFile(target, 'utf8')).trim()) as Record<string, any>;
    assert.equal(row.predictionAvailableBeforeDecision, true);
    assert.equal(row.availableAt, '2026-08-21T12:00:00.500Z');
    assert.equal(row.decisionTimestamp, '2026-08-21T12:00:00.750Z');
    assert.equal(row.executionAuthority, false);
    assert.equal(row.storageRetention.atomicRewrite, true);
  } finally {
    if (previous === undefined) delete process.env.STAGE_A_EXACT_SHADOW_LOG_PATH;
    else process.env.STAGE_A_EXACT_SHADOW_LOG_PATH = previous;
    await rm(directory, { recursive: true, force: true });
  }
});

test('Stage-A precompute timeout is bounded and can be launched without awaiting the decision path', async () => {
  const previousFetch = globalThis.fetch;
  const previousTimeout = process.env.STAGE_A_FORWARD_COMPUTE_TIMEOUT_MS;
  let callerHasReturned = false;
  let fetchStartedAfterReturn = false;
  process.env.STAGE_A_FORWARD_COMPUTE_TIMEOUT_MS = '100';
  globalThis.fetch = ((_url: string | URL | Request, init?: RequestInit) => {
    fetchStartedAfterReturn = callerHasReturned;
    return new Promise<Response>((_resolve, reject) => {
      init?.signal?.addEventListener('abort', () => reject(
        Object.assign(new Error('aborted'), { name: 'TimeoutError' })
      ), { once: true });
    });
  }) as typeof fetch;
  try {
    const started = Date.now();
    const pending = computeStageAForwardShadow({
      symbol: 'XAUUSD', trainingSymbol: 'XAUUSD',
      stateTimestamp: new Date().toISOString(),
      featureNames: primaryNames, features: primaryValues, featureVectorHash,
      marketStructureFeatureNames: [...OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES],
      marketStructureFeatures: Array.from({ length: 30 }, () => 0)
    });
    callerHasReturned = true;
    assert.ok(pending instanceof Promise);
    const result = await pending;
    assert.equal(fetchStartedAfterReturn, true, 'precompute work must begin after control returns');
    assert.equal(result.status, 'unavailable');
    assert.equal(result.blocker, 'STAGEA_FORWARD_COMPUTE_TIMEOUT');
    assert.ok(Date.now() - started < 2_000);
  } finally {
    globalThis.fetch = previousFetch;
    if (previousTimeout === undefined) delete process.env.STAGE_A_FORWARD_COMPUTE_TIMEOUT_MS;
    else process.env.STAGE_A_FORWARD_COMPUTE_TIMEOUT_MS = previousTimeout;
  }
});

test('Stage-A log repairs a corrupt tail and retains a deterministic bounded record count', async () => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'stage-a-retention-'));
  const target = path.join(directory, 'evidence.ndjson');
  const previousPath = process.env.STAGE_A_EXACT_SHADOW_LOG_PATH;
  const previousLimit = process.env.STAGE_A_EXACT_SHADOW_MAX_RECORDS;
  process.env.STAGE_A_EXACT_SHADOW_LOG_PATH = target;
  process.env.STAGE_A_EXACT_SHADOW_MAX_RECORDS = '100';
  try {
    await writeFile(target, '{"valid":true}\n{"partial":', 'utf8');
    await persistStageAShadowLogRecord({ sequence: 0 });
    let lines = (await readFile(target, 'utf8')).trim().split(/\r?\n/);
    assert.equal(JSON.parse(lines.at(-1)!).storageRetention.corruptRecords, 1);
    for (let sequence = 1; sequence <= 105; sequence += 1) {
      await persistStageAShadowLogRecord({ sequence });
    }
    lines = (await readFile(target, 'utf8')).trim().split(/\r?\n/);
    assert.equal(lines.length, 100);
    const values = lines.map((line) => JSON.parse(line) as Record<string, any>);
    assert.equal(values.at(-1)!.sequence, 105);
    assert.equal(values.at(-1)!.storageRetention.maximumRecords, 100);
    assert.ok(values.at(-1)!.storageRetention.droppedRecords >= 1);
  } finally {
    if (previousPath === undefined) delete process.env.STAGE_A_EXACT_SHADOW_LOG_PATH;
    else process.env.STAGE_A_EXACT_SHADOW_LOG_PATH = previousPath;
    if (previousLimit === undefined) delete process.env.STAGE_A_EXACT_SHADOW_MAX_RECORDS;
    else process.env.STAGE_A_EXACT_SHADOW_MAX_RECORDS = previousLimit;
    await rm(directory, { recursive: true, force: true });
  }
});

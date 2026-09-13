import 'reflect-metadata';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import {
  ModelRegistryService,
  replaceableUnifiedDecisionExecutionStatuses
} from '../src/models/model-registry.module';

type Document = Record<string, any>;
type DuplicateIndex = 'decisionKey' | 'decisionId';

const clone = <T>(value: T): T => structuredClone(value);
const owns = (value: Document, key: string): boolean =>
  Object.prototype.hasOwnProperty.call(value, key);

const conditionMatches = (actual: unknown, expected: unknown): boolean => {
  if (expected && typeof expected === 'object' && !Array.isArray(expected)) {
    const operators = expected as Document;
    if ('$exists' in operators) {
      return (actual !== undefined) === (operators.$exists === true);
    }
  }
  if (actual instanceof Date && expected instanceof Date) {
    return actual.getTime() === expected.getTime();
  }
  return assert.deepEqual(actual, expected) === undefined;
};

const filterMatches = (document: Document, filter: Document): boolean =>
  Object.entries(filter).every(([field, expected]) => {
    if (
      expected
      && typeof expected === 'object'
      && !Array.isArray(expected)
      && '$exists' in expected
    ) {
      return owns(document, field) === ((expected as Document).$exists === true);
    }
    try {
      return conditionMatches(document[field], expected);
    } catch {
      return false;
    }
  });

const createServiceHarness = (): {
  service: ModelRegistryService;
  stored: () => Document | null;
  seed: (document: Document) => void;
  mutateAfterNextRead: (mutator: (document: Document) => Document) => void;
  duplicateOnNextInsert: (document: Document, index?: DuplicateIndex) => void;
  counts: () => { reads: number; updates: number };
} => {
  let stored: Document | null = null;
  let sequence = 0;
  let reads = 0;
  let updates = 0;
  let afterRead: ((document: Document) => Document) | undefined;
  let duplicateInsert:
    | { document: Document; index: DuplicateIndex }
    | undefined;
  const normalizeSeed = (document: Document): Document => ({
    _id: document._id ?? `fake-journal-${++sequence}`,
    createdAt: document.createdAt ?? new Date('2026-08-18T08:00:00.000Z'),
    updatedAt: document.updatedAt ?? new Date('2026-08-18T08:00:00.000Z'),
    ...clone(document)
  });
  const unifiedDecisions = {
    findOne: (filter: Document) => ({
      lean: async () => {
        reads += 1;
        const snapshot = stored && filterMatches(stored, filter)
          ? clone(stored)
          : null;
        if (afterRead && stored) {
          const mutator = afterRead;
          afterRead = undefined;
          stored = normalizeSeed(mutator(clone(stored)));
        }
        return snapshot;
      }
    }),
    updateOne: async (
      filter: Document,
      update: Document,
      options: Document = {}
    ) => {
      updates += 1;
      if (options.upsert === true && duplicateInsert) {
        const injected = duplicateInsert;
        duplicateInsert = undefined;
        stored = normalizeSeed(injected.document);
        const error = Object.assign(new Error('E11000 duplicate key'), {
          code: 11_000,
          keyPattern: { [injected.index]: 1 },
          keyValue: { [injected.index]: stored[injected.index] }
        });
        throw error;
      }
      if (stored && filterMatches(stored, filter)) {
        for (const [field, value] of Object.entries(update.$set ?? {})) {
          stored[field] = clone(value);
        }
        return { upsertedCount: 0, matchedCount: 1, modifiedCount: 1 };
      }
      if (options.upsert === true) {
        stored = normalizeSeed(update.$setOnInsert ?? {});
        return { upsertedCount: 1, matchedCount: 0, modifiedCount: 0 };
      }
      return { upsertedCount: 0, matchedCount: 0, modifiedCount: 0 };
    }
  };
  return {
    service: new ModelRegistryService(
      {} as never,
      {} as never,
      {} as never,
      unifiedDecisions as never,
      {} as never,
      {} as never,
      {} as never,
      {} as never
    ),
    stored: () => stored ? clone(stored) : null,
    seed: (document) => {
      stored = normalizeSeed(document);
    },
    mutateAfterNextRead: (mutator) => {
      afterRead = mutator;
    },
    duplicateOnNextInsert: (document, index = 'decisionKey') => {
      duplicateInsert = { document: clone(document), index };
    },
    counts: () => ({ reads, updates })
  };
};

const featureNames = Array.from({ length: 242 }, (_, index) => `f_${index}`);
const features = featureNames.map((_, index) => index / 242);
const featureVectorHash = createHash('sha256')
  .update(JSON.stringify([featureNames, features]))
  .digest('hex');
const sourceModelVersions = Object.fromEntries(Object.entries({
  unified5m: 'eurusd-5m-v1',
  unified15m: 'eurusd-15m-v1',
  unified30m: 'eurusd-30m-v1'
}).sort(([left], [right]) => left.localeCompare(right)));
const sourceModelVersionsHash = createHash('sha256')
  .update(JSON.stringify(sourceModelVersions))
  .digest('hex');

let decisionSequence = 0;
const decisionPayload = (_suffix: string): Document => {
  const timestamp = new Date(
    Date.parse('2026-08-18T08:13:00.000Z') + decisionSequence++ * 60_000
  ).toISOString();
  return {
    decisionKey: `unified:unified-market-v7:bundle-eurusd-rejected-v1:EURUSD:${timestamp}:learning_canary`,
    symbol: 'EURUSD',
    timestamp,
    bundleId: 'bundle-eurusd-rejected-v1',
    decision: 'learning_canary',
    action: 'buy',
    dominantDirection: 'buy',
    executionStage: 'learning_canary',
    executionEligible: false,
    shadowDecision: 'buy',
    confidence: .6,
    edgeR: .25,
    newsBlackout: false,
    newsQuality: 'observed',
    newsScore: 0,
    newsConflict: false,
    calendarQuality: 'observed',
    heads: [],
    reasons: [],
    riskDecision: { proposedDecision: 'buy', decisionGatePassed: true },
    featureNames,
    features,
    featureVectorHash,
    stateVersion: 'unified-market-v7',
    labelContractVersion: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
    trainingSymbol: 'EURUSD',
    coordinatorBundleId: 'bundle-eurusd-rejected-v1',
    sourceModelVersions,
    sourceModelVersionsHash,
    featureCount: 242,
    trainingScopeContract: 'single-symbol-supervised-v1',
    experienceUse: 'explicit_tagged_experience_only',
    explorationOnly: true,
    promotionEligible: false,
    approvedPerformanceEligible: false,
    automaticApprovalAllowed: false
  };
};

const filledTelemetry = (signalId: string): Document => ({
  signalId,
  demoExecution: 'filled',
  executionSnapshot: {
    status: 'filled',
    signalId,
    accepted: true,
    blocked: false,
    source: 'demo',
    accountMode: 'demo'
  }
});

const injectedJournal = (
  common: Document,
  status: 'not_attempted' | 'filled',
  signalId?: string
): Document => ({
  _id: `injected-${status}`,
  decisionKey: common.decisionKey,
  action: common.action,
  confidence: common.confidence,
  immutableCoreMarker: `winner-${status}`,
  createdAt: new Date('2026-08-18T08:00:00.000Z'),
  updatedAt: new Date('2026-08-18T08:00:00.000Z'),
  ...(signalId ? { signalId } : {}),
  ...(status === 'filled' ? { demoExecution: 'filled' } : {}),
  executionSnapshot: {
    status,
    ...(signalId ? { signalId } : {}),
    accepted: status === 'filled',
    blocked: false,
    source: 'demo',
    accountMode: 'demo'
  }
});

test('execution status precedence is monotonic and terminal states are fail-closed', () => {
  assert.deepEqual(
    replaceableUnifiedDecisionExecutionStatuses('not_attempted'),
    ['not_attempted']
  );
  assert.equal(replaceableUnifiedDecisionExecutionStatuses('filled'), null);
  const failed = replaceableUnifiedDecisionExecutionStatuses('failed');
  assert.ok(failed?.includes('not_attempted'));
  assert.ok(failed?.includes('accepted'));
  assert.ok(failed?.includes('failed'));
  assert.equal(failed?.includes('blocked'), false);
  assert.equal(failed?.includes('filled'), false);
});

test('filled survives weak replay and the first decision core remains immutable', async () => {
  const { service, stored } = createServiceHarness();
  const common = decisionPayload('filled-replay');
  const pre = await service.recordUnifiedDecision({
    ...common,
    executionSnapshot: {
      status: 'not_attempted',
      accepted: false,
      blocked: false,
      source: 'demo'
    }
  } as never);
  const insertedCore = stored()!;
  const final = await service.recordUnifiedDecision({
    ...common,
    action: 'sell',
    confidence: .99,
    reasons: ['MUTATED_FINAL_CORE'],
    ...filledTelemetry('ulcan_signal_v1')
  } as never);
  await service.recordUnifiedDecision({
    ...common,
    demoExecution: 'not_attempted:duplicate_candle',
    executionSnapshot: {
      status: 'not_attempted',
      accepted: false,
      blocked: false,
      source: 'demo'
    }
  } as never);

  assert.equal(pre.created, true);
  assert.equal(final.created, false);
  assert.equal(stored()!.action, insertedCore.action);
  assert.equal(stored()!.confidence, insertedCore.confidence);
  assert.deepEqual(stored()!.reasons, insertedCore.reasons);
  assert.equal(stored()!.executionSnapshot.status, 'filled');
  assert.equal(stored()!.executionSnapshot.signalId, 'ulcan_signal_v1');
  assert.equal(stored()!.demoExecution, 'filled');
});

test('same-filled contradictory, null and sparse replays preserve the full tuple', async () => {
  const { service, stored } = createServiceHarness();
  const common = decisionPayload('filled-immutable');
  await service.recordUnifiedDecision({
    ...common,
    ...filledTelemetry('immutable_signal')
  } as never);
  const firstFill = stored()!;

  await service.recordUnifiedDecision({
    ...common,
    signalId: 'immutable_signal',
    demoExecution: 'filled:contradictory_replay',
    executionSnapshot: {
      status: 'filled',
      signalId: 'immutable_signal',
      accepted: false,
      blocked: true,
      source: null,
      accountMode: null
    }
  } as never);
  assert.deepEqual(stored(), firstFill);

  await service.recordUnifiedDecision({
    ...common,
    executionSnapshot: { status: 'filled' }
  } as never);
  assert.deepEqual(stored(), firstFill);

  await assert.rejects(
    service.recordUnifiedDecision({
      ...common,
      signalId: 'immutable_signal',
      demoExecution: 'failed:contradicts_filled',
      executionSnapshot: {
        status: 'filled',
        signalId: 'immutable_signal'
      }
    } as never),
    /UNIFIED_DECISION_EXECUTION_TELEMETRY_CONFLICT/
  );
  assert.deepEqual(stored(), firstFill);
});

test('blocked and failed survive weak and sibling-terminal replays', async () => {
  for (const status of ['blocked', 'failed'] as const) {
    const { service, stored } = createServiceHarness();
    const common = decisionPayload(`terminal-${status}`);
    await service.recordUnifiedDecision({
      ...common,
      signalId: `signal_${status}`,
      demoExecution: `${status}:terminal_reason`,
      executionSnapshot: {
        status,
        signalId: `signal_${status}`,
        accepted: false,
        blocked: true,
        source: 'demo'
      }
    } as never);
    const terminal = stored()!;
    const sibling = status === 'blocked' ? 'failed' : 'blocked';
    await service.recordUnifiedDecision({
      ...common,
      demoExecution: 'not_attempted:duplicate',
      executionSnapshot: { status: 'not_attempted' }
    } as never);
    await service.recordUnifiedDecision({
      ...common,
      demoExecution: `${sibling}:late_sibling`,
      executionSnapshot: { status: sibling }
    } as never);
    assert.deepEqual(stored(), terminal);
  }
});

test('filled is the unique promotion above a prior terminal failure', async () => {
  const { service, stored } = createServiceHarness();
  const common = decisionPayload('failed-then-filled');
  await service.recordUnifiedDecision({
    ...common,
    signalId: 'same_signal',
    demoExecution: 'failed:transport_timeout',
    executionSnapshot: {
      status: 'failed',
      signalId: 'same_signal',
      accepted: false,
      blocked: true,
      source: 'demo',
      accountMode: 'demo'
    }
  } as never);
  await service.recordUnifiedDecision({
    ...common,
    ...filledTelemetry('same_signal'),
    executionSnapshot: {
      status: 'filled',
      signalId: 'same_signal'
    }
  } as never);
  assert.equal(stored()!.executionSnapshot.status, 'filled');
  assert.equal(stored()!.executionSnapshot.accepted, true);
  assert.equal(stored()!.executionSnapshot.blocked, false);
  assert.equal(stored()!.executionSnapshot.source, 'demo');
  assert.equal(stored()!.executionSnapshot.accountMode, 'demo');
  assert.equal(stored()!.demoExecution, 'filled');
});

test('top-level signal conflict rejects before mutating any core or telemetry field', async () => {
  const { service, stored } = createServiceHarness();
  const common = decisionPayload('signal-conflict');
  await service.recordUnifiedDecision({
    ...common,
    ...filledTelemetry('original_signal')
  } as never);
  const before = stored()!;

  await assert.rejects(
    service.recordUnifiedDecision({
      ...common,
      action: 'sell',
      confidence: .01,
      reasons: ['MUST_NOT_PERSIST'],
      ...filledTelemetry('different_signal')
    } as never),
    /UNIFIED_DECISION_SIGNAL_ID_CONFLICT/
  );
  assert.deepEqual(stored(), before);
});

test('legacy nested-only signal conflict is fail-closed and deep-immutable', async () => {
  const harness = createServiceHarness();
  const common = decisionPayload('legacy-nested-conflict');
  harness.seed({
    ...injectedJournal(common, 'filled'),
    executionSnapshot: {
      status: 'filled',
      signalId: 'legacy_signal',
      accepted: true,
      blocked: false,
      source: 'demo'
    }
  });
  const before = harness.stored()!;

  await assert.rejects(
    harness.service.recordUnifiedDecision({
      ...common,
      executionSnapshot: {
        status: 'filled',
        signalId: 'different_nested_signal'
      }
    } as never),
    /UNIFIED_DECISION_SIGNAL_ID_CONFLICT/
  );
  assert.deepEqual(harness.stored(), before);
});

test('mismatched request identities and statusless tuple make zero database calls', async () => {
  const harness = createServiceHarness();
  const common = decisionPayload('invalid-request-tuple');
  await assert.rejects(
    harness.service.recordUnifiedDecision({
      ...common,
      signalId: 'top_signal',
      executionSnapshot: {
        status: 'filled',
        signalId: 'nested_signal'
      }
    } as never),
    /UNIFIED_DECISION_SIGNAL_ID_CONFLICT/
  );
  assert.deepEqual(harness.counts(), { reads: 0, updates: 0 });

  await assert.rejects(
    harness.service.recordUnifiedDecision({
      ...common,
      signalId: 'statusless_signal',
      executionSnapshot: { source: 'demo' }
    } as never),
    /UNIFIED_DECISION_EXECUTION_TELEMETRY_CONFLICT/
  );
  assert.deepEqual(harness.counts(), { reads: 0, updates: 0 });
});

test('a CAS race retries against the winner and cannot downgrade its fill', async () => {
  const harness = createServiceHarness();
  const common = decisionPayload('cas-race');
  await harness.service.recordUnifiedDecision({
    ...common,
    executionSnapshot: { status: 'not_attempted', source: 'demo' }
  } as never);
  const immutableCore = harness.stored()!;
  harness.mutateAfterNextRead((document) => ({
    ...document,
    ...filledTelemetry('concurrent_fill'),
    updatedAt: new Date(document.updatedAt.getTime() + 50)
  }));

  await harness.service.recordUnifiedDecision({
    ...common,
    demoExecution: 'blocked:late_writer',
    executionSnapshot: {
      status: 'blocked',
      accepted: false,
      blocked: true,
      source: 'demo'
    }
  } as never);
  assert.equal(harness.stored()!.executionSnapshot.status, 'filled');
  assert.equal(harness.stored()!.signalId, 'concurrent_fill');
  assert.equal(harness.stored()!.demoExecution, 'filled');
  assert.equal(harness.stored()!.action, immutableCore.action);
});

test('concurrent first writes converge weak versus filled to filled', async () => {
  const harness = createServiceHarness();
  const common = decisionPayload('concurrent-first-write');
  const [weak, filled] = await Promise.all([
    harness.service.recordUnifiedDecision({
      ...common,
      executionSnapshot: { status: 'not_attempted', source: 'demo' }
    } as never),
    harness.service.recordUnifiedDecision({
      ...common,
      ...filledTelemetry('concurrent_signal')
    } as never)
  ]);
  assert.equal(Number(weak.created) + Number(filled.created), 1);
  assert.equal(harness.stored()!.executionSnapshot.status, 'filled');
  assert.equal(harness.stored()!.signalId, 'concurrent_signal');
  assert.equal(harness.stored()!.demoExecution, 'filled');
});

test('same-key E11000 retries idempotently and converges strongest in both orders', async () => {
  for (const winner of ['not_attempted', 'filled'] as const) {
    const harness = createServiceHarness();
    const common = decisionPayload(`e11000-${winner}`);
    harness.duplicateOnNextInsert(
      injectedJournal(
        common,
        winner,
        winner === 'filled' ? 'duplicate_signal' : undefined
      )
    );
    const incoming = winner === 'filled'
      ? {
        executionSnapshot: { status: 'not_attempted', source: 'demo' }
      }
      : filledTelemetry('duplicate_signal');
    const result = await harness.service.recordUnifiedDecision({
      ...common,
      ...incoming
    } as never);
    assert.equal(result.created, false);
    assert.equal(harness.stored()!.executionSnapshot.status, 'filled');
    assert.equal(harness.stored()!.signalId, 'duplicate_signal');
    assert.equal(harness.stored()!.immutableCoreMarker, `winner-${winner}`);
  }
});

test('an unrelated E11000 is rethrown instead of entering same-key retry', async () => {
  const harness = createServiceHarness();
  const common = decisionPayload('unrelated-e11000');
  harness.duplicateOnNextInsert(
    injectedJournal(common, 'not_attempted'),
    'decisionId'
  );
  await assert.rejects(
    harness.service.recordUnifiedDecision({
      ...common,
      executionSnapshot: { status: 'not_attempted' }
    } as never),
    /E11000 duplicate key/
  );
  assert.equal(harness.counts().reads, 1);
  assert.equal(harness.counts().updates, 1);
});

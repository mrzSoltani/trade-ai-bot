import assert from 'node:assert/strict';
import test from 'node:test';
import { isLowMemorySerializedTask } from '../src/low-memory-scheduling';
import {
  SerialHeavyTaskScheduler,
  serialTaskLimits,
  withoutSerialTaskContext,
  type SerialTaskSchedulerEvent
} from '../src/serial-heavy-task-scheduler';

const nextTurn = (): Promise<void> => new Promise((resolve) => setImmediate(resolve));

test('no-argument adapter never leaks scheduler context into a force flag', async () => {
  let received: unknown = 'not-called';
  const scheduler = new SerialHeavyTaskScheduler({ watchdogIntervalMs: 60_000 });
  try {
    const forceAwareCallback = async (force: unknown = false): Promise<void> => {
      received = force;
    };
    const submission = scheduler.submit(
      'news_language_training',
      withoutSerialTaskContext(forceAwareCallback)
    );
    await submission.completion;
    assert.equal(received, false);
  } finally {
    scheduler.dispose();
  }
});

test('a never-resolving task is marked overdue but never releases the serial lane', async () => {
  let now = 1_000;
  let release!: () => void;
  const blocker = new Promise<void>((resolve) => { release = resolve; });
  const started: string[] = [];
  const scheduler = new SerialHeavyTaskScheduler({
    clock: () => now,
    watchdogIntervalMs: 60_000
  });
  try {
    const first = scheduler.submit('neural_patchtst_training', async () => {
      started.push('first');
      await blocker;
    }, { maxRuntimeMs: 100 });
    const second = scheduler.submit('rl_training', async () => {
      started.push('second');
    });

    now = 1_500;
    const overdue = scheduler.checkDeadlines();
    assert.equal(overdue.active?.name, 'neural_patchtst_training');
    assert.equal(overdue.active?.overdueRuntime, true);
    assert.equal(overdue.active?.abortRequested, false);
    assert.deepEqual(started, ['first']);

    await nextTurn();
    assert.deepEqual(started, ['first']);
    release();
    await Promise.all([first.completion, second.completion]);
    assert.deepEqual(started, ['first', 'second']);
  } finally {
    scheduler.dispose();
  }
});

test('priority selects Unified/RL before neural/foundation while preserving FIFO inside a priority', async () => {
  let now = 10_000;
  let release!: () => void;
  const blocker = new Promise<void>((resolve) => { release = resolve; });
  const order: string[] = [];
  const scheduler = new SerialHeavyTaskScheduler({ clock: () => now, watchdogIntervalMs: 60_000 });
  try {
    const active = scheduler.submit('impulse_precursor_training', async () => {
      order.push('active');
      await blocker;
    });
    now += 1;
    const neuralA = scheduler.submit('neural_patchtst_training', async () => { order.push('neural-a'); });
    now += 1;
    const foundation = scheduler.submit('foundation_inference', async () => { order.push('foundation'); });
    now += 1;
    const neuralB = scheduler.submit('neural_tcn_training', async () => { order.push('neural-b'); });
    now += 1;
    const rl = scheduler.submit('rl_training', async () => { order.push('rl'); });

    assert.deepEqual(
      scheduler.snapshot().pending.map((entry) => entry.name),
      ['rl_training', 'neural_patchtst_training', 'neural_tcn_training', 'foundation_inference']
    );
    release();
    await Promise.all([
      active.completion,
      neuralA.completion,
      foundation.completion,
      neuralB.completion,
      rl.completion
    ]);
    assert.deepEqual(order, ['active', 'rl', 'neural-a', 'neural-b', 'foundation']);
  } finally {
    scheduler.dispose();
  }
});

test('an overdue low-priority task ages ahead of newly queued high-priority work without preemption', async () => {
  let now = 20_000;
  let release!: () => void;
  const blocker = new Promise<void>((resolve) => { release = resolve; });
  const order: string[] = [];
  const scheduler = new SerialHeavyTaskScheduler({ clock: () => now, watchdogIntervalMs: 60_000 });
  try {
    const active = scheduler.submit('neural_tcn_training', async () => {
      order.push('active');
      await blocker;
    });
    const census = scheduler.submit('fast_opportunity_census', async () => {
      order.push('aged-census');
    }, { maxQueueDelayMs: 100 });

    now += 101;
    const rl = scheduler.submit('rl_training', async () => {
      order.push('new-rl');
    });

    assert.deepEqual(
      scheduler.snapshot().pending.map((entry) => entry.name),
      ['fast_opportunity_census', 'rl_training']
    );
    release();
    await Promise.all([active.completion, census.completion, rl.completion]);
    assert.deepEqual(order, ['active', 'aged-census', 'new-rl']);
  } finally {
    scheduler.dispose();
  }
});

test('coalescing keeps the oldest enqueue age and runs the newest callback once', async () => {
  let now = 100;
  let release!: () => void;
  const blocker = new Promise<void>((resolve) => { release = resolve; });
  const ran: string[] = [];
  const scheduler = new SerialHeavyTaskScheduler({ clock: () => now, watchdogIntervalMs: 60_000 });
  try {
    const active = scheduler.submit('research_training', async () => { await blocker; });
    now = 200;
    const original = scheduler.submit('neural_patchtst_training', async () => { ran.push('stale'); });
    now = 900;
    const coalesced = scheduler.submit('neural_patchtst_training', async () => { ran.push('latest'); });
    const queued = scheduler.snapshot().pending[0];

    assert.equal(coalesced.disposition, 'coalesced');
    assert.equal(coalesced.completion, original.completion);
    assert.equal(queued?.enqueuedAtMs, 200);
    assert.equal(queued?.queueAgeMs, 700);
    assert.equal(queued?.coalescedCount, 1);

    release();
    await Promise.all([active.completion, coalesced.completion]);
    assert.deepEqual(ran, ['latest']);
  } finally {
    scheduler.dispose();
  }
});

test('queue and runtime overdue events are emitted once and snapshot is chart-ready', async () => {
  let now = 5_000;
  let release!: () => void;
  const blocker = new Promise<void>((resolve) => { release = resolve; });
  const events: SerialTaskSchedulerEvent[] = [];
  const scheduler = new SerialHeavyTaskScheduler({
    clock: () => now,
    watchdogIntervalMs: 60_000,
    onEvent: (event) => events.push(event)
  });
  try {
    const active = scheduler.submit('neural_tcn_training', async (context) => {
      assert.equal(context.signal.aborted, false);
      await blocker;
    }, { maxRuntimeMs: 50 });
    const pending = scheduler.submit('foundation_inference', async () => undefined, {
      maxQueueDelayMs: 25
    });
    now = 5_100;
    const snapshot = scheduler.checkDeadlines();
    scheduler.checkDeadlines();

    assert.equal(snapshot.generatedAtMs, now);
    assert.equal(snapshot.active?.runtimeMs, 100);
    assert.equal(snapshot.pending[0]?.queueAgeMs, 100);
    assert.equal(snapshot.totals.overdueRuntime, 1);
    assert.equal(snapshot.totals.overdueQueue, 1);
    assert.equal(events.filter((event) => event.type === 'runtime_overdue').length, 1);
    assert.equal(events.filter((event) => event.type === 'queue_overdue').length, 1);

    release();
    await Promise.all([active.completion, pending.completion]);
  } finally {
    scheduler.dispose();
  }
});

test('cooperative abort requests cancellation but still waits for settlement before starting next task', async () => {
  let now = 1_000;
  let release!: () => void;
  const blocker = new Promise<void>((resolve) => { release = resolve; });
  let signal: AbortSignal | undefined;
  let nextStarted = false;
  const scheduler = new SerialHeavyTaskScheduler({ clock: () => now, watchdogIntervalMs: 60_000 });
  try {
    const active = scheduler.submit('custom_cooperative', async (context) => {
      signal = context.signal;
      await blocker;
    }, { cooperativeAbort: true, maxRuntimeMs: 10 });
    const pending = scheduler.submit('rl_training', async () => { nextStarted = true; });
    now = 1_020;
    const snapshot = scheduler.checkDeadlines();

    assert.equal(signal?.aborted, true);
    assert.equal(snapshot.active?.abortRequested, true);
    assert.equal(nextStarted, false);
    await nextTurn();
    assert.equal(nextStarted, false);

    release();
    await Promise.all([active.completion, pending.completion]);
    assert.equal(nextStarted, true);
  } finally {
    scheduler.dispose();
  }
});

test('live sync, inference and exit remain outside the heavy serial lane', () => {
  for (const task of [
    'market_sync',
    'unified_market_inference',
    'model_feedback',
    'news_collect',
    'economic_calendar_collect',
    'fast_scalp_exit',
    'rl_demo_trader'
  ]) {
    assert.equal(isLowMemorySerializedTask(task), false, task);
  }
  assert.ok(serialTaskLimits('rl_training').priority < serialTaskLimits('neural_patchtst_training').priority);
  assert.ok(serialTaskLimits('exit_policy_training').priority < serialTaskLimits('foundation_inference').priority);
  assert.equal(serialTaskLimits('market_data_deep_backfill').priority, 20);
  assert.equal(serialTaskLimits('market_data_deep_backfill').maxQueueDelayMs, 90 * 60_000);
  assert.equal(isLowMemorySerializedTask('market_data_deep_backfill'), true);
});

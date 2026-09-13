import assert from 'node:assert/strict';
import test from 'node:test';
import {
  isRiskIncreasing,
  normalizeRuntimeSettingValue,
  runtimeSettingByKey,
  runtimeSettingDefinitions
} from '../src/settings/runtime-settings.registry';

test('runtime registry is a strict allowlist and never exposes live mode or credentials', () => {
  const keys = new Set(runtimeSettingDefinitions.map((definition) => definition.key));
  assert.equal(keys.size, runtimeSettingDefinitions.length);
  for (const forbidden of ['TRADING_MODE', 'LIVE_TRADING_ENABLED', 'MT5_PASSWORD', 'API_INTERNAL_SECRET', 'TELEGRAM_BOT_TOKEN']) {
    assert.equal(keys.has(forbidden), false);
  }
  const demoLab = runtimeSettingByKey.get('demoUnrestrictedExecutionEnabled');
  assert.ok(demoLab?.demoOnly);
  assert.deepEqual(demoLab.targets, ['api', 'trading_engine', 'workers']);
  const unifiedExecution = runtimeSettingByKey.get('unifiedCandidateDemoExecutionEnabled');
  const unifiedRejected = runtimeSettingByKey.get('unifiedCandidateDemoAllowRejectedExploration');
  const unifiedTrades = runtimeSettingByKey.get('unifiedCandidateDemoMaxTradesPerDay');
  const unifiedPositions = runtimeSettingByKey.get('unifiedCandidateDemoMaxOpenPositions');
  assert.ok(unifiedExecution?.demoOnly && unifiedRejected?.demoOnly);
  assert.deepEqual(unifiedExecution.targets, ['api', 'trading_engine', 'workers']);
  assert.deepEqual(unifiedRejected.targets, ['api', 'trading_engine', 'workers']);
  assert.deepEqual(unifiedTrades?.targets, ['api', 'trading_engine']);
  assert.deepEqual(unifiedPositions?.targets, ['api', 'trading_engine']);
  assert.equal(unifiedRejected?.riskDirection, 'neutral');
  assert.equal(unifiedTrades?.max, 3);
  assert.equal(unifiedPositions?.max, 1);
  assert.equal(runtimeSettingByKey.get('unifiedCandidateDemoMaxConsecutiveLosses')?.max, 3);
  assert.equal(runtimeSettingByKey.get('unifiedCandidateDemoMaxDailyDrawdown')?.max, .02);
  assert.equal(runtimeSettingByKey.get('unifiedCandidateDemoMaxTotalDrawdown')?.max, .08);
  assert.equal(runtimeSettingByKey.get('unifiedCandidateDemoLossStreakCooldownMinutes')?.unit, 'minutes');
  assert.equal(runtimeSettingByKey.get('unifiedCandidateDemoMinEdgeR')?.unit, 'r_multiple');
  for (const definition of runtimeSettingDefinitions.filter((item) => item.key.startsWith('unifiedCandidateDemo'))) {
    assert.equal(definition.group, 'unified_demo');
    assert.equal(definition.demoOnly, true);
  }
});

test('runtime values reject malformed and out-of-range changes', () => {
  const daily = runtimeSettingByKey.get('fastScalpDemoMaxDailyDrawdown');
  assert.ok(daily);
  assert.equal(normalizeRuntimeSettingValue(daily, '.12'), .12);
  assert.throws(() => normalizeRuntimeSettingValue(daily, .50), /SETTING_ABOVE_MAXIMUM/);
  assert.throws(() => normalizeRuntimeSettingValue(daily, 'not-a-number'), /SETTING_NUMBER_REQUIRED/);
  const trades = runtimeSettingByKey.get('maxTradesPerDay');
  assert.ok(trades);
  assert.throws(() => normalizeRuntimeSettingValue(trades, 2.5), /SETTING_INTEGER_REQUIRED/);
});

test('risk direction correctly identifies loosening changes', () => {
  const drawdown = runtimeSettingByKey.get('maxDailyDrawdown');
  const confidence = runtimeSettingByKey.get('minTradeConfidence');
  const execution = runtimeSettingByKey.get('rlDemoExecutionEnabled');
  assert.ok(drawdown && confidence && execution);
  assert.equal(isRiskIncreasing(drawdown, .02, .03), true);
  assert.equal(isRiskIncreasing(drawdown, .03, .02), false);
  assert.equal(isRiskIncreasing(confidence, .72, .60), true);
  assert.equal(isRiskIncreasing(execution, false, true), true);
});

test('RL training interval accepts the configured half-hour boundary', () => {
  const interval = runtimeSettingByKey.get('rlTrainingIntervalSeconds');
  assert.ok(interval);
  assert.equal(interval.min, 1_800);
  assert.equal(interval.step, 1_800);
  assert.equal(normalizeRuntimeSettingValue(interval, '1800'), 1_800);
  assert.throws(
    () => normalizeRuntimeSettingValue(interval, 1_799),
    /SETTING_BELOW_MINIMUM/
  );
});

test('expert blend runtime controls remain Demo-bounded', () => {
  const enabled = runtimeSettingByKey.get('unifiedExpertBlendEnabled');
  const maximum = runtimeSettingByKey.get('unifiedExpertBlendMaxWeight');
  assert.ok(enabled);
  assert.ok(maximum);
  assert.equal(enabled.demoOnly, true);
  assert.equal(maximum.demoOnly, true);
  assert.equal(maximum.max, .15);
  assert.equal(normalizeRuntimeSettingValue(maximum, .15), .15);
  assert.throws(
    () => normalizeRuntimeSettingValue(maximum, .16),
    /SETTING_ABOVE_MAXIMUM/
  );
});

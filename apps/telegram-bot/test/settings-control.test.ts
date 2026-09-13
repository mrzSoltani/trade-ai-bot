import test from 'node:test';
import assert from 'node:assert/strict';
import {
  adjustedSettingValue,
  isSafeSettingKey,
  isVisibleSettingKey,
  runtimeSettingVisibleForState,
  type RuntimeSetting
} from '../src/settings-control';

const percentage: RuntimeSetting = {
  key: 'unifiedCandidateDemoMaxDailyDrawdown',
  labelFa: 'سقف افت روزانه Unified Demo',
  descriptionFa: 'fixture',
  group: 'unified_demo',
  kind: 'number',
  unit: 'percent',
  min: 0.01,
  max: 0.25,
  step: 0.01,
  demoOnly: true,
  value: 0.10,
  envValue: 0.10,
  source: 'environment',
  targets: ['api', 'trading_engine']
};

test('bounded numeric adjustments use registry step and clamp at min/max', () => {
  assert.equal(adjustedSettingValue(percentage, 'd1'), 0.09);
  assert.equal(adjustedSettingValue(percentage, 'u5'), 0.15);
  assert.equal(adjustedSettingValue({ ...percentage, value: 0.24 }, 'u5'), 0.25);
  assert.equal(adjustedSettingValue({ ...percentage, value: 0.25 }, 'u1'), null);
  assert.equal(adjustedSettingValue({ ...percentage, value: 0.01 }, 'd5'), null);
});

test('boolean adjustments never return the existing value', () => {
  const toggle: RuntimeSetting = {
    ...percentage,
    key: 'unifiedMarketTrainingAutoRun',
    group: 'learning',
    kind: 'boolean',
    unit: 'boolean',
    min: undefined,
    max: undefined,
    step: undefined,
    demoOnly: false,
    value: false,
    envValue: false,
    targets: ['workers']
  };

  assert.equal(adjustedSettingValue(toggle, 'on'), true);
  assert.equal(adjustedSettingValue(toggle, 'off'), null);
  assert.equal(adjustedSettingValue(toggle, 'u1'), null);
});

test('callback setting keys are restricted to short ASCII identifiers', () => {
  assert.equal(isSafeSettingKey('demoUnrestrictedExecutionEnabled'), false);
  assert.equal(isSafeSettingKey('fastScalpDemoMaxDailyDrawdown'), false);
  assert.equal(isSafeSettingKey('unifiedCandidateDemoMaxDailyDrawdown'), true);
  assert.equal(isSafeSettingKey('unifiedExpertBlendEnabled'), true);
  assert.equal(isSafeSettingKey('unifiedExpertBlendMaxWeight'), true);
  assert.equal(isSafeSettingKey('liveTradingEnabled'), false);
  assert.equal(isSafeSettingKey('LIVE_TRADING_ENABLED'), false);
  assert.equal(isSafeSettingKey('../secret'), false);
  assert.equal(isSafeSettingKey(`a${'b'.repeat(56)}`), false);
});

test('active-lane policy hides bypass and locked legacy Fast controls', () => {
  assert.equal(isSafeSettingKey('demoUnrestrictedExecutionEnabled'), false);
  assert.equal(isVisibleSettingKey('demoUnrestrictedExecutionEnabled'), false);
  assert.equal(isSafeSettingKey('unifiedCandidateDemoAllowRejectedExploration'), false);
  assert.equal(runtimeSettingVisibleForState(percentage, { legacyExecutionLocked: true }), true);
  assert.equal(runtimeSettingVisibleForState({ ...percentage, key: 'fastScalpTrainingAutoRun', group: 'learning', kind: 'boolean', unit: 'boolean' }, { legacyExecutionLocked: true }), false);
  assert.equal(runtimeSettingVisibleForState({ ...percentage, key: 'accountRiskPerTrade', group: 'risk' }, { legacyExecutionLocked: true }), true);
  assert.equal(runtimeSettingVisibleForState({ ...percentage, key: 'maxDailyDrawdown', group: 'risk' }, { legacyExecutionLocked: true }), false);
});

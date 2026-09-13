import test from 'node:test';
import assert from 'node:assert/strict';
import {
  alertsMenu,
  decisionReportMenu,
  demoResetConfirmationMenu,
  demoResetStatusMenu,
  expertObservabilityMenu,
  learningFeatureChartMenu,
  mainMenu,
  modelsMenu,
  newsMenu,
  operationalChartMenu,
  operationalReportMenu,
  paperChartMenu,
  paperReportMenu,
  pagedReportMenu,
  persistentMenu,
  quickActions,
  reportMenu,
  settingConfirmationMenu,
  settingEditorMenu,
  settingsCategoryMenu,
  settingsMenu,
  trainingConfirmationMenu,
  trainingControlMenu,
  trainingProgressChartMenu,
  tradeLearningReportMenu,
  tradingMenu,
  type InlineMenu
} from '../src/menu';
import type { RuntimeSetting, RuntimeSettingsSnapshot } from '../src/settings-control';

const fixtureSetting: RuntimeSetting = {
  key: 'unifiedCandidateDemoMaxConsecutiveLosses',
  labelFa: 'باخت متوالی Unified Demo',
  descriptionFa: 'fixture',
  group: 'unified_demo',
  kind: 'integer',
  unit: 'count',
  min: 1,
  max: 50,
  step: 1,
  demoOnly: true,
  value: 12,
  envValue: 12,
  source: 'environment',
  targets: ['api', 'trading_engine']
};

const fixtureSnapshot: RuntimeSettingsSnapshot = {
  generatedAt: '2026-07-21T10:00:00.000Z',
  revision: 2,
  configuredMode: 'demo',
  liveTradingEnabled: false,
  settings: [fixtureSetting]
};

function callbackData(menu: InlineMenu): string[] {
  return menu.reply_markup.inline_keyboard
    .flat()
    .flatMap((button) => 'callback_data' in button ? [button.callback_data] : []);
}

test('main dashboard exposes only the active Unified operator surface', () => {
  const callbacks = callbackData(mainMenu());

  for (const expected of ['r:overview', 'r:execution', 'r:models', 'cfg:why', 'nav:news', 'nav:settings', 'cfg:learning', 'demo:ask', 'r:health']) {
    assert.ok(callbacks.includes(expected), `missing main-menu callback: ${expected}`);
  }
  assert.equal(callbacks.length, 9);
  assert.equal(callbacks.some((value) => /fast|rl|paper|agents|signals|unrestricted|manual|trade_enable/i.test(value)), false);
});

test('every callback used by the Telegram menus fits Telegram 64-byte limit', () => {
  const menus = [
    mainMenu(),
    tradingMenu(),
    newsMenu(),
    modelsMenu(),
    settingsMenu(),
    settingsCategoryMenu(fixtureSnapshot, 'unified_demo'),
    settingEditorMenu(fixtureSetting),
    settingConfirmationMenu('12345678-1234-1234-1234-123456789012'),
    trainingControlMenu(),
    trainingConfirmationMenu('0123456789abcdef'),
    demoResetConfirmationMenu('fedcba9876543210'),
    demoResetStatusMenu(),
    expertObservabilityMenu('expertweights'),
    reportMenu('r:overview'),
    reportMenu('r:execution', 'nav:trading'),
    decisionReportMenu(),
    tradeLearningReportMenu(),
    learningFeatureChartMenu(),
    trainingProgressChartMenu(),
    pagedReportMenu('news', 1, 3, 'nav:news'),
    pagedReportMenu('clusters', 2, 3, 'nav:news'),
    pagedReportMenu('events', 0, 1, 'nav:news')
  ];

  for (const data of menus.flatMap(callbackData)) {
    assert.ok(Buffer.byteLength(data, 'utf8') <= 64, `callback_data exceeds 64 bytes: ${data}`);
  }
});

test('settings menus expose only allowlisted runtime controls and explicit confirmation', () => {
  const homeCallbacks = callbackData(settingsMenu());
  const categoryCallbacks = callbackData(settingsCategoryMenu(fixtureSnapshot, 'unified_demo'));
  const editorCallbacks = callbackData(settingEditorMenu(fixtureSetting));
  const confirmCallbacks = callbackData(settingConfirmationMenu('12345678-1234-1234-1234-123456789012'));
  const all = [...homeCallbacks, ...categoryCallbacks, ...editorCallbacks, ...confirmCallbacks];

  assert.ok(homeCallbacks.includes('cfg:why'));
  assert.ok(homeCallbacks.includes('cfg:audit'));
  assert.ok(homeCallbacks.includes('demo:ask'));
  assert.ok(homeCallbacks.includes('demo:status'));
  assert.ok(categoryCallbacks.includes(`cfg:e:${fixtureSetting.key}`));
  assert.ok(editorCallbacks.includes(`cfg:a:${fixtureSetting.key}:u1`));
  assert.ok(confirmCallbacks.some((value) => value.startsWith('cfg:c:')));
  assert.equal(all.some((value) => /drawdown_reset|live|credential|secret|password/i.test(value)), false);
});

test('settings menu always hides legacy Fast/RL controls and keeps Unified Demo visible', () => {
  const lockedHome = callbackData(settingsMenu({ legacyExecutionLocked: true }));
  const legacySetting = { ...fixtureSetting, key: 'fastScalpDemoMaxConsecutiveLosses', group: 'fast_demo' as const };
  const lockedCategory = callbackData(settingsCategoryMenu({ ...fixtureSnapshot, settings: [legacySetting] }, 'fast_demo'));

  assert.ok(lockedHome.includes('cfg:cat:uni'));
  assert.equal(lockedHome.includes('cfg:cat:fast'), false);
  assert.equal(lockedHome.includes('cfg:cat:rl'), false);
  assert.equal(lockedCategory.includes(`cfg:e:${legacySetting.key}`), false);
});

test('numeric editor disables adjustments that would cross a configured bound', () => {
  const atMaximum = { ...fixtureSetting, value: fixtureSetting.max ?? 50 };
  const callbacks = callbackData(settingEditorMenu(atMaximum));

  assert.equal(callbacks.includes(`cfg:a:${fixtureSetting.key}:u1`), false);
  assert.equal(callbacks.includes(`cfg:a:${fixtureSetting.key}:u5`), false);
  assert.ok(callbacks.includes(`cfg:a:${fixtureSetting.key}:d1`));
});

test('report menu always provides refresh, back, and home actions', () => {
  const callbacks = callbackData(reportMenu('r:execution', 'nav:trading'));

  assert.ok(callbacks.includes('r:execution'));
  assert.ok(callbacks.includes('nav:trading'));
  assert.ok(callbacks.includes('nav:home'));
});

test('decision report menu exposes refresh, JSON export, learning, and back actions', () => {
  const callbacks = callbackData(decisionReportMenu());

  assert.deepEqual(callbacks, [
    'r:decisions',
    'dec:json',
    'r:tradelearn',
    'chart:learning',
    'nav:trading',
    'nav:home'
  ]);
  assert.equal(callbacks.some((value) => /execute|order|live|credential|secret/i.test(value)), false);
});

test('active trading menu excludes paper, signal, and legacy Fast lanes', () => {
  const tradingCallbacks = callbackData(tradingMenu());
  assert.ok(tradingCallbacks.includes('r:execution'));
  assert.ok(tradingCallbacks.includes('r:decisions'));
  assert.ok(tradingCallbacks.includes('r:tradelearn'));
  assert.ok(tradingCallbacks.includes('chart:learning'));
  assert.ok(tradingCallbacks.includes('cfg:why'));
  assert.equal(tradingCallbacks.some((value) => /paper|fast|signals|chart:performance|chart:equity|chart:outcomes/.test(value)), false);
});

test('active model and settings menus contain no legacy Fast/RL controls and expose RL quality evidence', () => {
  const mainCallbacks = callbackData(mainMenu());
  const modelCallbacks = callbackData(modelsMenu());
  const settingsCallbacks = callbackData(settingsMenu());
  const trainingCallbacks = callbackData(trainingControlMenu());
  const all = [...mainCallbacks, ...modelCallbacks, ...settingsCallbacks, ...trainingCallbacks];

  assert.equal(all.some((value) => /r:fast|^r:rl$|cfg:cat:fast|cfg:cat:rl|job:ask:(fast|rl|fb)/i.test(value)), false);
  assert.ok(modelCallbacks.includes('r:expertweights'));
  assert.ok(modelCallbacks.includes('r:expertimpact'));
  assert.ok(modelCallbacks.includes('r:rlquality'));
});

test('expert observability report cross-links weights, impact, and independent RL quality', () => {
  const callbacks = callbackData(expertObservabilityMenu('expertimpact'));
  assert.deepEqual(callbacks, [
    'r:expertimpact',
    'r:expertweights',
    'r:expertimpact',
    'r:rlquality',
    'nav:models',
    'nav:home'
  ]);
  assert.equal(callbacks.some((value) => /execute|order|live|credential|secret/i.test(value)), false);
});

test('model and training menus expose the progressive validation chart', () => {
  const modelCallbacks = callbackData(modelsMenu());
  const controlCallbacks = callbackData(trainingControlMenu());
  const chartCallbacks = callbackData(trainingProgressChartMenu());

  assert.ok(modelCallbacks.includes('chart:training'));
  assert.ok(modelCallbacks.includes('chart:learning'));
  assert.ok(modelCallbacks.includes('r:growth'));
  assert.ok(controlCallbacks.includes('chart:training'));
  assert.equal(controlCallbacks.includes('job:ask:fast'), false);
  assert.ok(chartCallbacks.includes('chart:training'));
  assert.ok(chartCallbacks.includes('job:view'));
});

test('raw-feature learning report and chart menus cross-link without execution controls', () => {
  const reportCallbacks = callbackData(tradeLearningReportMenu());
  const chartCallbacks = callbackData(learningFeatureChartMenu());

  assert.ok(reportCallbacks.includes('chart:learning'));
  assert.ok(chartCallbacks.includes('chart:learning'));
  assert.ok(reportCallbacks.includes('r:tradelearn'));
  assert.ok(chartCallbacks.includes('r:tradelearn'));
  assert.equal(
    [...reportCallbacks, ...chartCallbacks].some((value) => /execute|order|live|credential|secret/i.test(value)),
    false
  );
});

test('quick-access keyboard stays persistent at the bottom of the Telegram chat', () => {
  const keyboard = persistentMenu().reply_markup;
  const labels = keyboard.keyboard.flat().map((button) => button.text);

  assert.equal(keyboard.is_persistent, true);
  assert.equal(keyboard.resize_keyboard, true);
  assert.equal(keyboard.input_field_placeholder, 'یک بخش اصلی را انتخاب کن…');
  assert.equal(labels.length, 9);
  assert.deepEqual(new Set(labels), new Set(Object.values(quickActions)));
  assert.ok(labels.includes(quickActions.models));
  assert.ok(labels.includes(quickActions.whyBlocked));
  assert.ok(labels.includes(quickActions.training));
});

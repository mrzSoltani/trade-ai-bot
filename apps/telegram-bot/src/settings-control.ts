export type RuntimeSettingGroup = 'risk' | 'unified_demo' | 'fast_demo' | 'rl_demo' | 'learning';
export type RuntimeSettingKind = 'number' | 'integer' | 'boolean';
export type RuntimeSettingUnit = 'percent' | 'count' | 'seconds' | 'minutes' | 'r_multiple' | 'boolean';

export type RuntimeSetting = {
  key: string;
  labelFa: string;
  descriptionFa: string;
  group: RuntimeSettingGroup;
  kind: RuntimeSettingKind;
  unit: RuntimeSettingUnit;
  min?: number;
  max?: number;
  step?: number;
  demoOnly: boolean;
  value: boolean | number;
  envValue: boolean | number;
  source: 'runtime' | 'environment';
  targets: string[];
};

export type RuntimeSettingsSnapshot = {
  generatedAt: string;
  revision: number;
  configuredMode: string;
  liveTradingEnabled: boolean;
  settings: RuntimeSetting[];
  application?: {
    api?: { status?: string; revision?: number | null };
    tradingEngine?: { status?: string; revision?: number | null; updatedAt?: string | null; error?: string | null };
    workers?: { status?: string; revision?: number | null; updatedAt?: string | null; error?: string | null };
  };
};

export type SettingsUiState = {
  legacyExecutionLocked?: boolean;
  candidateDemoOrderExecutionConfigured?: boolean;
  candidateDemoEnvironmentConfigured?: boolean;
};

export type SettingIntent = {
  intentId: string;
  expiresAt: string;
  setting: Pick<RuntimeSetting, 'key' | 'labelFa' | 'unit' | 'min' | 'max'>;
  currentValue: boolean | number;
  proposedValue: boolean | number;
  expectedRevision: number;
  riskIncreasing: boolean;
  confirmationRequired: true;
};

export type ControlAction = 'standard_training' | 'news_language_training' | 'fast_scalp_training' | 'rl_training' | 'feedback_label' | 'demo_session_reset';
export type ControlActionCode = 'std' | 'lang';
export type AdjustmentCode = 'd5' | 'd1' | 'u1' | 'u5' | 'on' | 'off';

export const groupLabels: Record<RuntimeSettingGroup, string> = {
  risk: '🛡 ریسک عمومی',
  unified_demo: '🧪 Unified Demo فعال',
  fast_demo: '⚡ Fast Scalp Demo',
  rl_demo: '🤖 RL Demo',
  learning: '🧠 آموزش و یادگیری'
};

export const actionByCode: Record<ControlActionCode, ControlAction> = {
  std: 'standard_training',
  lang: 'news_language_training'
};

export const actionLabels: Record<ControlAction, string> = {
  standard_training: 'آموزش مدل یکپارچه',
  news_language_training: 'آموزش مدل زبان اخبار',
  fast_scalp_training: 'آموزش Fast قدیمی (تحقیق)',
  rl_training: 'آموزش RL (تحقیق)',
  feedback_label: 'برچسب‌گذاری Feedback',
  demo_session_reset: 'ریست امن جلسه Demo'
};

const editableSettingKeys = new Set([
  'accountRiskPerTrade',
  'unifiedCandidateDemoExecutionEnabled',
  'unifiedCandidateDemoMinSignalConfidence',
  'unifiedCandidateDemoMinTradeConfidence',
  'unifiedCandidateDemoMinEdgeR',
  'unifiedCandidateDemoMaxTradesPerDay',
  'unifiedCandidateDemoMaxOpenPositions',
  'unifiedCandidateDemoMaxConsecutiveLosses',
  'unifiedCandidateDemoLossStreakCooldownMinutes',
  'unifiedCandidateDemoMaxDailyDrawdown',
  'unifiedCandidateDemoMaxTotalDrawdown',
  'unifiedMarketTrainingAutoRun',
  'unifiedMarketTrainingIntervalSeconds',
  'unifiedRouterMinActiveSamples',
  'unifiedRouterFixedShare',
  'unifiedRouterMinimumWeight',
  'unifiedExpertBlendEnabled',
  'unifiedExpertBlendMaxWeight',
  'unifiedFactorCalibratorEnabled',
  'unifiedFactorCalibratorMinSamples',
  'unifiedFactorCalibratorMinDays',
  'unifiedFactorCalibratorMaxShift'
]);

const visibleReadOnlySettingKeys = new Set([
  'unifiedCandidateDemoDirectEnabled',
  'unifiedCandidateDemoMaxSpreadEurusdPoints',
  'unifiedCandidateDemoMaxSpreadXauusdPoints',
  'unifiedCandidateDemoMarketDataMaxAgeSeconds',
  'unifiedCandidateDemoMaxSignalAgeSeconds',
  'unifiedCandidateDemoStopAtrMultiplier',
  'unifiedCandidateDemoTargetAtrMultiplier',
  'unifiedCandidateDemoMaxHoldMinutes'
]);

/**
 * Telegram deliberately has a smaller surface than the API registry.  In
 * particular, the global Demo-unrestricted switch is omitted because it is a
 * legacy soft-limit bypass and is not an effective Unified-candidate control.
 */
export function isVisibleSettingKey(key: string): boolean {
  return /^[A-Za-z][A-Za-z0-9]{0,55}$/.test(key)
    && (editableSettingKeys.has(key) || visibleReadOnlySettingKeys.has(key));
}

export function runtimeSettingVisibleForState(setting: RuntimeSetting, _state?: SettingsUiState): boolean {
  if (!isVisibleSettingKey(setting.key)) return false;
  if (setting.group === 'fast_demo' || setting.group === 'rl_demo') return false;
  // Unified candidate owns all entry gates.  The only genuinely shared risk
  // input exposed here is position sizing; generic legacy limits would make a
  // successful edit look effective while the active lane ignores it.
  if (setting.group === 'risk') return setting.key === 'accountRiskPerTrade';
  return setting.group === 'unified_demo' || setting.group === 'learning';
}

export function findRuntimeSetting(snapshot: RuntimeSettingsSnapshot, key: string): RuntimeSetting | undefined {
  if (!isSafeSettingKey(key)) return undefined;
  return snapshot.settings.find((setting) => setting.key === key);
}

function rounded(value: number, integer: boolean): number {
  return integer ? Math.round(value) : Number(value.toFixed(8));
}

export function adjustedSettingValue(setting: RuntimeSetting, adjustment: AdjustmentCode): boolean | number | null {
  if (setting.kind === 'boolean') {
    const proposed = adjustment === 'on' ? true : adjustment === 'off' ? false : null;
    return proposed === null || proposed === setting.value ? null : proposed;
  }
  if (!['d5', 'd1', 'u1', 'u5'].includes(adjustment) || typeof setting.value !== 'number') return null;
  const multiplier = adjustment === 'd5' ? -5 : adjustment === 'd1' ? -1 : adjustment === 'u1' ? 1 : 5;
  const step = typeof setting.step === 'number' && setting.step > 0 ? setting.step : 1;
  const minimum = typeof setting.min === 'number' ? setting.min : Number.NEGATIVE_INFINITY;
  const maximum = typeof setting.max === 'number' ? setting.max : Number.POSITIVE_INFINITY;
  const proposed = rounded(Math.min(maximum, Math.max(minimum, setting.value + multiplier * step)), setting.kind === 'integer');
  return proposed === setting.value ? null : proposed;
}

export function isSafeSettingKey(key: string): boolean {
  return /^[A-Za-z][A-Za-z0-9]{0,55}$/.test(key) && editableSettingKeys.has(key);
}

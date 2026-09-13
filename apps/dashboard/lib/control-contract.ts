export type RuntimeSettingGroup = 'risk' | 'unified_demo' | 'fast_demo' | 'rl_demo' | 'learning';
export type RuntimeSettingKind = 'number' | 'integer' | 'boolean';
export type RuntimeSettingUnit = 'percent' | 'r_multiple' | 'count' | 'seconds' | 'minutes' | 'boolean';

export type RuntimeSettingView = {
  key: string;
  env: string;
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
  settings: RuntimeSettingView[];
  application: {
    api: { status: string; revision: number };
    tradingEngine: { status: string; revision: number | null; updatedAt: string | null; error: string | null };
    workers?: { status: string; revision: number | null; updatedAt: string | null; error: string | null };
  };
};

export type RiskUsage = {
  available: boolean;
  balance?: number;
  equity?: number;
  openPositions?: number;
  tradesToday?: number;
  consecutiveLosses?: number;
  realizedPnlToday?: number;
  dailyDrawdown?: number;
  totalDrawdown?: number;
  timestamp?: string;
  reason?: string;
};

export type LearningAgent = {
  id: string;
  label: string;
  status: string;
  phase: string;
  detail: string;
  progress?: number | null;
  runId?: string | null;
  metrics?: Record<string, string | number | boolean>;
  startedAt?: string | null;
  lastHeartbeatAt?: string | null;
};

export type LearningStatus = {
  agents: LearningAgent[];
  latestModel: { modelVersion?: string; algorithm?: string; status?: string; validationMetrics?: Record<string, number> } | null;
  latestRlPolicy: { policyVersion?: string; algorithm?: string; status?: string; evaluationMetrics?: Record<string, number> } | null;
  fastScalp: {
    latest?: { modelVersion?: string; algorithm?: string; status?: string; validationMetrics?: Record<string, number> } | null;
    selectedDemoCandidate?: { modelVersion?: string; algorithm?: string; status?: string; validationMetrics?: Record<string, number> } | null;
    demoExploration?: { enabled?: boolean; rate?: number };
  } | null;
  feedback: {
    generatedAt?: string;
    overall?: Record<string, number>;
    use?: string;
    autoApprovalAllowed?: boolean;
  } | null;
  demoExperience: {
    total?: number;
    trainingReady?: number;
    pending?: number;
    excluded?: number;
    byStrategy?: Record<string, number>;
    byExecutionStatus?: Record<string, number>;
    reliability?: {
      overall?: Record<string, unknown>;
      byStrategy?: Record<string, Record<string, unknown>>;
    };
  } | null;
};

export type SettingsAuditItem = {
  id: string;
  timestamp?: string;
  intentId?: string;
  key?: string;
  previousValue?: boolean | number;
  newValue?: boolean | number;
  revision?: number;
  actor?: string;
  channel?: string;
  reason?: string;
  riskIncreasing?: boolean;
};

export type ControlActionName = 'standard_training' | 'news_language_training' | 'fast_scalp_training' | 'rl_training' | 'feedback_label' | 'demo_session_reset';
export type ControlActionItem = {
  id?: string;
  action?: ControlActionName;
  actor?: string;
  channel?: string;
  reason?: string;
  status?: string;
  requestedAt?: string;
  startedAt?: string;
  finishedAt?: string;
  detail?: string;
  deduplicated?: boolean;
};

export type SettingsDashboardData = {
  generatedAt: string;
  controlEnabled: boolean;
  controlNotice: string;
  runtime: RuntimeSettingsSnapshot | null;
  riskUsage: RiskUsage | null;
  learning: LearningStatus;
  audit: SettingsAuditItem[];
  actions: ControlActionItem[];
  warnings: string[];
};

export type ControlReadResponse = {
  ok: true;
  csrfToken: string;
  data: SettingsDashboardData;
};

export type SettingIntentPreview = {
  intentId: string;
  expiresAt: string;
  setting: { key: string; labelFa: string; unit: RuntimeSettingUnit; min?: number; max?: number };
  currentValue: boolean | number;
  proposedValue: boolean | number;
  expectedRevision: number;
  riskIncreasing: boolean;
  confirmationRequired: true;
};

export type ActionPreview = {
  action: ControlActionName;
  token: string;
  expiresAt: string;
};

export type ControlMutationResponse = {
  ok: true;
  operation: string;
  result: unknown;
};

export type ControlErrorResponse = {
  ok: false;
  error: string;
};

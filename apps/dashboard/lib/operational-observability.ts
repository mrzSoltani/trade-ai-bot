import type {
  LiveAgents,
  ModelFeedback,
  ResearchStatus,
  RiskStatus,
  SystemStatus,
  UnifiedMarketStatus
} from './api';

export type FreshnessState = 'fresh' | 'delayed' | 'stale' | 'missing' | 'future';
export type FreshnessResult = {
  state: FreshnessState;
  ageMs: number | null;
  observedAt: string | null;
};
export type ReadinessGate = {
  id: 'data_contract' | 'live_feed' | 'model_bundle' | 'paper_shadow' | 'candidate_demo' | 'live_execution';
  label: string;
  state: 'ready' | 'blocked' | 'unknown';
  detail: string;
};
export type DecisionTelemetry = {
  timestamp: string | null;
  symbol: string | null;
  decision: string | null;
  confidence: number | null;
  calibratedConfidence: number | null;
  probabilityEntropy: number | null;
  uncertaintySource: 'head_probability_entropy' | 'reported_uncertainty' | null;
  ensembleDisagreement: number | null;
  regime: string | null;
  regimeConfidence: number | null;
  riskDecision: string | null;
  riskPolicyVersion: string | null;
  newsQuality: string | null;
  calendarQuality: string | null;
};
export type OperationalSnapshot = {
  system: SystemStatus | null;
  research: ResearchStatus | null;
  unified: UnifiedMarketStatus | null;
  risk: RiskStatus | null;
  feedback: ModelFeedback | null;
  agents: LiveAgents | null;
};

const finite = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value)
  ? value
  : null;
const nonNegative = (value: unknown): number | null => {
  const parsed = finite(value);
  return parsed !== null && parsed >= 0 ? parsed : null;
};

export function classifyFreshness(
  value: unknown,
  nowMs: number,
  freshAfterMs: number,
  staleAfterMs: number
): FreshnessResult {
  if (typeof value !== 'string') return { state: 'missing', ageMs: null, observedAt: null };
  const observedAt = new Date(value);
  if (!Number.isFinite(observedAt.getTime())) return { state: 'missing', ageMs: null, observedAt: null };
  const ageMs = nowMs - observedAt.getTime();
  if (ageMs < -60_000) return { state: 'future', ageMs, observedAt: observedAt.toISOString() };
  if (ageMs <= freshAfterMs) return { state: 'fresh', ageMs: Math.max(0, ageMs), observedAt: observedAt.toISOString() };
  if (ageMs <= staleAfterMs) return { state: 'delayed', ageMs, observedAt: observedAt.toISOString() };
  return { state: 'stale', ageMs, observedAt: observedAt.toISOString() };
}

function normalizedEntropy(probabilities: number[]): number | null {
  if (probabilities.length < 2 || probabilities.some((value) => !Number.isFinite(value) || value < 0)) return null;
  const total = probabilities.reduce((sum, value) => sum + value, 0);
  if (total <= 0) return null;
  const normalized = probabilities.map((value) => value / total);
  const entropy = -normalized.reduce((sum, value) => value > 0 ? sum + value * Math.log(value) : sum, 0);
  return entropy / Math.log(normalized.length);
}

export function deriveDecisionTelemetry(status: UnifiedMarketStatus | null): DecisionTelemetry {
  const latest = status?.recentDecisions?.[0];
  if (!latest) {
    return {
      timestamp: null, symbol: null, decision: null, confidence: null, calibratedConfidence: null,
      probabilityEntropy: null, uncertaintySource: null, ensembleDisagreement: null, regime: null, regimeConfidence: null,
      riskDecision: null, riskPolicyVersion: null, newsQuality: null, calendarQuality: null
    };
  }
  const predictedHeads = (latest.heads ?? []).filter((head) => head.status === 'predicted');
  const entropies = predictedHeads.flatMap((head) => {
    const probabilities = [nonNegative(head.pUp), nonNegative(head.pFlat), nonNegative(head.pDown)];
    if (probabilities.some((value) => value === null)) return [];
    const entropy = normalizedEntropy(probabilities as number[]);
    return entropy === null ? [] : [entropy];
  });
  const predictions = predictedHeads.flatMap((head) => head.prediction === -1 || head.prediction === 0 || head.prediction === 1
    ? [head.prediction]
    : []);
  const majority = predictions.length
    ? Math.max(...[-1, 0, 1].map((value) => predictions.filter((prediction) => prediction === value).length))
    : 0;
  const derivedDisagreement = predictions.length > 1 ? 1 - majority / predictions.length : null;
  const regimes = Object.entries(latest.regimeProbabilities ?? {})
    .flatMap(([label, probability]) => {
      const parsed = nonNegative(probability);
      return parsed === null ? [] : [{ label, probability: parsed }];
    })
    .sort((left, right) => right.probability - left.probability);
  const risk = latest.riskDecision && typeof latest.riskDecision === 'object'
    ? latest.riskDecision
    : null;
  const riskDecision = risk
    ? [risk.status, risk.decision, risk.action].find((value) => typeof value === 'string') as string | undefined
    : undefined;
  return {
    timestamp: typeof latest.timestamp === 'string' ? latest.timestamp : null,
    symbol: typeof latest.symbol === 'string' ? latest.symbol : null,
    decision: typeof latest.decision === 'string' ? latest.decision : null,
    confidence: finite(latest.confidence),
    calibratedConfidence: finite(latest.calibratedConfidence),
    probabilityEntropy: entropies.length ? entropies.reduce((sum, value) => sum + value, 0) / entropies.length : finite(latest.uncertainty),
    uncertaintySource: entropies.length
      ? 'head_probability_entropy'
      : finite(latest.uncertainty) !== null
        ? 'reported_uncertainty'
        : null,
    ensembleDisagreement: finite(latest.ensembleDisagreement) ?? derivedDisagreement,
    regime: regimes[0]?.label ?? null,
    regimeConfidence: regimes[0]?.probability ?? null,
    riskDecision: riskDecision ?? null,
    riskPolicyVersion: typeof latest.riskPolicyVersion === 'string' ? latest.riskPolicyVersion : null,
    newsQuality: typeof latest.newsQuality === 'string' ? latest.newsQuality : null,
    calendarQuality: typeof latest.calendarQuality === 'string' ? latest.calendarQuality : null
  };
}

export function buildReadinessGates(snapshot: OperationalSnapshot, nowMs: number): ReadinessGate[] {
  const research = snapshot.research;
  const candle = classifyFreshness(research?.latestCandleAt, nowMs, 3 * 60_000, 15 * 60_000);
  const tick = classifyFreshness(research?.latestTickAt, nowMs, 2 * 60_000, 10 * 60_000);
  const countReady = (value: unknown): boolean => (finite(value) ?? 0) > 0;
  const dataKnown = research !== null;
  const dataReady = dataKnown
    && countReady(research.candles)
    && countReady(research.technicalFeatures)
    && countReady(research.datasetManifests)
    && countReady(research.brokerMetadataVersions);
  const feedReady = candle.state === 'fresh' && tick.state === 'fresh';
  const feedKnown = candle.state !== 'missing' && tick.state !== 'missing';
  const bundleReady = snapshot.unified?.bundleReady === true;
  const paperReady = bundleReady
    && snapshot.unified?.paperEvaluationEnabled === true
    && snapshot.unified?.paperUsesTrainedHeads === true;
  const candidateDemoConfigured = snapshot.system?.candidateDemoOrderExecutionConfigured === true
    && snapshot.unified?.candidateDemoExecutionConfigured === true
    && snapshot.unified?.inferenceMode === 'candidate_demo'
    && snapshot.system?.tradingMode === 'demo';
  const liveReady = snapshot.system?.liveTradingSupported === true
    && snapshot.unified?.executionEnabled === true
    && snapshot.unified?.legacyExecutionLocked !== true;
  return [
    {
      id: 'data_contract',
      label: 'قرارداد داده و lineage',
      state: !dataKnown ? 'unknown' : dataReady ? 'ready' : 'blocked',
      detail: !dataKnown
        ? 'API پژوهش پاسخ نداده است.'
        : dataReady
          ? 'کندل، feature، manifest و متادیتای بروکر ثبت شده‌اند.'
          : 'حداقل یکی از candle / feature / manifest / broker metadata موجود نیست.'
    },
    {
      id: 'live_feed',
      label: 'تازگی فید بازار',
      state: !feedKnown ? 'unknown' : feedReady ? 'ready' : 'blocked',
      detail: !feedKnown
        ? 'زمان آخرین کندل یا تیک گزارش نشده است.'
        : feedReady
          ? 'کندل و تیک در پنجره تازگی قرار دارند.'
          : 'فید session-aware نیست؛ stale بودن بیرون ساعت بازار لزوماً خرابی نیست.'
    },
    {
      id: 'model_bundle',
      label: 'باندل هماهنگ مدل',
      state: snapshot.unified === null ? 'unknown' : bundleReady ? 'ready' : 'blocked',
      detail: bundleReady
        ? 'تمام headها با قرارداد یکسان تأیید شده‌اند.'
        : snapshot.unified?.bundleBlockReasons?.join('، ') || 'باندل کامل تأییدشده در دسترس نیست.'
    },
    {
      id: 'paper_shadow',
      label: 'ارزیابی Paper / Shadow',
      state: snapshot.unified === null ? 'unknown' : paperReady ? 'ready' : 'blocked',
      detail: paperReady
          ? 'Paper از headهای آموزش‌دیده استفاده می‌کند.'
          : 'Paper یا headهای آموزش‌دیده هنوز از گیت عبور نکرده‌اند.'
    },
    {
      id: 'candidate_demo',
      label: 'مسیر MT5 Demo کاندید',
      state: snapshot.system === null || snapshot.unified === null ? 'unknown' : candidateDemoConfigured ? 'ready' : 'blocked',
      detail: candidateDemoConfigured
        ? 'configured; the actual MT5 Demo account is rechecked before every order.'
        : 'direct MT5 Demo mode is inactive or its independent gates are closed.'
    },
    {
      id: 'live_execution',
      label: 'اجرای واقعی',
      state: snapshot.system === null || snapshot.unified === null ? 'unknown' : liveReady ? 'ready' : 'blocked',
      detail: liveReady
        ? 'همه پرچم‌های اجرای واقعی باز هستند.'
        : 'Live پشتیبانی/فعال نیست یا قفل اجرای legacy برقرار است.'
    }
  ];
}

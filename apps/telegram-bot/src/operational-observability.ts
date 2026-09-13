type UnknownRecord = Record<string, unknown>;
type GateState = 'ready' | 'blocked' | 'unknown';
type FreshnessState = 'fresh' | 'delayed' | 'stale' | 'missing' | 'future';
type UnifiedInferenceMode = 'approved_shadow' | 'candidate_shadow' | 'candidate_paper' | 'candidate_demo' | 'waiting';

export type OperationalPayload = {
  generatedAt: string;
  system: unknown;
  research: unknown;
  unified: unknown;
  risk: unknown;
  feedback: unknown;
  agents: unknown;
};
export type OperationalSummary = {
  generatedAt: string;
  freshness: Array<{ id: string; label: string; state: FreshnessState; ageMinutes: number | null; observedAt: string | null }>;
  gates: Array<{ id: string; label: string; state: GateState; detail: string }>;
  telemetry: {
    symbol: string | null;
    timestamp: string | null;
    decision: string | null;
    confidence: number | null;
    uncertainty: number | null;
    uncertaintySource: 'head_probability_entropy' | 'reported_uncertainty' | null;
    disagreement: number | null;
    regime: string | null;
    regimeConfidence: number | null;
    riskDecision: string | null;
    riskPolicyVersion: string | null;
    newsQuality: string | null;
    calendarQuality: string | null;
  };
  evidence: {
    labeledPredictions: number | null;
    activeHitRate: number | null;
    blockedSignalsLast24h: number | null;
    agentErrors: number | null;
    onlineAgents: number | null;
    totalAgents: number | null;
    dataSchemaVersion: string | null;
    stateVersion: string | null;
  };
  demoConfigured: boolean;
  liveReady: boolean;
};
export type OperationalChartResult = {
  filename: string;
  caption: string;
  svg: string;
};

const record = (value: unknown): UnknownRecord => value !== null && typeof value === 'object'
  ? value as UnknownRecord
  : {};
const array = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
const finite = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value)
  ? value
  : null;
const positiveCount = (value: unknown): boolean => (finite(value) ?? 0) > 0;
const string = (value: unknown): string | null => typeof value === 'string' && value.trim() ? value : null;
const unifiedInferenceMode = (value: unknown): UnifiedInferenceMode | null => (
  value === 'approved_shadow'
  || value === 'candidate_shadow'
  || value === 'candidate_paper'
  || value === 'candidate_demo'
  || value === 'waiting'
) ? value : null;

function freshness(value: unknown, nowMs: number, freshMs: number, staleMs: number): {
  state: FreshnessState;
  ageMinutes: number | null;
  observedAt: string | null;
} {
  const source = string(value);
  if (!source) return { state: 'missing', ageMinutes: null, observedAt: null };
  const parsed = new Date(source);
  if (!Number.isFinite(parsed.getTime())) return { state: 'missing', ageMinutes: null, observedAt: null };
  const ageMs = nowMs - parsed.getTime();
  if (ageMs < -60_000) return { state: 'future', ageMinutes: ageMs / 60_000, observedAt: parsed.toISOString() };
  if (ageMs <= freshMs) return { state: 'fresh', ageMinutes: Math.max(0, ageMs / 60_000), observedAt: parsed.toISOString() };
  if (ageMs <= staleMs) return { state: 'delayed', ageMinutes: ageMs / 60_000, observedAt: parsed.toISOString() };
  return { state: 'stale', ageMinutes: ageMs / 60_000, observedAt: parsed.toISOString() };
}

function normalizedEntropy(values: number[]): number | null {
  if (values.length < 2 || values.some((value) => !Number.isFinite(value) || value < 0)) return null;
  const total = values.reduce((sum, value) => sum + value, 0);
  if (total <= 0) return null;
  const probabilities = values.map((value) => value / total);
  return -probabilities.reduce((sum, value) => value > 0 ? sum + value * Math.log(value) : sum, 0) / Math.log(values.length);
}

export function summarizeOperationalPayload(value: unknown): OperationalSummary {
  const payload = record(value);
  const generatedAt = string(payload.generatedAt) ?? new Date().toISOString();
  const generatedMs = new Date(generatedAt).getTime();
  const nowMs = Number.isFinite(generatedMs) ? generatedMs : Date.now();
  const system = record(payload.system);
  const research = record(payload.research);
  const unified = record(payload.unified);
  const risk = record(payload.risk);
  const feedback = record(payload.feedback);
  const feedbackOverall = record(feedback.overall);
  const agents = record(payload.agents);
  const agentSummary = record(agents.summary);
  const latest = record(array(unified.recentDecisions)[0]);

  const candle = freshness(research.latestCandleAt, nowMs, 3 * 60_000, 15 * 60_000);
  const tick = freshness(research.latestTickAt, nowMs, 2 * 60_000, 10 * 60_000);
  const reaction = freshness(research.latestReactionAt, nowMs, 48 * 60 * 60_000, 7 * 24 * 60 * 60_000);
  const dataKnown = Object.keys(research).length > 0;
  const dataReady = dataKnown
    && positiveCount(research.candles)
    && positiveCount(research.technicalFeatures)
    && positiveCount(research.datasetManifests)
    && positiveCount(research.brokerMetadataVersions);
  const feedKnown = candle.state !== 'missing' && tick.state !== 'missing';
  const feedReady = candle.state === 'fresh' && tick.state === 'fresh';
  const bundleReady = unified.bundleReady === true;
  const paperReady = bundleReady && unified.paperEvaluationEnabled === true && unified.paperUsesTrainedHeads === true;
  const inferenceMode = unifiedInferenceMode(unified.inferenceMode);
  const demoConfigured = system.candidateDemoOrderExecutionConfigured === true
    && unified.candidateDemoExecutionConfigured === true
    && inferenceMode === 'candidate_demo'
    && system.tradingMode === 'demo';
  const liveReady = system.liveTradingSupported === true
    && unified.executionEnabled === true
    && unified.legacyExecutionLocked !== true;

  const predictedHeads = array(latest.heads).map(record).filter((head) => head.status === 'predicted');
  const entropies = predictedHeads.flatMap((head) => {
    const probabilities = [finite(head.pUp), finite(head.pFlat), finite(head.pDown)];
    if (probabilities.some((probability) => probability === null || probability < 0)) return [];
    const entropy = normalizedEntropy(probabilities as number[]);
    return entropy === null ? [] : [entropy];
  });
  const predictions = predictedHeads.flatMap((head) => {
    const prediction = finite(head.prediction);
    return prediction === -1 || prediction === 0 || prediction === 1 ? [prediction] : [];
  });
  const majority = predictions.length
    ? Math.max(...[-1, 0, 1].map((candidate) => predictions.filter((prediction) => prediction === candidate).length))
    : 0;
  const explicitUncertainty = finite(latest.uncertainty);
  const explicitDisagreement = finite(latest.ensembleDisagreement);
  const derivedDisagreement = predictions.length > 1 ? 1 - majority / predictions.length : null;
  const regimes = Object.entries(record(latest.regimeProbabilities))
    .flatMap(([label, probability]) => {
      const parsed = finite(probability);
      return parsed !== null && parsed >= 0 ? [{ label, probability: parsed }] : [];
    })
    .sort((left, right) => right.probability - left.probability);
  const riskDecision = record(latest.riskDecision);
  const riskDecisionLabel = [riskDecision.status, riskDecision.decision, riskDecision.action].map(string).find(Boolean) ?? null;

  return {
    generatedAt,
    freshness: [
      { id: 'candle', label: 'کندل', ...candle },
      { id: 'tick', label: 'تیک', ...tick },
      { id: 'reaction', label: 'واکنش خبر', ...reaction }
    ],
    gates: [
      {
        id: 'data_contract',
        label: 'قرارداد داده و lineage',
        state: !dataKnown ? 'unknown' : dataReady ? 'ready' : 'blocked',
        detail: !dataKnown ? 'Research API missing' : dataReady ? 'candle + features + manifest + broker metadata' : 'PIT dataset components missing'
      },
      {
        id: 'live_feed',
        label: 'تازگی فید',
        state: !feedKnown ? 'unknown' : feedReady ? 'ready' : 'blocked',
        detail: !feedKnown ? 'candle/tick timestamp missing' : feedReady ? 'candle and tick are current' : 'session-unaware stale/lagged feed'
      },
      {
        id: 'model_bundle',
        label: 'باندل هماهنگ مدل',
        state: !Object.keys(unified).length ? 'unknown' : bundleReady ? 'ready' : 'blocked',
        detail: bundleReady ? 'coherent approved heads' : array(unified.bundleBlockReasons).map(String).join(', ') || 'bundle not ready'
      },
      {
        id: 'paper_shadow',
        label: 'Paper / Shadow',
        state: !Object.keys(unified).length ? 'unknown' : paperReady ? 'ready' : 'blocked',
        detail: paperReady ? 'paper uses trained heads' : 'paper trained-head gate is closed'
      },
      {
        id: 'candidate_demo',
        label: 'مسیر MT5 Demo کاندید',
        state: !Object.keys(system).length || !Object.keys(unified).length ? 'unknown' : demoConfigured ? 'ready' : 'blocked',
        detail: demoConfigured ? 'configured; actual MT5 Demo account is rechecked before every order' : 'direct MT5 Demo mode is inactive or its independent gate is closed'
      },
      {
        id: 'live_execution',
        label: 'اجرای واقعی',
        state: !Object.keys(system).length || !Object.keys(unified).length ? 'unknown' : liveReady ? 'ready' : 'blocked',
        detail: liveReady ? 'support + execution + lock gates passed' : 'live unsupported/disabled or legacy lock enabled'
      }
    ],
    telemetry: {
      symbol: string(latest.symbol),
      timestamp: string(latest.timestamp),
      decision: string(latest.decision),
      confidence: finite(latest.confidence),
      uncertainty: entropies.length ? entropies.reduce((sum, entropy) => sum + entropy, 0) / entropies.length : explicitUncertainty,
      uncertaintySource: entropies.length ? 'head_probability_entropy' : explicitUncertainty !== null ? 'reported_uncertainty' : null,
      disagreement: explicitDisagreement ?? derivedDisagreement,
      regime: regimes[0]?.label ?? null,
      regimeConfidence: regimes[0]?.probability ?? null,
      riskDecision: riskDecisionLabel,
      riskPolicyVersion: string(latest.riskPolicyVersion),
      newsQuality: string(latest.newsQuality),
      calendarQuality: string(latest.calendarQuality)
    },
    evidence: {
      labeledPredictions: finite(feedbackOverall.labeledPredictions),
      activeHitRate: finite(feedbackOverall.activeHitRate),
      blockedSignalsLast24h: finite(risk.blockedSignalsLast24h),
      agentErrors: finite(agentSummary.errors),
      onlineAgents: finite(agentSummary.online),
      totalAgents: finite(agentSummary.total),
      dataSchemaVersion: string(research.marketObservationSchemaVersion),
      stateVersion: string(research.unifiedStateVersion)
    },
    demoConfigured,
    liveReady
  };
}

const xml = (value: unknown): string => String(value ?? '')
  .replaceAll('&', '&amp;')
  .replaceAll('<', '&lt;')
  .replaceAll('>', '&gt;')
  .replaceAll('"', '&quot;')
  .replaceAll("'", '&apos;');
const number = (value: number | null, digits = 1): string => value === null
  ? 'N/A'
  : new Intl.NumberFormat('en-US', { maximumFractionDigits: digits }).format(value);
const percent = (value: number | null): string => value === null ? 'N/A' : `${number(value * 100, 1)}%`;
const stateColor: Record<GateState | FreshnessState, string> = {
  ready: '#55dda2',
  blocked: '#ff7f86',
  unknown: '#ffc266',
  fresh: '#55dda2',
  delayed: '#ffc266',
  stale: '#ff7f86',
  missing: '#8da7b7',
  future: '#ffc266'
};
const stateText: Record<GateState | FreshnessState, string> = {
  ready: 'READY',
  blocked: 'BLOCKED',
  unknown: 'UNKNOWN',
  fresh: 'FRESH',
  delayed: 'DELAYED',
  stale: 'STALE',
  missing: 'MISSING',
  future: 'CLOCK SKEW'
};

export function buildOperationalChart(value: unknown): OperationalChartResult {
  const summary = summarizeOperationalPayload(value);
  const width = 1000;
  const height = 920;
  const gateRows = summary.gates.map((gate, index) => {
    const y = 214 + index * 58;
    const color = stateColor[gate.state];
    return [
      `<rect x="55" y="${y}" width="540" height="46" rx="10" fill="#0d1d29" stroke="${color}" stroke-opacity=".55"/>`,
      `<circle cx="82" cy="${y + 23}" r="8" fill="${color}"/>`,
      `<text x="105" y="${y + 20}" class="gate rtl">${xml(gate.label)}</text>`,
      `<text x="105" y="${y + 36}" class="detail ltr">${xml(gate.detail)}</text>`,
      `<text x="575" y="${y + 28}" text-anchor="end" class="state ltr" fill="${color}">${stateText[gate.state]}</text>`
    ].join('');
  }).join('');
  const freshnessCards = summary.freshness.map((item, index) => {
    const x = 55 + index * 183;
    const color = stateColor[item.state];
    const age = item.ageMinutes === null ? 'age N/A' : `${number(Math.abs(item.ageMinutes), item.ageMinutes < 10 ? 1 : 0)} min`;
    return [
      `<rect x="${x}" y="116" width="168" height="73" rx="12" fill="#0d1d29" stroke="#263f50"/>`,
      `<circle cx="${x + 20}" cy="139" r="6" fill="${color}"/>`,
      `<text x="${x + 34}" y="143" class="small rtl">${xml(item.label)}</text>`,
      `<text x="${x + 18}" y="171" class="state ltr" fill="${color}">${stateText[item.state]}</text>`,
      `<text x="${x + 150}" y="171" text-anchor="end" class="detail ltr">${xml(age)}</text>`
    ].join('');
  }).join('');
  const telemetry = summary.telemetry;
  const evidence = summary.evidence;
  const metricCards = [
    ['Decision', telemetry.decision ?? 'N/A', telemetry.decision === 'buy' ? '#55dda2' : telemetry.decision === 'sell' ? '#ff7f86' : '#ffc266'],
    ['Confidence', percent(telemetry.confidence), '#58b9ff'],
    ['Uncertainty', percent(telemetry.uncertainty), telemetry.uncertainty === null ? '#8da7b7' : '#ffc266'],
    ['Disagreement', percent(telemetry.disagreement), telemetry.disagreement === null ? '#8da7b7' : '#ffc266'],
    ['Regime', telemetry.regime ?? 'MISSING', telemetry.regime ? '#58b9ff' : '#8da7b7'],
    ['Risk decision', telemetry.riskDecision ?? 'MISSING', telemetry.riskDecision ? '#ffc266' : '#8da7b7']
  ].map(([label, valueText, color], index) => {
    const column = index % 2;
    const row = Math.floor(index / 2);
    const x = 630 + column * 158;
    const y = 214 + row * 104;
    return [
      `<rect x="${x}" y="${y}" width="143" height="88" rx="12" fill="#0d1d29" stroke="#263f50"/>`,
      `<text x="${x + 14}" y="${y + 25}" class="detail ltr">${xml(label)}</text>`,
      `<text x="${x + 14}" y="${y + 60}" class="metric ltr" fill="${color}">${xml(valueText)}</text>`
    ].join('');
  }).join('');
  const readyCount = summary.gates.filter((gate) => gate.state === 'ready').length;
  const liveColor = summary.liveReady ? '#55dda2' : '#ff7f86';
  const body = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="title desc">`,
    '<title id="title">Operational readiness and telemetry</title>',
    '<desc id="desc">Current readiness gates, market data freshness, model uncertainty and risk telemetry from API values only.</desc>',
    '<defs><linearGradient id="bg" x1="0" x2="1" y1="0" y2="1"><stop stop-color="#071018"/><stop offset="1" stop-color="#10283b"/></linearGradient></defs>',
    '<style>text{font-family:Tahoma,"Segoe UI",Arial,sans-serif;fill:#edf7fc}.rtl{direction:rtl;unicode-bidi:embed}.ltr{direction:ltr;unicode-bidi:embed}.title{font-size:30px;font-weight:700}.subtitle{font-size:14px;fill:#8da7b7}.small{font-size:13px}.gate{font-size:14px;font-weight:700}.detail{font-size:10px;fill:#8da7b7}.state{font-size:11px;font-weight:700}.metric{font-size:18px;font-weight:700}</style>',
    `<rect width="${width}" height="${height}" fill="url(#bg)"/>`,
    '<text x="945" y="55" text-anchor="end" class="title rtl">آمادگی عملیاتی و Telemetry</text>',
    `<text x="945" y="82" text-anchor="end" class="subtitle rtl">فقط دادهٔ API · بدون سری یا مقدار ساختگی · ${xml(summary.generatedAt)}</text>`,
    '<text x="55" y="104" class="small rtl">تازگی داده</text>',
    freshnessCards,
    '<text x="55" y="207" class="small rtl">گیت‌های آمادگی</text>',
    gateRows,
    '<text x="630" y="207" class="small rtl">آخرین تصمیم هماهنگ</text>',
    metricCards,
    `<text x="630" y="550" class="detail rtl">نماد / زمان: ${xml(telemetry.symbol ?? 'MISSING')} · ${xml(telemetry.timestamp ?? 'MISSING')}</text>`,
    `<text x="630" y="570" class="detail rtl">منبع عدم‌قطعیت: ${xml(telemetry.uncertaintySource ?? 'MISSING')}</text>`,
    `<text x="630" y="590" class="detail rtl">خبر: ${xml(telemetry.newsQuality ?? 'MISSING')} · کلندر: ${xml(telemetry.calendarQuality ?? 'MISSING')}</text>`,
    '<rect x="55" y="600" width="890" height="116" rx="16" fill="#0a1721" stroke="#2a4b5d"/>',
    `<text x="80" y="637" class="small rtl">شواهد: feedback ${xml(number(evidence.labeledPredictions, 0))} · active hit ${xml(percent(evidence.activeHitRate))} · blocked 24h ${xml(number(evidence.blockedSignalsLast24h, 0))}</text>`,
    `<text x="80" y="668" class="small rtl">ایجنت: ${xml(number(evidence.onlineAgents, 0))}/${xml(number(evidence.totalAgents, 0))} online · error/stale ${xml(number(evidence.agentErrors, 0))}</text>`,
    `<text x="80" y="697" class="detail ltr">data=${xml(evidence.dataSchemaVersion ?? 'MISSING')} · state=${xml(evidence.stateVersion ?? 'MISSING')}</text>`,
    `<rect x="55" y="744" width="890" height="100" rx="16" fill="${liveColor}" fill-opacity=".09" stroke="${liveColor}"/>`,
    `<text x="82" y="780" class="title ltr" fill="${liveColor}">LIVE ${summary.liveReady ? 'READY' : 'NOT READY'}</text>`,
    `<text x="82" y="814" class="small ltr" fill="${summary.demoConfigured ? '#55dda2' : '#ffc266'}">MT5 DEMO DIRECT ${summary.demoConfigured ? 'CONFIGURED' : 'NOT CONFIGURED'}</text>`,
    `<text x="918" y="779" text-anchor="end" class="small rtl">${readyCount} / ${summary.gates.length} گیت آماده</text>`,
    '<text x="918" y="814" text-anchor="end" class="detail rtl">اجرای مستقیم فقط روی حساب MT5 Demo است؛ Live همچنان قفل و دارای گیت مستقل است.</text>',
    '<text x="55" y="900" class="detail ltr">Forex AI Trader · honest operational snapshot</text>',
    '</svg>'
  ].join('');
  return {
    filename: 'operational-readiness.svg',
    caption: `📊 آمادگی عملیاتی: ${readyCount}/${summary.gates.length} گیت آماده | Demo MT5: ${summary.demoConfigured ? 'CONFIGURED' : 'NOT CONFIGURED'} | Live: ${summary.liveReady ? 'READY' : 'NOT READY'}`,
    svg: body
  };
}

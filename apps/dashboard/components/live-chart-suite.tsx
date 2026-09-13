'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  DecisionLearningReport,
  ExecutionStatus,
  ModelRecent,
  UnifiedMarketAnalytics,
  UnifiedRlShadowOverview,
  UnifiedTrainingProgress
} from '../lib/api';
import {
  CHART_TELEMETRY_SOURCE_TOTAL,
  chartTelemetryAvailability,
  chartTelemetryStatusText,
  latestTelemetryWatermark,
  type ChartTelemetryWatermarks,
  type ChartTelemetryConnection
} from '../lib/chart-telemetry';
import type { HistoricalFastOpportunityTelemetry } from '../lib/historical-fast-opportunity';
import type { ActiveTrainingObservation } from '../lib/active-training-observation';
import { ExitProtectionCharts } from './exit-protection-charts';
import { BrokerPerformanceCharts } from './broker-performance-charts';
import { LanguageLearningCharts } from './language-learning-charts';
import { ModelRlAnalytics } from './model-rl-analytics';
import { TradeLearningScorecards } from './trade-learning-scorecards';
import { FastProfitNeuralCharts } from './fast-profit-neural-charts';
import { ExpertPortfolioCharts } from './expert-portfolio-charts';

type ChartTelemetry = {
  ok?: boolean;
  generatedAt?: string;
  available?: number;
  total?: number;
  overview?: Record<string, any> | null;
  execution?: ExecutionStatus | null;
  modelAnalytics?: UnifiedMarketAnalytics | null;
  trainingProgress?: UnifiedTrainingProgress | null;
  modelRecent?: ModelRecent | null;
  languageProgress?: Record<string, any> | null;
  decisionLearning?: DecisionLearningReport | null;
  rlShadow?: UnifiedRlShadowOverview | null;
  historicalFastProfit?: HistoricalFastOpportunityTelemetry | null;
  activeTraining?: ActiveTrainingObservation | null;
  watermarks?: ChartTelemetryWatermarks;
};

type Props = {
  initialOverview: Record<string, any> | null;
  initialExecution: ExecutionStatus | null;
  initialModelAnalytics: UnifiedMarketAnalytics | null;
  initialTrainingProgress: UnifiedTrainingProgress | null;
  initialModelRecent: ModelRecent | null;
  initialLanguageProgress: Record<string, any> | null;
  initialDecisionLearning: DecisionLearningReport | null;
  initialRlShadow: UnifiedRlShadowOverview | null;
};

const validDate = (value: string | undefined): string => {
  if (!value) return '—';
  const date = new Date(value);
  return Number.isFinite(date.getTime())
    ? new Intl.DateTimeFormat('fa-IR', { dateStyle: 'short', timeStyle: 'medium' }).format(date)
    : '—';
};

const observationDate = (value: string | null | undefined): string => validDate(value ?? undefined);

export function LiveChartSuite(props: Props): React.ReactElement {
  const initialAvailable = [
    props.initialOverview,
    props.initialExecution,
    props.initialModelAnalytics,
    props.initialTrainingProgress,
    props.initialModelRecent,
    props.initialLanguageProgress,
    props.initialDecisionLearning,
    props.initialRlShadow
  ].filter((value) => value !== null).length;
  const initialAvailability = chartTelemetryAvailability({
    available: initialAvailable,
    total: CHART_TELEMETRY_SOURCE_TOTAL
  });
  const [telemetry, setTelemetry] = useState<ChartTelemetry>({
    ok: initialAvailable > 0,
    // A timestamp is shown only after a real telemetry response arrives.
    // Creating separate server/client clocks here caused hydration flicker.
    generatedAt: undefined,
    available: initialAvailable,
    total: CHART_TELEMETRY_SOURCE_TOTAL,
    overview: props.initialOverview,
    execution: props.initialExecution,
    modelAnalytics: props.initialModelAnalytics,
    trainingProgress: props.initialTrainingProgress,
    modelRecent: props.initialModelRecent,
    languageProgress: props.initialLanguageProgress,
    decisionLearning: props.initialDecisionLearning,
    rlShadow: props.initialRlShadow
  });
  const [connection, setConnection] = useState<ChartTelemetryConnection>(initialAvailability.connection);
  const inFlight = useRef(false);

  const refresh = useCallback(async (): Promise<void> => {
    if (inFlight.current || document.visibilityState === 'hidden') return;
    inFlight.current = true;
    setConnection('refreshing');
    try {
      const response = await fetch('/api/telemetry/charts', { cache: 'no-store', credentials: 'same-origin' });
      if (!response.ok) throw new Error(`CHART_TELEMETRY_HTTP_${response.status}`);
      const next = await response.json() as ChartTelemetry;
      if (next.ok !== true) throw new Error('CHART_TELEMETRY_UNAVAILABLE');
      setTelemetry((current) => ({
        ...current,
        ...next,
        overview: next.overview ?? current.overview,
        execution: next.execution ?? current.execution,
        modelAnalytics: next.modelAnalytics ?? current.modelAnalytics,
        trainingProgress: next.trainingProgress ?? current.trainingProgress,
        modelRecent: next.modelRecent ?? current.modelRecent,
        languageProgress: next.languageProgress ?? current.languageProgress,
        decisionLearning: next.decisionLearning ?? current.decisionLearning,
        rlShadow: next.rlShadow ?? current.rlShadow,
        historicalFastProfit: next.historicalFastProfit ?? current.historicalFastProfit,
        activeTraining: next.activeTraining ?? null
      }));
      setConnection(chartTelemetryAvailability(next).connection);
    } catch {
      // Keep the last valid snapshot visible; the badge makes stale data explicit.
      setConnection('stale');
    } finally {
      inFlight.current = false;
    }
  }, []);

  useEffect(() => {
    // Keep the first server render lightweight. Heavy learning evidence and
    // RL feedback are loaded immediately after hydration, then refreshed on
    // the normal interval. This prevents a large research report from making
    // the dashboard look offline during project startup.
    void refresh();
    const timer = window.setInterval(() => void refresh(), 30_000);
    const onVisible = (): void => { if (document.visibilityState === 'visible') void refresh(); };
    document.addEventListener('visibilitychange', onVisible);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener('visibilitychange', onVisible);
    };
  }, [refresh]);

  const brokerPerformance = telemetry.overview === null ? null : telemetry.overview?.demoPerformance;
  const availability = chartTelemetryAvailability(telemetry);
  const latestObservation = latestTelemetryWatermark(telemetry.watermarks);
  return <>
    <div className="chart-live-status" role="status" aria-live="polite">
      <span className={`pill ${connection === 'live' ? 'good' : connection === 'stale' ? 'bad' : 'warn'}`}>
        {chartTelemetryStatusText(connection, availability)}
      </span>
      <small>Data freshness watermark: {observationDate(latestObservation)} (API response time is transport-only)</small>
      <small>زمان دریافت پاسخ API: {validDate(telemetry.generatedAt)} · اتصال‌ها: {availability.available}/{availability.total} · چرخه: ۳۰ ثانیه</small>
      <small>آخرین مشاهده‌ها — حساب MT5: {observationDate(telemetry.watermarks?.brokerAccount)} · اجرای Demo: {observationDate(telemetry.watermarks?.demoExecution)} · تصمیم بازار: {observationDate(telemetry.watermarks?.marketDecision)} · آخرین آموزش تمام‌شده: {observationDate(telemetry.watermarks?.modelTraining)} · heartbeat آموزش فعال: {observationDate(telemetry.watermarks?.modelTrainingActive)} · مدل زبان: {observationDate(telemetry.watermarks?.languageModel)} · بازخورد RL: {observationDate(telemetry.watermarks?.rlFeedback)} · سبد متخصص‌ها: {observationDate(telemetry.watermarks?.expertPortfolio)}</small>
      {telemetry.activeTraining ? <small>
        آموزش فعال: {telemetry.activeTraining.label} · فاز: {telemetry.activeTraining.phase} · شروع: {observationDate(telemetry.activeTraining.startedAt)} · heartbeat: {observationDate(telemetry.activeTraining.lastHeartbeatAt)} · پیشرفت گزارش‌شدهٔ task: {telemetry.activeTraining.progress === null ? 'N/A' : `${telemetry.activeTraining.progress.toLocaleString('fa-IR', { maximumFractionDigits: 1 })}٪`} (درصد یادگیری/کیفیت مدل نیست)
      </small> : <small>آموزش سنگین فعال: ندارد؛ آخرین نتیجهٔ کامل در نمودار تاریخی بالا مستقل باقی می‌ماند.</small>}
    </div>
    <ModelRlAnalytics
      analytics={telemetry.modelAnalytics ?? null}
      progress={telemetry.trainingProgress ?? null}
      recent={telemetry.modelRecent ?? null}
      rlShadow={telemetry.rlShadow ?? null}
    />
    <ExpertPortfolioCharts
      portfolio={telemetry.modelAnalytics?.expertPortfolio ?? null}
      analytics={telemetry.modelAnalytics}
      activeTraining={telemetry.activeTraining ?? null}
    />
    <FastProfitNeuralCharts
      analytics={telemetry.modelAnalytics ?? null}
      learning={telemetry.decisionLearning ?? null}
      historical={telemetry.historicalFastProfit ?? null}
    />
    <LanguageLearningCharts progress={telemetry.languageProgress ?? null} />
    <BrokerPerformanceCharts performance={brokerPerformance ?? null} />
    <ExitProtectionCharts execution={telemetry.execution ?? null} />
    <TradeLearningScorecards learning={telemetry.decisionLearning ?? null} />
  </>;
}

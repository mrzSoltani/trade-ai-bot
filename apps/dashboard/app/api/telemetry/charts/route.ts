import { NextResponse } from 'next/server';
import {
  getDecisionLearning,
  getExecutionStatus,
  getLanguageLearningProgress,
  getLiveAgents,
  getModelRecent,
  getOverview,
  getUnifiedMarketAnalytics,
  getUnifiedTrainingProgress
} from '../../../../lib/api';
import { CHART_TELEMETRY_SOURCE_TOTAL } from '../../../../lib/chart-telemetry';
import { expertPortfolioWatermark } from '../../../../lib/expert-portfolio';
import { getUnifiedRlShadowOverview } from '../../../../lib/server-rl-shadow';
import { getHistoricalFastOpportunityTelemetry } from '../../../../lib/server-fast-opportunity';
import { activeTrainingObservation } from '../../../../lib/active-training-observation';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

export async function GET(): Promise<NextResponse> {
  const [overview, execution, modelAnalytics, trainingProgress, modelRecent, languageProgress, decisionLearning, historicalFastProfit, liveAgents] = await Promise.all([
    getOverview(),
    getExecutionStatus(),
    getUnifiedMarketAnalytics(60),
    getUnifiedTrainingProgress(12),
    getModelRecent(),
    getLanguageLearningProgress(),
    getDecisionLearning(),
    getHistoricalFastOpportunityTelemetry(),
    getLiveAgents()
  ]);
  const rlShadow = await getUnifiedRlShadowOverview(modelRecent);
  const available = [overview, execution, modelAnalytics, trainingProgress, modelRecent, languageProgress, decisionLearning, rlShadow, historicalFastProfit]
    .filter((value) => value !== null).length;
  const decisions = modelAnalytics?.decisions ?? [];
  const progressPoints = trainingProgress?.points ?? [];
  const languagePoints = Array.isArray(languageProgress?.points) ? languageProgress.points : [];
  const demoTrades = execution?.recentTrades?.filter((trade) => trade.source === 'demo') ?? [];
  const demoMarks = execution?.openPositions?.filter((position) => position.source === 'demo') ?? [];
  const trainedLanguage = languagePoints.filter((point) => point?.resultStatus === 'trained');
  const rlLatest = (rlShadow?.feedback ?? []).flatMap((item) => (
    typeof item.latestAvailableAt === 'string' ? [item.latestAvailableAt] : []
  )).sort().at(-1) ?? null;
  const activeTraining = activeTrainingObservation(liveAgents);

  return NextResponse.json({
    ok: available > 0,
    generatedAt: new Date().toISOString(),
    available,
    total: CHART_TELEMETRY_SOURCE_TOTAL,
    overview,
    execution,
    modelAnalytics,
    trainingProgress,
    modelRecent,
    languageProgress,
    decisionLearning,
    rlShadow,
    historicalFastProfit,
    activeTraining,
    watermarks: {
      brokerAccount: overview?.demoPerformance?.freshness?.accountObservedAt ?? null,
      demoExecution: [
        ...demoTrades.flatMap((trade) => typeof trade.closedAt === 'string' ? [trade.closedAt] : []),
        ...demoMarks.flatMap((position) => typeof position.lastBrokerMarkAt === 'string' ? [position.lastBrokerMarkAt] : [])
      ].sort().at(-1) ?? null,
      marketDecision: decisions.at(-1)?.timestamp ?? null,
      modelTraining: progressPoints.at(-1)?.finishedAt ?? progressPoints.at(-1)?.startedAt ?? null,
      modelTrainingActive: activeTraining?.lastHeartbeatAt ?? null,
      languageAttempt: languagePoints.at(-1)?.occurredAt ?? null,
      languageModel: trainedLanguage.at(-1)?.occurredAt ?? null,
      rlFeedback: rlLatest,
      historicalFastProfit: historicalFastProfit?.dataWatermark ?? null,
      // Portfolio freshness is evidence time. The response/generatedAt clock
      // must never make stale or absent expert evidence look fresh.
      expertPortfolio: expertPortfolioWatermark(modelAnalytics?.expertPortfolio)
    }
  }, {
    status: available > 0 ? 200 : 503,
    headers: { 'cache-control': 'no-store, max-age=0' }
  });
}

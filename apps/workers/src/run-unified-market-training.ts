import { loadProjectEnvironment } from '@forex-ai/utils';
import { runUnifiedMarketTraining } from './unified-market-training';
import { flushAgentHeartbeats, updateAgent } from './agent-heartbeat';

loadProjectEnvironment();

// Manual entry point for the only coordinated M1/M5/M15/H1 training lane.
// `force=true` bypasses the scheduler interval, but never bypasses dataset,
// walk-forward, cost, model-quality, state-contract, or approval gates.
updateAgent('unified_market_training', {
  status: 'running',
  phase: 'manual_v7_per_symbol_multi_horizon_training',
  progress: 5,
  detail: 'آموزش دستی v6 برای headهای ۵، ۱۵ و ۳۰ دقیقه آغاز شد؛ فقط Research Shadow'
});
void flushAgentHeartbeats();
runUnifiedMarketTraining(true)
  .then(async (result) => {
    const failedHeads = result.horizons.filter((head) => head.status === 'failed').length;
    const trainedHeads = result.horizons.filter((head) => head.status === 'trained').length;
    const rejectedHeads = result.horizons.filter((head) => head.status === 'rejected').length;
    updateAgent('unified_market_training', {
      status: result.status === 'failed' || failedHeads > 0
        ? 'error'
        : result.status === 'skipped'
          ? 'waiting'
          : 'healthy',
      phase: result.status === 'trained'
        ? 'bundle_shadow_ready'
        : result.status === 'rejected'
          ? 'bundle_not_promoted'
          : result.status,
      progress: 100,
      runId: result.bundleId,
      detail: result.detail,
      error: result.status === 'failed' || failedHeads > 0 ? result.detail : undefined,
      metrics: {
        heads: result.horizons.length,
        trained: trainedHeads,
        rejected: rejectedHeads,
        failed: failedHeads,
        trainingSymbols: [...new Set(result.horizons.map((head) => head.trainingSymbol))].join(','),
        failedHeadDetails: JSON.stringify(result.horizons
          .filter((head) => head.status === 'failed')
          .map((head) => ({
            trainingSymbol: head.trainingSymbol,
            horizonMinutes: head.horizonMinutes,
            detail: head.detail ?? 'UNIFIED_TRAINING_HEAD_FAILED'
          })))
      }
    });
    await flushAgentHeartbeats();
    console.info(JSON.stringify(result));
    process.exitCode = result.status === 'failed' ? 1 : 0;
  })
  .catch(async (error: unknown) => {
    const detail = error instanceof Error ? error.message : 'UNIFIED_MARKET_TRAINING_ERROR';
    updateAgent('unified_market_training', { status: 'error', phase: 'failed', progress: 100, error: detail, detail });
    await flushAgentHeartbeats();
    console.error(JSON.stringify({
      component: 'unified_market_bundle',
      status: 'failed',
      detail
    }));
    process.exitCode = 1;
  });

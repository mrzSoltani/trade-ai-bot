import { loadProjectEnvironment } from '@forex-ai/utils';
import { runImpulsePrecursorTraining } from './impulse-precursor-training';
import { flushAgentHeartbeats, updateAgent } from './agent-heartbeat';

loadProjectEnvironment();

// Manual research entry point. Stage A estimates only whether a fully matured
// five-minute path contains an executable cost-aware fast impulse; it can
// never select direction or send an order.
updateAgent('impulse_precursor_learning', {
  status: 'running',
  phase: 'manual_opportunity_stage_a_training',
  progress: 5,
  detail: 'آموزش دستی Stage A آغاز شد؛ پیش‌نشانگرهای تکرارشوندهٔ جهش 1R/1.5R/2R در پنج کندل آینده را می‌آموزد و شواهد هم‌پوشان را کم‌وزن می‌کند؛ خروجی جهت یا سفارش نمی‌دهد'
});
void flushAgentHeartbeats();
runImpulsePrecursorTraining()
  .then(async (result) => {
    updateAgent('impulse_precursor_learning', {
      status: result.status === 'failed'
        ? 'error'
        : result.status === 'rejected'
          ? 'blocked'
          : result.status === 'skipped'
            ? 'waiting'
            : 'healthy',
      phase: result.status === 'trained'
        ? 'research_sidecar_ready'
        : result.status === 'rejected'
          ? 'oos_quality_gate_rejected'
          : result.status,
      progress: result.status === 'skipped' ? 0 : 100,
      runId: result.version,
      detail: result.detail,
      error: result.status === 'failed' ? result.detail : undefined,
      metrics: {
        samples: result.samples,
        positives: result.positives,
        positiveRate: result.positiveRate,
        quietSamples: result.tierCounts.quiet,
        mediumImpulseSamples: result.tierCounts.medium,
        strongImpulseSamples: result.tierCounts.strong,
        exceptionalImpulseSamples: result.tierCounts.exceptional,
        immediateFastProfitSamples:
          result.speedCounts.immediateOneToTwoBars,
        threeBarFastProfitSamples: result.speedCounts.fastThreeBars,
        lateFastProfitSamples: result.speedCounts.lateFourToFiveBars,
        noFastProfitSamples: result.speedCounts.noFastProfit,
        xauSixDollarEligible: result.xauSixDollar.eligible,
        xauSixDollarPositives: result.xauSixDollar.positives,
        effectiveWeightedSamples:
          result.weightDiagnostics?.effectiveSamples ?? 0,
        stableFeatureCount:
          result.featureStability?.topFeatures.length ?? 0,
        testRocAuc: result.metrics?.test_roc_auc ?? 0,
        testAveragePrecision: result.metrics?.test_average_precision ?? 0,
        validationAveragePrecisionLift:
          result.probabilityQuality?.validationOos.averagePrecisionLift ?? 0,
        validationBrier:
          result.probabilityQuality?.validationOos.brierScore ?? 0,
        validationCalibrationError:
          result.probabilityQuality?.validationOos.expectedCalibrationError ?? 0,
        testAveragePrecisionLift:
          result.probabilityQuality?.lockedHoldout.averagePrecisionLift ?? 0,
        testBrier:
          result.probabilityQuality?.lockedHoldout.brierScore ?? 0,
        testCalibrationError:
          result.probabilityQuality?.lockedHoldout.expectedCalibrationError ?? 0,
        executionAllowed: false
      }
    });
    await flushAgentHeartbeats();
    console.info(JSON.stringify(result));
    process.exitCode = result.status === 'failed' ? 1 : 0;
  })
  .catch(async (error: unknown) => {
    const detail = error instanceof Error
      ? error.message
      : 'IMPULSE_PRECURSOR_TRAINING_ERROR';
    updateAgent('impulse_precursor_learning', { status: 'error', phase: 'failed', progress: 100, detail, error: detail });
    await flushAgentHeartbeats();
    console.error(JSON.stringify({
      component: 'impulse_precursor_5m',
      status: 'failed',
      detail,
      executionAllowed: false
    }));
    process.exitCode = 1;
  });

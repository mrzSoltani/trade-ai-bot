import { loadProjectEnvironment } from '@forex-ai/utils';
import { runFastScalpTraining } from './fast-scalp-training';
import { startAgentHeartbeat, stopAgentHeartbeat, updateAgent } from './agent-heartbeat';

loadProjectEnvironment();
startAgentHeartbeat();
updateAgent('fast_scalp_training', { status: 'running', phase: 'manual_run', detail: 'آموزش دستی Fast Scalp آغاز شد' });
runFastScalpTraining()
  .then((result) => {
    console.log(JSON.stringify(result, null, 2));
    updateAgent('fast_scalp_training', { status: result.status === 'trained' ? 'healthy' : result.status === 'rejected' ? 'blocked' : result.status === 'failed' ? 'error' : 'waiting', phase: result.status, progress: 100, runId: result.version, detail: result.detail, metrics: { samples: result.samples ?? 0, ...(result.metrics ?? {}) } });
    void stopAgentHeartbeat();
    process.exitCode = result.status === 'failed' ? 1 : 0;
  })
  .catch((error) => {
    console.error(error instanceof Error ? error.message : error);
    updateAgent('fast_scalp_training', { status: 'error', phase: 'failed', error: error instanceof Error ? error.message : 'FAST_SCALP_TRAINING_ERROR' });
    void stopAgentHeartbeat();
    process.exitCode = 1;
  });

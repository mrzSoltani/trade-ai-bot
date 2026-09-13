import { loadProjectEnvironment } from '@forex-ai/utils';
import { runUnifiedSequenceChallengerTraining } from './unified-sequence-challenger-training';

loadProjectEnvironment();

runUnifiedSequenceChallengerTraining(true, (progress) => {
  console.info(JSON.stringify({
    component: 'unified_sequence_challenger_bundle',
    event: 'progress',
    ...progress,
    executionAllowed: false
  }));
})
  .then((result) => {
    console.info(JSON.stringify(result));
    process.exitCode = result.status === 'failed' ? 1 : 0;
  })
  .catch((error: unknown) => {
    console.error(JSON.stringify({
      component: 'unified_sequence_challenger_bundle',
      status: 'failed',
      detail: error instanceof Error
        ? error.message
        : 'UNIFIED_TCN_CHALLENGER_TRAINING_ERROR',
      executionAllowed: false
    }));
    process.exitCode = 1;
  });

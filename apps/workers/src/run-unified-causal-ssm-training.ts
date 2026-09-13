import { loadProjectEnvironment } from '@forex-ai/utils';
import { runUnifiedCausalSsmChallengerTraining } from './unified-sequence-challenger-training';

loadProjectEnvironment();

runUnifiedCausalSsmChallengerTraining(true, (progress) => {
  console.info(JSON.stringify({
    component: 'unified_causal_ssm_challenger_bundle',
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
      component: 'unified_causal_ssm_challenger_bundle',
      status: 'failed',
      detail: error instanceof Error
        ? error.message
        : 'UNIFIED_CAUSAL_SSM_CHALLENGER_TRAINING_ERROR',
      executionAllowed: false
    }));
    process.exitCode = 1;
  });

import { loadProjectEnvironment } from '@forex-ai/utils';
import { runUnifiedNeuralChallengerTraining } from './unified-neural-challenger-training';

loadProjectEnvironment();

runUnifiedNeuralChallengerTraining(true)
  .then((result) => {
    console.info(JSON.stringify(result));
    process.exitCode = result.status === 'failed' ? 1 : 0;
  })
  .catch((error: unknown) => {
    console.error(JSON.stringify({
      component: 'unified_neural_challenger_bundle',
      status: 'failed',
      detail: error instanceof Error
        ? error.message
        : 'UNIFIED_NEURAL_CHALLENGER_TRAINING_ERROR'
    }));
    process.exitCode = 1;
  });

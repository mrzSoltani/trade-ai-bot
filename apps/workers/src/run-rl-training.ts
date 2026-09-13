import { loadProjectEnvironment } from '@forex-ai/utils';
import { runUnifiedRlTrainingCycle } from './rl-training';

loadProjectEnvironment();

runUnifiedRlTrainingCycle()
  .then((result) => {
    console.info(JSON.stringify(result));
    process.exitCode = result.results.some((item) => item.status === 'failed') ? 1 : 0;
  })
  .catch((error: unknown) => {
    console.error(JSON.stringify({ component: 'rl_policy', status: 'failed', detail: error instanceof Error ? error.message : 'RL_TRAINING_ERROR' }));
    process.exitCode = 1;
  });

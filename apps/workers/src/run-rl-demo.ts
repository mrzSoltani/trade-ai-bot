import { loadProjectEnvironment } from '@forex-ai/utils';
import { runRlDemoCycle } from './rl-demo';

loadProjectEnvironment();

runRlDemoCycle()
  .then((result) => {
    console.info(JSON.stringify(result));
    process.exitCode = result.status === 'failed' ? 1 : 0;
  })
  .catch((error: unknown) => {
    console.error(JSON.stringify({ status: 'failed', detail: error instanceof Error ? error.message : 'RL_DEMO_CYCLE_ERROR' }));
    process.exitCode = 1;
  });

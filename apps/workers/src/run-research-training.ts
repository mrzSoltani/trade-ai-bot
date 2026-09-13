import { loadProjectEnvironment } from '@forex-ai/utils';
import { runResearchTraining } from './research-training';

loadProjectEnvironment();

// This explicit command intentionally bypasses only the automatic schedule
// switch. MODEL_TRAINING_ENABLED and every model quality gate remain active.
runResearchTraining(true)
  .then((results) => {
    console.info(JSON.stringify(results));
    process.exitCode = results.some((result) => result.status === 'failed') ? 1 : 0;
  })
  .catch((error: unknown) => {
    console.error(JSON.stringify([{ component: 'technical_model', status: 'failed', detail: error instanceof Error ? error.message : 'MODEL_TRAINING_ERROR' }]));
    process.exitCode = 1;
  });

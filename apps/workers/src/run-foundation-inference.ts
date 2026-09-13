import { loadProjectEnvironment } from '@forex-ai/utils';
import { runFoundationInference } from './foundation-inference';

loadProjectEnvironment();
// Explicit CLI runs a single shadow cycle even when only the scheduler switch
// is off. The service-level enabled switch and the no-execution boundary stay
// enforced inside runFoundationInference and the recorded metadata.
process.env.FOUNDATION_MODEL_AUTO_RUN = 'true';

runFoundationInference()
  .then((results) => {
    console.info(JSON.stringify({ component: 'foundation_shadow', status: 'completed', results }));
    process.exitCode = results.some((result) => result.status === 'failed') ? 1 : 0;
  })
  .catch((error: unknown) => {
    console.error(JSON.stringify({ component: 'foundation_shadow', status: 'failed', detail: error instanceof Error ? error.message : 'FOUNDATION_INFERENCE_ERROR' }));
    process.exitCode = 1;
  });

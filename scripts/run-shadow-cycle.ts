import { loadProjectEnvironment } from '@forex-ai/utils';
import { runFoundationInference } from '../apps/workers/src/foundation-inference';
import { runModelInference } from '../apps/workers/src/model-inference';

loadProjectEnvironment();

async function main(): Promise<void> {
  const modelVersion = process.argv[2];
  const supervised = await runModelInference(modelVersion);
  process.env.FOUNDATION_MODEL_AUTO_RUN = 'true';
  const foundation = await runFoundationInference();
  console.info(JSON.stringify({ event: 'shadow_cycle_completed', supervised, foundation }));
}

void main().catch((error: unknown) => {
  console.error(JSON.stringify({ event: 'shadow_cycle_failed', error: error instanceof Error ? error.message : 'UNKNOWN_ERROR' }));
  process.exit(1);
});

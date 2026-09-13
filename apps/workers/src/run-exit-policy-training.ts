import { loadProjectEnvironment } from '@forex-ai/utils';
import { runExitPolicyTraining } from './exit-policy-training';

loadProjectEnvironment();

async function main(): Promise<void> {
  const result = await runExitPolicyTraining(true);
  console.log(JSON.stringify({
    ...result,
    preflightDatasetReady: result.status !== 'skipped',
    qualityGatesBypassed: false
  }, null, 2));
  if (result.status === 'failed') process.exitCode = 1;
}

void main().catch((error) => {
  console.error(JSON.stringify({
    status: 'failed',
    detail: error instanceof Error ? error.message : String(error),
    researchOnly: true,
    executionAllowed: false,
    qualityGatesBypassed: false
  }));
  process.exitCode = 1;
});

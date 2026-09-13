import { loadProjectEnvironment } from '@forex-ai/utils';
import { runFoundationHistoricalEvaluation } from './foundation-historical-evaluation';

loadProjectEnvironment();

void runFoundationHistoricalEvaluation()
  .then((snapshot) => {
    console.info(JSON.stringify({
      component: 'foundation_historical_evaluation',
      status: snapshot.status,
      coverage: snapshot.coverage,
      providers: snapshot.providers,
      executionAllowed: false,
      promotionEvidence: false
    }, null, 2));
    process.exitCode = snapshot.status === 'blocked' ? 2 : 0;
  })
  .catch((error: unknown) => {
    console.error(JSON.stringify({
      component: 'foundation_historical_evaluation',
      status: 'failed',
      detail: error instanceof Error
        ? error.message
        : 'FOUNDATION_HISTORICAL_EVALUATION_FAILED'
    }));
    process.exitCode = 1;
  });

import { loadProjectEnvironment } from '@forex-ai/utils';
import { runSpecialistShadow } from './specialist-shadow';

loadProjectEnvironment();

runSpecialistShadow()
  .then((result) => {
    console.info(JSON.stringify({ component: 'specialist_shadow', status: 'completed', result }));
    process.exit(0);
  })
  .catch((error) => {
    console.error(JSON.stringify({
      component: 'specialist_shadow',
      status: 'failed',
      detail: error instanceof Error ? error.message : 'SPECIALIST_SHADOW_FAILED'
    }));
    process.exit(1);
  });


import { loadProjectEnvironment } from '@forex-ai/utils';
import { runMarketGapRepair } from './market-data-gap-repair';

loadProjectEnvironment();

async function main(): Promise<void> {
  const snapshot = await runMarketGapRepair();
  console.info(JSON.stringify({
    source: 'MARKET_DATA_RECENT_GAP_REPAIR',
    schemaVersion: snapshot.schemaVersion,
    status: snapshot.status,
    startedAt: snapshot.startedAt,
    completedAt: snapshot.completedAt ?? null,
    barsPerStream: snapshot.barsPerStream,
    summary: snapshot.summary,
    error: snapshot.error ?? null
  }, null, 2));
  process.exitCode = snapshot.status === 'completed' ? 0 : 1;
}

void main().catch((error: unknown) => {
  console.error(JSON.stringify({
    source: 'MARKET_DATA_RECENT_GAP_REPAIR',
    error: error instanceof Error
      ? error.message
      : 'MARKET_DATA_RECENT_GAP_REPAIR_FAILED'
  }));
  process.exitCode = 1;
});

import { loadProjectEnvironment } from '@forex-ai/utils';
import {
  marketDataDeepBackfillMaxPagesPerCycle,
  runMarketDataDeepBackfillSlice
} from './market-data-deep-backfill';

loadProjectEnvironment();

async function main(): Promise<void> {
  try {
    const result = await runMarketDataDeepBackfillSlice({
      maxPages: marketDataDeepBackfillMaxPagesPerCycle()
    });
    console.info(JSON.stringify({
      source: 'MT5_MARKET_DATA_DEEP_BACKFILL',
      executionAuthority: false,
      ...result
    }, null, 2));
    process.exitCode = result.snapshot?.status === 'failed' ? 1 : 0;
  } catch (error: unknown) {
    console.error(JSON.stringify({
      source: 'MT5_MARKET_DATA_DEEP_BACKFILL',
      executionAuthority: false,
      error: error instanceof Error
        ? error.message
        : 'MARKET_DATA_DEEP_BACKFILL_ERROR'
    }));
    process.exitCode = 1;
  }
}

void main();

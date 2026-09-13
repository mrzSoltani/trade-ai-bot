import { loadProjectEnvironment } from '@forex-ai/utils';
import { runFastOpportunityCensus } from './fast-opportunity-census';

loadProjectEnvironment();

async function main(): Promise<void> {
  const forceNew = process.argv.slice(2).includes('--force-new');
  let lastReportedPages = -1;
  const result = await runFastOpportunityCensus({
    // No page cap: this command is the explicit full/backfill runner. The
    // crawler remains sequential and checkpoints after every bounded page.
    maxPages: undefined,
    forceNew,
    onCheckpoint: (snapshot) => {
      if (
        snapshot.coverage.pages === lastReportedPages
        || (
          snapshot.coverage.pages % 10 !== 0
          && snapshot.status !== 'complete'
          && !snapshot.lastError
        )
      ) return;
      lastReportedPages = snapshot.coverage.pages;
      console.info(JSON.stringify({
        source: 'FAST_OPPORTUNITY_CENSUS',
        status: snapshot.status,
        asOf: snapshot.asOf,
        pages: snapshot.coverage.pages,
        scannedCandidates: snapshot.coverage.scannedCandidates,
        acceptedRows: snapshot.coverage.acceptedRows,
        completedSymbols: snapshot.progress.completedSymbols,
        totalSymbols: snapshot.progress.totalSymbols,
        lastError: snapshot.lastError
      }));
    }
  });
  console.info(JSON.stringify({
    source: 'FAST_OPPORTUNITY_CENSUS',
    outcome: result.outcome,
    pagesProcessed: result.pagesProcessed,
    snapshotPath: result.snapshotPath,
    status: result.snapshot?.status ?? null,
    asOf: result.snapshot?.asOf ?? null,
    coverage: result.snapshot?.coverage ?? null
  }, null, 2));
  if (result.outcome === 'locked') process.exitCode = 2;
}

void main().catch((error: unknown) => {
  console.error(JSON.stringify({
    source: 'FAST_OPPORTUNITY_CENSUS',
    error: error instanceof Error ? error.message : 'FAST_OPPORTUNITY_CENSUS_FAILED'
  }));
  process.exitCode = 1;
});

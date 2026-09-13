import test from 'node:test';
import assert from 'node:assert/strict';
import { collectApprovedWebSources } from '../src/web-scraper';

test('disabled web scraper performs no network collection', async () => {
  const previous = process.env.WEB_SCRAPING_ENABLED;
  process.env.WEB_SCRAPING_ENABLED = 'false';
  try { assert.deepEqual(await collectApprovedWebSources(), []); }
  finally { if (previous === undefined) delete process.env.WEB_SCRAPING_ENABLED; else process.env.WEB_SCRAPING_ENABLED = previous; }
});

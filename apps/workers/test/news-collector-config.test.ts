import assert from 'node:assert/strict';
import test from 'node:test';
import { newsAnalysisEnabled } from '../src/news-collector';

test('local news analysis remains enabled without an external AI key', () => {
  assert.equal(newsAnalysisEnabled({
    AI_NEWS_ANALYSIS_ENABLED: 'true'
  } as NodeJS.ProcessEnv), true);
  assert.equal(newsAnalysisEnabled({
    AI_NEWS_ANALYSIS_ENABLED: 'false',
    ARVAN_AI_BASE_URL: 'https://example.invalid',
    ARVAN_AI_API_KEY: 'unused'
  } as NodeJS.ProcessEnv), false);
});

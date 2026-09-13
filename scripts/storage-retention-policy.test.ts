import assert from 'node:assert/strict';
import test from 'node:test';
import path from 'node:path';

import {
  artifactFamily,
  isPathInside,
  selectArtifactRetention,
  type RetentionArtifact
} from './storage-retention-policy';

const now = new Date('2026-07-31T12:00:00.000Z');
const artifact = (
  id: string,
  status: string,
  ageDays: number,
  modelType = 'unified_market_5m'
): RetentionArtifact => ({
  id,
  artifactPath: `C:\\models\\${id}.joblib`,
  modelType,
  status,
  modelVersion: id,
  createdAt: new Date(now.getTime() - ageDays * 86_400_000),
  sizeBytes: 100,
  registered: true
});

test('retention keeps pinned statuses, recent files and newest fallback candidates', () => {
  const selection = selectArtifactRetention([
    artifact('approved-old', 'approved', 100),
    artifact('rejected-newest', 'rejected', 20),
    artifact('rejected-second', 'rejected', 21),
    artifact('rejected-old', 'rejected', 22),
    artifact('rejected-recent', 'rejected', 2)
  ], {
    minimumAgeDays: 7,
    keepPerModelStatus: 3,
    protectedModelVersions: new Set()
  }, now);

  assert.deepEqual(
    selection.prune.map((item) => item.id),
    ['rejected-old']
  );
  assert.equal(selection.keep.some((item) => item.id === 'approved-old'), true);
  assert.equal(selection.keep.some((item) => item.id === 'rejected-recent'), true);
});

test('trade-referenced model version is never pruned', () => {
  const selection = selectArtifactRetention([
    artifact('newest', 'rejected', 20),
    artifact('trade-model', 'rejected', 50)
  ], {
    minimumAgeDays: 7,
    keepPerModelStatus: 1,
    protectedModelVersions: new Set(['trade-model'])
  }, now);
  assert.equal(selection.prune.length, 0);
});

test('algorithms have independent fallback retention and bundle pins all heads', () => {
  const lightgbm = artifact('lgbm-old', 'rejected', 40);
  lightgbm.algorithm = 'lightgbm';
  const tabm = artifact('tabm-old', 'rejected', 40);
  tabm.algorithm = 'tabm';
  const bundleHead = artifact('bundle-head', 'rejected', 60);
  bundleHead.algorithm = 'lightgbm';
  bundleHead.bundleId = 'bundle-used-by-trade';
  const selection = selectArtifactRetention([
    artifact('lgbm-new', 'rejected', 20),
    lightgbm,
    tabm,
    bundleHead
  ].map((item) => ({
    ...item,
    algorithm: item.algorithm ?? 'lightgbm'
  })), {
    minimumAgeDays: 7,
    keepPerModelStatus: 1,
    protectedModelVersions: new Set(['bundle-used-by-trade'])
  }, now);

  assert.equal(selection.keep.some((item) => item.id === 'tabm-old'), true);
  assert.equal(selection.keep.some((item) => item.id === 'bundle-head'), true);
  assert.equal(selection.prune.some((item) => item.id === 'lgbm-old'), true);
});

test('artifact family parser and root containment reject ambiguous paths', () => {
  assert.equal(
    artifactFamily('unified_market_5m-20260731T032600839419Z-04d8da99.joblib'),
    'unified_market_5m'
  );
  assert.equal(artifactFamily('checkpoint.joblib'), null);
  assert.equal(isPathInside(path.join('C:\\models', 'a.joblib'), 'C:\\models'), true);
  assert.equal(isPathInside(path.join('C:\\outside', 'a.joblib'), 'C:\\models'), false);
});

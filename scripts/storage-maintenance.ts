import { createReadStream, createWriteStream } from 'node:fs';
import { promises as fs } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { pipeline } from 'node:stream/promises';
import { createGzip } from 'node:zlib';

import { MongoClient, type Collection, type Db, type Document } from 'mongodb';

import {
  artifactFamily,
  isPathInside,
  selectArtifactRetention,
  type RetentionArtifact
} from './storage-retention-policy';

type ArtifactReference = {
  collection: 'modelversions' | 'trainingruns' | 'rlpolicies';
  id: unknown;
  originalPath: string;
};

type ArtifactEntry = RetentionArtifact & {
  references: ArtifactReference[];
};

type MaintenanceSummary = {
  mode: 'report' | 'apply';
  skippedBecauseNotDue: boolean;
  generatedAt: string;
  policy: Record<string, number>;
  artifacts: {
    registeredFiles: number;
    orphanFiles: number;
    protectedFiles: number;
    pruneCandidates: number;
    processedFiles: number;
    missingRegisteredFiles: number;
    reclaimedMiB: number;
    candidateMiB: number;
  };
  logs: {
    sourceFiles: number;
    compressionCandidates: number;
    processedFiles: number;
    archivePruneCandidates: number;
    reclaimedMiB: number;
    candidateMiB: number;
  };
  database: {
    available: boolean;
    dataMiB: number | null;
    storageMiB: number | null;
    indexMiB: number | null;
    quarantineCollections: Array<{ name: string; count: number; storageMiB: number }>;
    note: string;
  };
  warnings: string[];
};

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const envPath = path.join(root, '.env');
const apply = process.argv.includes('--apply');
const ifDue = process.argv.includes('--if-due');

function integer(name: string, fallback: number, minimum: number, maximum: number): number {
  const value = Number.parseInt(process.env[name] ?? '', 10);
  return Number.isFinite(value) ? Math.max(minimum, Math.min(maximum, value)) : fallback;
}

function stripQuotes(value: string): string {
  const trimmed = value.trim();
  if (
    trimmed.length >= 2
    && ((trimmed.startsWith('"') && trimmed.endsWith('"'))
      || (trimmed.startsWith("'") && trimmed.endsWith("'")))
  ) return trimmed.slice(1, -1);
  return trimmed;
}

async function loadEnv(): Promise<void> {
  const contents = await fs.readFile(envPath, 'utf8').catch(() => '');
  for (const rawLine of contents.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const separator = line.indexOf('=');
    if (separator <= 0) continue;
    const key = line.slice(0, separator).trim();
    if (!/^[A-Z_][A-Z0-9_]*$/i.test(key) || process.env[key] !== undefined) continue;
    process.env[key] = stripQuotes(line.slice(separator + 1));
  }
}

function resolveFromRoot(value: string): string {
  return path.isAbsolute(value) ? path.resolve(value) : path.resolve(root, value);
}

function keyForPath(value: string): string {
  return path.resolve(value).toLowerCase();
}

function date(value: unknown, fallback: Date): Date {
  const parsed = value instanceof Date ? value : new Date(String(value ?? ''));
  return Number.isFinite(parsed.getTime()) ? parsed : fallback;
}

function asString(value: unknown): string {
  return typeof value === 'string' ? value.trim() : '';
}

function collectStrings(value: unknown, target: Set<string>, depth = 0): void {
  if (depth > 6 || value === null || value === undefined) return;
  if (typeof value === 'string') {
    if (value.length <= 240) target.add(value);
    return;
  }
  if (Array.isArray(value)) {
    for (const item of value) collectStrings(item, target, depth + 1);
    return;
  }
  if (typeof value === 'object') {
    for (const item of Object.values(value as Record<string, unknown>)) {
      collectStrings(item, target, depth + 1);
    }
  }
}

async function walkFiles(directory: string): Promise<string[]> {
  const output: string[] = [];
  const pending = [directory];
  while (pending.length) {
    const current = pending.pop()!;
    const entries = await fs.readdir(current, { withFileTypes: true }).catch(() => []);
    for (const entry of entries) {
      const fullPath = path.join(current, entry.name);
      if (entry.isDirectory()) pending.push(fullPath);
      else if (entry.isFile()) output.push(fullPath);
    }
  }
  return output;
}

async function protectedModelVersions(db: Db): Promise<Set<string>> {
  const protectedVersions = new Set<string>();
  const cutoff = new Date(Date.now() - 30 * 24 * 60 * 60 * 1_000);
  const queries: Array<Promise<Document[]>> = [
    db.collection('positions').find(
      { status: 'open' },
      { projection: { _id: 0, modelVersions: 1, auditLineage: 1 } }
    ).toArray(),
    db.collection('trades').find(
      { closedAt: { $gte: cutoff } },
      { projection: { _id: 0, modelVersions: 1, auditLineage: 1 } }
    ).toArray(),
    db.collection('orders').find(
      { createdAt: { $gte: cutoff } },
      { projection: { _id: 0, modelVersion: 1, auditLineage: 1 } }
    ).toArray(),
    db.collection('systemsettings').find(
      { key: /model|bundle|champion|candidate/i },
      { projection: { _id: 0, value: 1 } }
    ).toArray()
  ];
  for (const records of await Promise.all(queries)) {
    for (const record of records) collectStrings(record, protectedVersions);
  }
  const checkpointRoot = path.join(root, 'storage', 'training-checkpoints');
  const checkpointFiles = await fs.readdir(checkpointRoot).catch(() => []);
  for (const name of checkpointFiles) {
    if (!name.toLowerCase().endsWith('.json')) continue;
    const payload = JSON.parse(
      await fs.readFile(path.join(checkpointRoot, name), 'utf8').catch(() => '{}')
    ) as unknown;
    collectStrings(payload, protectedVersions);
  }
  return protectedVersions;
}

async function registeredArtifacts(
  db: Db,
  modelRoot: string,
  warnings: string[]
): Promise<{ entries: ArtifactEntry[]; referencedPaths: Set<string>; missing: ArtifactReference[] }> {
  const specs: Array<{
    collection: ArtifactReference['collection'];
    versionField: string;
    typeField: string;
    createdField: string;
  }> = [
    { collection: 'modelversions', versionField: 'modelVersion', typeField: 'modelType', createdField: 'createdAt' },
    { collection: 'trainingruns', versionField: 'modelVersion', typeField: 'modelType', createdField: 'finishedAt' },
    { collection: 'rlpolicies', versionField: 'policyVersion', typeField: 'algorithm', createdField: 'createdAt' }
  ];
  const byPath = new Map<string, ArtifactEntry>();
  const referencedPaths = new Set<string>();
  const missing: ArtifactReference[] = [];

  for (const spec of specs) {
    const records = await db.collection(spec.collection).find(
      { artifactPath: { $type: 'string' } },
      {
        projection: {
          artifactPath: 1,
          status: 1,
          algorithm: 1,
          bundleId: 1,
          [spec.versionField]: 1,
          [spec.typeField]: 1,
          [spec.createdField]: 1,
          updatedAt: 1
        }
      }
    ).toArray();
    for (const record of records) {
      const originalPath = asString(record.artifactPath);
      if (!originalPath) continue;
      const artifactPath = resolveFromRoot(originalPath);
      if (!isPathInside(artifactPath, modelRoot)) {
        warnings.push(`REGISTERED_ARTIFACT_OUTSIDE_ROOT:${spec.collection}`);
        continue;
      }
      const normalized = keyForPath(artifactPath);
      referencedPaths.add(normalized);
      const reference: ArtifactReference = {
        collection: spec.collection,
        id: record._id,
        originalPath
      };
      const stats = await fs.stat(artifactPath).catch(() => null);
      if (!stats?.isFile()) {
        missing.push(reference);
        continue;
      }
      const existing = byPath.get(normalized);
      if (existing) {
        existing.references.push(reference);
        continue;
      }
      const modelType = asString(record[spec.typeField]) || artifactFamily(path.basename(artifactPath)) || 'unknown';
      const modelVersion = asString(record[spec.versionField]);
      byPath.set(normalized, {
        id: normalized,
        artifactPath,
        modelType: spec.collection === 'rlpolicies' ? `rl:${modelType}` : modelType,
        algorithm: asString(record.algorithm) || (spec.collection === 'rlpolicies' ? modelType : 'unknown'),
        bundleId: asString(record.bundleId) || undefined,
        status: asString(record.status) || 'unknown',
        modelVersion: modelVersion || undefined,
        createdAt: date(record[spec.createdField] ?? record.updatedAt, stats.mtime),
        sizeBytes: stats.size,
        registered: true,
        references: [reference]
      });
    }
  }
  return { entries: [...byPath.values()], referencedPaths, missing };
}

async function orphanArtifacts(modelRoot: string, referencedPaths: Set<string>): Promise<ArtifactEntry[]> {
  const files = await walkFiles(modelRoot);
  const output: ArtifactEntry[] = [];
  for (const artifactPath of files) {
    if (!/\.(?:joblib|zip)$/i.test(artifactPath)) continue;
    if (artifactPath.toLowerCase().includes(`${path.sep}huggingface${path.sep}`)) continue;
    const normalized = keyForPath(artifactPath);
    if (referencedPaths.has(normalized)) continue;
    const family = artifactFamily(path.basename(artifactPath));
    if (!family) continue;
    const stats = await fs.stat(artifactPath).catch(() => null);
    if (!stats?.isFile()) continue;
    output.push({
      id: normalized,
      artifactPath,
      modelType: `orphan:${family}`,
      algorithm: 'orphan',
      status: 'orphan',
      createdAt: stats.mtime,
      sizeBytes: stats.size,
      registered: false,
      references: []
    });
  }
  return output;
}

async function markReferencesPruned(db: Db, references: ArtifactReference[], reason: string): Promise<void> {
  const byCollection = new Map<ArtifactReference['collection'], ArtifactReference[]>();
  for (const reference of references) {
    const group = byCollection.get(reference.collection) ?? [];
    group.push(reference);
    byCollection.set(reference.collection, group);
  }
  for (const [name, group] of byCollection) {
    const collection = db.collection(name) as Collection<Document>;
    await collection.updateMany(
      { _id: { $in: group.map((item) => item.id) } },
      {
        $unset: { artifactPath: '' },
        $set: {
          artifactRetained: false,
          artifactPrunedAt: new Date(),
          artifactPruneReason: reason
        }
      }
    );
  }
}

async function deleteArtifact(entry: ArtifactEntry): Promise<number> {
  let reclaimed = 0;
  for (const candidate of [entry.artifactPath, `${entry.artifactPath}.sha256`]) {
    const stats = await fs.stat(candidate).catch(() => null);
    if (!stats?.isFile()) continue;
    await fs.unlink(candidate);
    reclaimed += stats.size;
  }
  return reclaimed;
}

function logGroup(fileName: string): string | null {
  const match = fileName.match(/^(.+)-\d{8}-\d{6}\.(out|err)\.log(?:\.gz)?$/i);
  return match ? `${match[1]}:${match[2].toLowerCase()}` : null;
}

async function gzipLog(source: string): Promise<number> {
  const sourceStats = await fs.stat(source);
  const destination = `${source}.gz`;
  const temporary = `${destination}.tmp`;
  const existing = await fs.stat(destination).catch(() => null);
  if (!existing?.isFile() || existing.size === 0) {
    await fs.unlink(temporary).catch(() => undefined);
    await pipeline(
      createReadStream(source),
      createGzip({ level: 6 }),
      createWriteStream(temporary, { flags: 'wx' })
    );
    await fs.rename(temporary, destination);
  }
  const compressedStats = await fs.stat(destination);
  await fs.unlink(source);
  return Math.max(0, sourceStats.size - compressedStats.size);
}

async function maintainLogs(
  logRoot: string,
  now: Date,
  compressionAgeHours: number,
  archiveRetentionDays: number,
  maxFiles: number,
  shouldApply: boolean
): Promise<MaintenanceSummary['logs']> {
  const paths = await fs.readdir(logRoot).catch(() => []);
  const sources: Array<{ path: string; group: string; mtime: Date; size: number }> = [];
  const archives: Array<{ path: string; group: string; mtime: Date; size: number }> = [];
  for (const name of paths) {
    const group = logGroup(name);
    if (!group) continue;
    const fullPath = path.join(logRoot, name);
    const stats = await fs.stat(fullPath).catch(() => null);
    if (!stats?.isFile()) continue;
    const row = { path: fullPath, group, mtime: stats.mtime, size: stats.size };
    if (name.toLowerCase().endsWith('.gz')) archives.push(row);
    else sources.push(row);
  }
  const newest = new Set<string>();
  for (const row of [...sources].sort((a, b) => b.mtime.getTime() - a.mtime.getTime())) {
    if (!newest.has(row.group)) newest.add(row.group);
    else continue;
    row.group = `${row.group}:protected-newest`;
  }
  const compressionAgeMs = compressionAgeHours * 60 * 60 * 1_000;
  const compressionCandidates = sources.filter((row) => (
    !row.group.endsWith(':protected-newest')
    && now.getTime() - row.mtime.getTime() >= compressionAgeMs
  )).sort((a, b) => b.size - a.size);
  const archiveRetentionMs = archiveRetentionDays * 24 * 60 * 60 * 1_000;
  const archiveCandidates = archives.filter((row) => (
    now.getTime() - row.mtime.getTime() >= archiveRetentionMs
  )).sort((a, b) => a.mtime.getTime() - b.mtime.getTime());
  let reclaimed = 0;
  let processed = 0;
  if (shouldApply) {
    for (const row of compressionCandidates.slice(0, maxFiles)) {
      if (row.size === 0) {
        await fs.unlink(row.path);
      } else {
        reclaimed += await gzipLog(row.path);
      }
      processed += 1;
    }
    for (const row of archiveCandidates.slice(0, Math.max(0, maxFiles - processed))) {
      await fs.unlink(row.path);
      reclaimed += row.size;
      processed += 1;
    }
  }
  return {
    sourceFiles: sources.length,
    compressionCandidates: compressionCandidates.length,
    processedFiles: processed,
    archivePruneCandidates: archiveCandidates.length,
    reclaimedMiB: Number((reclaimed / 1_048_576).toFixed(2)),
    candidateMiB: Number((compressionCandidates.reduce((sum, row) => sum + row.size, 0) / 1_048_576).toFixed(2))
  };
}

async function databaseFootprint(db: Db): Promise<MaintenanceSummary['database']> {
  const stats = await db.command({ dbStats: 1, scale: 1_048_576 });
  const names = (await db.listCollections({}, { nameOnly: true }).toArray())
    .map((item) => item.name)
    .filter((name) => name.startsWith('quarantine_'));
  const quarantineCollections: Array<{ name: string; count: number; storageMiB: number }> = [];
  for (const name of names) {
    const result = await db.command({ collStats: name, scale: 1_048_576 }).catch(() => null);
    if (!result) continue;
    quarantineCollections.push({
      name,
      count: Number(result.count ?? 0),
      storageMiB: Number(Number(result.storageSize ?? 0).toFixed(2))
    });
  }
  quarantineCollections.sort((a, b) => b.storageMiB - a.storageMiB);
  return {
    available: true,
    dataMiB: Number(Number(stats.dataSize ?? 0).toFixed(2)),
    storageMiB: Number(Number(stats.storageSize ?? 0).toFixed(2)),
    indexMiB: Number(Number(stats.indexSize ?? 0).toFixed(2)),
    quarantineCollections,
    note: 'Core candles, ticks, news, decisions and feedback are retained for causal retraining and audit. Quarantine collections are report-only and never auto-dropped.'
  };
}

async function main(): Promise<void> {
  await loadEnv();
  const now = new Date();
  const artifactMinimumAgeDays = integer('STORAGE_MODEL_MINIMUM_AGE_DAYS', 7, 1, 365);
  const artifactKeepPerGroup = integer('STORAGE_MODEL_KEEP_PER_STATUS', 8, 1, 100);
  const maxFiles = integer('STORAGE_MAINTENANCE_MAX_FILES_PER_RUN', 80, 1, 2_000);
  const compressionAgeHours = integer('STORAGE_LOG_COMPRESSION_AGE_HOURS', 24, 1, 720);
  const archiveRetentionDays = integer('STORAGE_LOG_ARCHIVE_RETENTION_DAYS', 14, 1, 365);
  const intervalHours = integer('STORAGE_MAINTENANCE_INTERVAL_HOURS', 24, 1, 168);
  const modelRoot = resolveFromRoot(process.env.MODEL_ARTIFACTS_DIR ?? './storage/models');
  const logRoot = resolveFromRoot(process.env.LOGS_DIR ?? './storage/logs');
  const runtimeRoot = path.join(root, 'storage', 'runtime');
  const stampPath = path.join(runtimeRoot, 'storage-maintenance.last.json');
  await fs.mkdir(modelRoot, { recursive: true });
  await fs.mkdir(logRoot, { recursive: true });
  await fs.mkdir(runtimeRoot, { recursive: true });

  if (apply && ifDue) {
    const stamp = JSON.parse(await fs.readFile(stampPath, 'utf8').catch(() => '{}')) as { completedAt?: string };
    const completedAt = new Date(String(stamp.completedAt ?? '')).getTime();
    if (Number.isFinite(completedAt) && now.getTime() - completedAt < intervalHours * 3_600_000) {
      const skipped: MaintenanceSummary = {
        mode: 'apply', skippedBecauseNotDue: true, generatedAt: now.toISOString(),
        policy: { artifactMinimumAgeDays, artifactKeepPerGroup, compressionAgeHours, archiveRetentionDays, maxFiles, intervalHours },
        artifacts: { registeredFiles: 0, orphanFiles: 0, protectedFiles: 0, pruneCandidates: 0, processedFiles: 0, missingRegisteredFiles: 0, reclaimedMiB: 0, candidateMiB: 0 },
        logs: { sourceFiles: 0, compressionCandidates: 0, processedFiles: 0, archivePruneCandidates: 0, reclaimedMiB: 0, candidateMiB: 0 },
        database: { available: false, dataMiB: null, storageMiB: null, indexMiB: null, quarantineCollections: [], note: 'Skipped because the maintenance interval has not elapsed.' },
        warnings: []
      };
      console.info(JSON.stringify(skipped));
      return;
    }
  }

  const warnings: string[] = [];
  const uri = process.env.MONGO_URI ?? 'mongodb://localhost:27017';
  const dbName = process.env.MONGO_DB_NAME ?? 'forex_ai_trader';
  const client = new MongoClient(uri, { serverSelectionTimeoutMS: 5_000 });
  let db: Db | null = null;
  let database: MaintenanceSummary['database'] = {
    available: false,
    dataMiB: null,
    storageMiB: null,
    indexMiB: null,
    quarantineCollections: [],
    note: 'MongoDB was unavailable; model artifact pruning was disabled to avoid deleting a referenced model.'
  };
  let artifactSummary: MaintenanceSummary['artifacts'] = {
    registeredFiles: 0,
    orphanFiles: 0,
    protectedFiles: 0,
    pruneCandidates: 0,
    processedFiles: 0,
    missingRegisteredFiles: 0,
    reclaimedMiB: 0,
    candidateMiB: 0
  };

  try {
    await client.connect();
    db = client.db(dbName);
    database = await databaseFootprint(db);
    const protectedVersions = await protectedModelVersions(db);
    const registered = await registeredArtifacts(db, modelRoot, warnings);
    const orphans = await orphanArtifacts(modelRoot, registered.referencedPaths);
    const entries = [...registered.entries, ...orphans];
    const selection = selectArtifactRetention(entries, {
      minimumAgeDays: artifactMinimumAgeDays,
      keepPerModelStatus: artifactKeepPerGroup,
      protectedModelVersions: protectedVersions
    }, now);
    const candidates = selection.prune.sort((a, b) => b.sizeBytes - a.sizeBytes) as ArtifactEntry[];
    let reclaimed = 0;
    let processed = 0;
    if (apply) {
      for (const reference of registered.missing) {
        await markReferencesPruned(db, [reference], 'artifact_missing_before_retention');
      }
      for (const entry of candidates.slice(0, maxFiles)) {
        reclaimed += await deleteArtifact(entry);
        if (entry.references.length) {
          await markReferencesPruned(db, entry.references, 'bounded_storage_retention');
        }
        processed += 1;
      }
    }
    artifactSummary = {
      registeredFiles: registered.entries.length,
      orphanFiles: orphans.length,
      protectedFiles: selection.keep.length,
      pruneCandidates: candidates.length,
      processedFiles: processed,
      missingRegisteredFiles: registered.missing.length,
      reclaimedMiB: Number((reclaimed / 1_048_576).toFixed(2)),
      candidateMiB: Number((candidates.reduce((sum, item) => sum + item.sizeBytes, 0) / 1_048_576).toFixed(2))
    };
  } catch (error) {
    warnings.push(`MONGO_OR_ARTIFACT_AUDIT_FAILED:${error instanceof Error ? error.message : 'UNKNOWN'}`);
  } finally {
    await client.close().catch(() => undefined);
  }

  const logs = await maintainLogs(
    logRoot,
    now,
    compressionAgeHours,
    archiveRetentionDays,
    maxFiles,
    apply
  );
  const summary: MaintenanceSummary = {
    mode: apply ? 'apply' : 'report',
    skippedBecauseNotDue: false,
    generatedAt: now.toISOString(),
    policy: { artifactMinimumAgeDays, artifactKeepPerGroup, compressionAgeHours, archiveRetentionDays, maxFiles, intervalHours },
    artifacts: artifactSummary,
    logs,
    database,
    warnings
  };
  if (apply) {
    await fs.writeFile(stampPath, `${JSON.stringify({ completedAt: new Date().toISOString(), summary }, null, 2)}\n`, 'utf8');
  }
  console.info(JSON.stringify(summary, null, process.stdout.isTTY ? 2 : 0));
}

main().catch((error) => {
  console.error(JSON.stringify({
    service: 'storage-maintenance',
    status: 'failed',
    error: error instanceof Error ? error.message : 'UNKNOWN_ERROR'
  }));
  process.exitCode = 1;
});

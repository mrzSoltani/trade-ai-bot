import path from 'node:path';

export type RetentionArtifact = {
  id: string;
  artifactPath: string;
  modelType: string;
  algorithm?: string;
  bundleId?: string;
  status: string;
  modelVersion?: string;
  createdAt: Date;
  sizeBytes: number;
  registered: boolean;
};

export type RetentionPolicy = {
  minimumAgeDays: number;
  keepPerModelStatus: number;
  protectedModelVersions: ReadonlySet<string>;
};

export type RetentionSelection = {
  keep: RetentionArtifact[];
  prune: RetentionArtifact[];
};

const permanentlyProtectedStatuses = new Set([
  'approved',
  'champion',
  'production',
  'deployed',
  'candidate',
  'validated',
  'backtested',
  'shadow_testing',
  'shadow',
  'paper',
  'approved_for_research'
]);

export function isPathInside(candidate: string, parent: string): boolean {
  const relative = path.relative(path.resolve(parent), path.resolve(candidate));
  return relative === '' || (
    relative !== '..'
    && !relative.startsWith(`..${path.sep}`)
    && !path.isAbsolute(relative)
  );
}

export function artifactFamily(fileName: string): string | null {
  const base = fileName.replace(/\.(?:joblib|zip)$/i, '');
  const match = base.match(/^(.+?)-\d{8}T\d{6,}Z?-[a-f0-9]{8}$/i);
  return match?.[1] ?? null;
}

export function selectArtifactRetention(
  artifacts: RetentionArtifact[],
  policy: RetentionPolicy,
  now = new Date()
): RetentionSelection {
  const keep = new Map<string, RetentionArtifact>();
  const prune = new Map<string, RetentionArtifact>();
  const minimumAgeMs = Math.max(1, policy.minimumAgeDays) * 24 * 60 * 60 * 1_000;
  const keepCount = Math.max(1, policy.keepPerModelStatus);
  const groups = new Map<string, RetentionArtifact[]>();

  for (const artifact of artifacts) {
    const key = [
      artifact.modelType,
      artifact.algorithm || 'unknown_algorithm',
      artifact.status || 'unknown_status'
    ].join('\u0000');
    const group = groups.get(key) ?? [];
    group.push(artifact);
    groups.set(key, group);
  }

  for (const group of groups.values()) {
    group.sort((left, right) => right.createdAt.getTime() - left.createdAt.getTime());
    group.forEach((artifact, index) => {
      const protectedByStatus = permanentlyProtectedStatuses.has(artifact.status);
      const protectedByVersion = Boolean(
        (artifact.modelVersion
          && policy.protectedModelVersions.has(artifact.modelVersion))
        || (artifact.bundleId
          && policy.protectedModelVersions.has(artifact.bundleId))
      );
      const recent = now.getTime() - artifact.createdAt.getTime() < minimumAgeMs;
      if (protectedByStatus || protectedByVersion || recent || index < keepCount) {
        keep.set(artifact.id, artifact);
      } else {
        prune.set(artifact.id, artifact);
      }
    });
  }

  return { keep: [...keep.values()], prune: [...prune.values()] };
}

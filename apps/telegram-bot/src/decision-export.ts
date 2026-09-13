type RecordValue = Record<string, unknown>;

export const DECISION_EXPORT_FALLBACK_SCHEMA_VERSION = 'decision-journal-report-v1';

export type LatestDecisionExport =
  | { available: true; filename: string; json: string }
  | { available: false };

const record = (value: unknown): RecordValue | null =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as RecordValue
    : null;

/** Export only the latest public decision and narrow, non-secret metadata. */
export function buildLatestDecisionExport(
  value: unknown,
  exportedAt = new Date()
): LatestDecisionExport {
  const data = record(value);
  const decisions = Array.isArray(data?.decisions) ? data.decisions : [];
  const decision = record(decisions[0]);
  if (!decision) return { available: false };

  const schemaVersion = typeof data?.schemaVersion === 'string' && data.schemaVersion.trim()
    ? data.schemaVersion.trim()
    : DECISION_EXPORT_FALLBACK_SCHEMA_VERSION;
  const generatedAt = typeof data?.generatedAt === 'string' && data.generatedAt.trim()
    ? data.generatedAt.trim()
    : null;
  const exportedAtIso = Number.isFinite(exportedAt.getTime())
    ? exportedAt.toISOString()
    : new Date(0).toISOString();

  return {
    available: true,
    filename: 'latest-model-decision.json',
    json: JSON.stringify({
      metadata: { schemaVersion, generatedAt, exportedAt: exportedAtIso },
      decision
    }, null, 2)
  };
}

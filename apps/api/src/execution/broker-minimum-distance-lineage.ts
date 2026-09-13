export const BROKER_MINIMUM_DISTANCE_LINEAGE_VERSION =
  'broker-minimum-distance-lineage-v1' as const;
export const BROKER_MINIMUM_DISTANCE_METADATA_VERSION =
  'mt5-symbol-info-runtime-v1' as const;
export const BROKER_MINIMUM_DISTANCE_PROVENANCE =
  'MetaTrader5.symbol_info.trade_stops_level_x_point' as const;

export type BrokerMinimumDistanceLineage = {
  contractVersion: typeof BROKER_MINIMUM_DISTANCE_LINEAGE_VERSION;
  brokerSymbol: string;
  stopsLevel: number;
  point: number;
  brokerMinimumDistancePrice: number;
  observedAt: string;
  metadataVersion: typeof BROKER_MINIMUM_DISTANCE_METADATA_VERSION;
  provenance: typeof BROKER_MINIMUM_DISTANCE_PROVENANCE;
};

const record = (value: unknown): Record<string, unknown> | null =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null;

const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

/** Revalidates worker telemetry at the persistence boundary. */
export function parseBrokerMinimumDistanceLineage(
  value: unknown,
  constraints: {
    notAfter?: unknown;
    brokerSymbol?: unknown;
  } = {}
): BrokerMinimumDistanceLineage | null {
  const raw = record(value);
  if (!raw) return null;
  const brokerSymbol = typeof raw.brokerSymbol === 'string'
    ? raw.brokerSymbol.trim()
    : '';
  const stopsLevel = finite(raw.stopsLevel);
  const point = finite(raw.point);
  const distance = finite(raw.brokerMinimumDistancePrice);
  const observedAt = typeof raw.observedAt === 'string' ? raw.observedAt : '';
  const observedAtMs = Date.parse(observedAt);
  if (
    raw.contractVersion !== BROKER_MINIMUM_DISTANCE_LINEAGE_VERSION
    || raw.metadataVersion !== BROKER_MINIMUM_DISTANCE_METADATA_VERSION
    || raw.provenance !== BROKER_MINIMUM_DISTANCE_PROVENANCE
    || !brokerSymbol
    || stopsLevel === null
    || !Number.isInteger(stopsLevel)
    || stopsLevel < 0
    || point === null
    || point <= 0
    || distance === null
    || distance < 0
    || !Number.isFinite(observedAtMs)
  ) return null;
  const expected = stopsLevel * point;
  const tolerance = Math.max(1e-12, Math.abs(expected) * 1e-9);
  if (Math.abs(distance - expected) > tolerance) return null;
  if (constraints.notAfter !== undefined) {
    const notAfterMs = constraints.notAfter instanceof Date
      ? constraints.notAfter.getTime()
      : typeof constraints.notAfter === 'number'
        ? constraints.notAfter
        : typeof constraints.notAfter === 'string'
          ? Date.parse(constraints.notAfter)
          : Number.NaN;
    if (!Number.isFinite(notAfterMs) || observedAtMs > notAfterMs) return null;
  }
  if (constraints.brokerSymbol !== undefined) {
    const expectedBrokerSymbol = typeof constraints.brokerSymbol === 'string'
      ? constraints.brokerSymbol.trim()
      : '';
    if (!expectedBrokerSymbol || brokerSymbol !== expectedBrokerSymbol) return null;
  }
  return {
    contractVersion: BROKER_MINIMUM_DISTANCE_LINEAGE_VERSION,
    brokerSymbol,
    stopsLevel,
    point,
    brokerMinimumDistancePrice: distance,
    observedAt: new Date(observedAtMs).toISOString(),
    metadataVersion: BROKER_MINIMUM_DISTANCE_METADATA_VERSION,
    provenance: BROKER_MINIMUM_DISTANCE_PROVENANCE
  };
}

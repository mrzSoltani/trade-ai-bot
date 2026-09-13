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

/**
 * Parses only the versioned MT5 symbol-info observation returned by
 * `/order/plan`.  Missing, malformed, or internally inconsistent metadata is
 * deliberately unavailable; callers must never infer a broker minimum from
 * the executable SL or from a later symbol snapshot.
 */
export function brokerMinimumDistanceLineageFromPlan(
  planValue: unknown
): BrokerMinimumDistanceLineage | null {
  const plan = record(planValue);
  const raw = record(plan?.broker_minimum_distance_lineage);
  if (!raw) return null;
  const contractVersion = raw.contract_version;
  const metadataVersion = raw.metadata_version;
  const provenance = raw.provenance;
  const brokerSymbol = typeof raw.broker_symbol === 'string'
    ? raw.broker_symbol.trim()
    : '';
  const stopsLevel = finite(raw.stops_level);
  const point = finite(raw.point);
  const distance = finite(raw.broker_minimum_distance_price);
  const observedAt = typeof raw.observed_at === 'string'
    ? raw.observed_at
    : '';
  const observedAtMs = Date.parse(observedAt);
  if (
    contractVersion !== BROKER_MINIMUM_DISTANCE_LINEAGE_VERSION
    || metadataVersion !== BROKER_MINIMUM_DISTANCE_METADATA_VERSION
    || provenance !== BROKER_MINIMUM_DISTANCE_PROVENANCE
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
  if (
    typeof plan?.broker_symbol === 'string'
    && plan.broker_symbol.trim()
    && plan.broker_symbol.trim() !== brokerSymbol
  ) return null;
  return {
    contractVersion,
    brokerSymbol,
    stopsLevel,
    point,
    brokerMinimumDistancePrice: distance,
    observedAt: new Date(observedAtMs).toISOString(),
    metadataVersion,
    provenance
  };
}

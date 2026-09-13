import { createHash } from 'node:crypto';
import {
  specialistStatus,
  type SpecialistShadowStatus
} from './specialist-shadow-contract';

const finite = (value: unknown): number | null => {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  return value;
};
const timestamp = (value: unknown): number | null => {
  if (typeof value !== 'string') return null;
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) ? parsed : null;
};
const sha256 = (value: string): string =>
  createHash('sha256').update(value).digest('hex');

export type PitGraphObservation = {
  symbol: string;
  timestamp: string;
  availableAt: string;
  logReturn: number;
};

export type PitGraphManifest = {
  schemaVersion: 'pit-cross-asset-graph-v1';
  decisionTimestamp: string;
  fitStart: string;
  fitEnd: string;
  nodeSymbols: string[];
  alignment: {
    commonTimestampCount: number;
    missingCells: 0;
    maximumAvailabilityLagMs: number;
  };
  graph: {
    method: 'train_only_pearson_correlation';
    minimumAbsoluteCorrelation: number;
    edges: Array<{ source: string; target: string; weight: number }>;
  };
  provenance: {
    source: 'closed_broker_m1_return';
    pointInTimeSafe: true;
    labelFieldsExcluded: true;
    synchronizedByFeatureAvailability: true;
    observationHash: string;
  };
};

/** Build a graph only from observations available before the decision clock. */
export function buildPitGraphManifest(
  input: readonly PitGraphObservation[],
  decisionTimestamp: string,
  minimumCommonTimestamps = 256
): PitGraphManifest | null {
  const decisionMs = timestamp(decisionTimestamp);
  if (decisionMs === null) return null;
  const symbols = [...new Set(input.map((row) => row.symbol.trim().toUpperCase()))]
    .filter(Boolean)
    .sort();
  if (symbols.length < 3) return null;
  const grouped = new Map<number, Map<string, PitGraphObservation>>();
  for (const row of input) {
    const symbol = row.symbol.trim().toUpperCase();
    const at = timestamp(row.timestamp);
    const availableAt = timestamp(row.availableAt);
    if (
      !symbols.includes(symbol)
      || at === null
      || availableAt === null
      || availableAt > at
      || at >= decisionMs
      || finite(row.logReturn) === null
    ) continue;
    const bySymbol = grouped.get(at) ?? new Map<string, PitGraphObservation>();
    // Ambiguous duplicate lineage fails this timestamp rather than selecting
    // one row arbitrarily.
    if (bySymbol.has(symbol)) bySymbol.set(symbol, { ...row, logReturn: Number.NaN });
    else bySymbol.set(symbol, row);
    grouped.set(at, bySymbol);
  }
  const common = [...grouped.entries()]
    .filter(([, rows]) => symbols.every((symbol) => {
      const value = rows.get(symbol)?.logReturn;
      return typeof value === 'number' && Number.isFinite(value);
    }))
    .sort(([left], [right]) => left - right);
  if (common.length < minimumCommonTimestamps) return null;
  const selected = common.slice(-Math.max(minimumCommonTimestamps, 1_024));
  const matrix = symbols.map((symbol) => selected.map(([, rows]) => rows.get(symbol)!.logReturn));
  const correlation = (left: number[], right: number[]): number => {
    const leftMean = left.reduce((sum, value) => sum + value, 0) / left.length;
    const rightMean = right.reduce((sum, value) => sum + value, 0) / right.length;
    let covariance = 0;
    let leftVariance = 0;
    let rightVariance = 0;
    for (let index = 0; index < left.length; index += 1) {
      const l = left[index]! - leftMean;
      const r = right[index]! - rightMean;
      covariance += l * r;
      leftVariance += l * l;
      rightVariance += r * r;
    }
    const denominator = Math.sqrt(leftVariance * rightVariance);
    return denominator > 0 ? Math.max(-1, Math.min(1, covariance / denominator)) : 0;
  };
  const edges: PitGraphManifest['graph']['edges'] = [];
  for (let left = 0; left < symbols.length; left += 1) {
    for (let right = left + 1; right < symbols.length; right += 1) {
      const weight = correlation(matrix[left]!, matrix[right]!);
      if (Math.abs(weight) < 0.05) continue;
      edges.push({ source: symbols[left]!, target: symbols[right]!, weight });
      edges.push({ source: symbols[right]!, target: symbols[left]!, weight });
    }
  }
  if (!edges.length) return null;
  const availableLags = selected.flatMap(([at, rows]) => symbols.map((symbol) =>
    at - timestamp(rows.get(symbol)!.availableAt)!
  ));
  const canonical = selected.flatMap(([at, rows]) => symbols.map((symbol) => ({
    symbol,
    timestamp: new Date(at).toISOString(),
    availableAt: new Date(timestamp(rows.get(symbol)!.availableAt)!).toISOString(),
    logReturn: rows.get(symbol)!.logReturn
  })));
  return {
    schemaVersion: 'pit-cross-asset-graph-v1',
    decisionTimestamp: new Date(decisionMs).toISOString(),
    fitStart: new Date(selected[0]![0]).toISOString(),
    fitEnd: new Date(selected.at(-1)![0]).toISOString(),
    nodeSymbols: symbols,
    alignment: {
      commonTimestampCount: selected.length,
      missingCells: 0,
      maximumAvailabilityLagMs: Math.max(...availableLags)
    },
    graph: {
      method: 'train_only_pearson_correlation',
      minimumAbsoluteCorrelation: 0.05,
      edges
    },
    provenance: {
      source: 'closed_broker_m1_return',
      pointInTimeSafe: true,
      labelFieldsExcluded: true,
      synchronizedByFeatureAvailability: true,
      observationHash: sha256(JSON.stringify(canonical))
    }
  };
}

export function validatePitGraphManifest(value: unknown): SpecialistShadowStatus {
  const blockers: string[] = [];
  const manifest = value && typeof value === 'object' && !Array.isArray(value)
    ? value as Partial<PitGraphManifest>
    : null;
  if (!manifest) blockers.push('SYNCHRONIZED_PIT_GRAPH_MANIFEST_MISSING');
  if (manifest && manifest.schemaVersion !== 'pit-cross-asset-graph-v1') blockers.push('PIT_GRAPH_SCHEMA_MISMATCH');
  const decisionMs = timestamp(manifest?.decisionTimestamp);
  const fitStartMs = timestamp(manifest?.fitStart);
  const fitEndMs = timestamp(manifest?.fitEnd);
  if (manifest && (
    decisionMs === null || fitStartMs === null || fitEndMs === null
    || fitStartMs >= fitEndMs || fitEndMs >= decisionMs
  )) blockers.push('PIT_GRAPH_TEMPORAL_LINEAGE_INVALID');
  if (!Array.isArray(manifest?.nodeSymbols) || new Set(manifest.nodeSymbols).size < 3) blockers.push('PIT_GRAPH_REQUIRES_THREE_INDEPENDENT_ASSETS');
  if (
    !manifest?.alignment
    || manifest.alignment.commonTimestampCount < 256
    || manifest.alignment.missingCells !== 0
    || manifest.alignment.maximumAvailabilityLagMs < 0
  ) blockers.push('PIT_GRAPH_SYNCHRONIZED_COVERAGE_INSUFFICIENT');
  if (
    manifest?.provenance?.source !== 'closed_broker_m1_return'
    || manifest?.provenance?.pointInTimeSafe !== true
    || manifest?.provenance?.labelFieldsExcluded !== true
    || manifest?.provenance?.synchronizedByFeatureAvailability !== true
    || !/^[a-f0-9]{64}$/.test(manifest?.provenance?.observationHash ?? '')
  ) blockers.push('PIT_GRAPH_PROVENANCE_INVALID');
  if (
    manifest?.graph?.method !== 'train_only_pearson_correlation'
    || !Array.isArray(manifest?.graph?.edges)
    || manifest.graph.edges.length < 2
    || manifest.graph.edges.some((edge) =>
      !edge || typeof edge.source !== 'string' || typeof edge.target !== 'string'
      || edge.source === edge.target || finite(edge.weight) === null || Math.abs(edge.weight) > 1
    )
  ) blockers.push('PIT_GRAPH_EDGE_CONTRACT_INVALID');
  return specialistStatus('cross_asset_gnn', blockers.length ? 'blocked' : 'ready', blockers, {
    manifestVersion: manifest?.schemaVersion ?? null,
    nodes: manifest?.nodeSymbols?.length ?? 0,
    commonTimestamps: manifest?.alignment?.commonTimestampCount ?? 0,
    edgeCount: manifest?.graph?.edges?.length ?? 0,
    modelTrained: false,
    nextGate: blockers.length ? 'repair_manifest' : 'purged_walk_forward_gnn_incremental_test'
  });
}

export type ClosedCandle = {
  timestamp: string;
  availableAt: string;
  open: number;
  high: number;
  low: number;
  close: number;
  tickVolume: number;
};

export type CausalVisionTensorManifest = {
  schemaVersion: 'causal-candlestick-tensor-v1';
  symbol: string;
  decisionTimestamp: string;
  sourceStart: string;
  sourceEnd: string;
  shape: [5, number];
  channels: ['body', 'upper_wick', 'lower_wick', 'range', 'tick_volume_z'];
  normalization: 'past_window_only_range_and_volume_statistics';
  closedBarsOnly: true;
  pointInTimeSafe: true;
  tensorHash: string;
  tensor: number[][];
  oosIncrementalValue?: {
    baselineModelVersion: string;
    pairedPurgedFolds: number;
    pairedOosSamples: number;
    netReturnDifference: number;
    confidenceIntervalLower: number;
  };
};

export function buildCausalCandlestickTensor(
  symbol: string,
  candles: readonly ClosedCandle[],
  decisionTimestamp: string,
  length = 64
): CausalVisionTensorManifest | null {
  const decisionMs = timestamp(decisionTimestamp);
  const selected = candles.slice(-length);
  if (decisionMs === null || selected.length !== length || length < 32 || length > 256) return null;
  let previous = -Infinity;
  for (const candle of selected) {
    const at = timestamp(candle.timestamp);
    const available = timestamp(candle.availableAt);
    if (
      at === null || available === null || at <= previous || available > decisionMs
      || available < at || available > at + 120_000
      || [candle.open, candle.high, candle.low, candle.close, candle.tickVolume].some((item) => finite(item) === null)
      || candle.open <= 0 || candle.close <= 0 || candle.low <= 0
      || candle.high < Math.max(candle.open, candle.close)
      || candle.low > Math.min(candle.open, candle.close)
      || candle.tickVolume < 0
    ) return null;
    previous = at;
  }
  const ranges = selected.map((candle) => Math.max(candle.high - candle.low, candle.close * 1e-8));
  const medianRange = [...ranges].sort((left, right) => left - right)[Math.floor(ranges.length / 2)]!;
  const volumes = selected.map((candle) => Math.log1p(candle.tickVolume));
  const volumeMean = volumes.reduce((sum, value) => sum + value, 0) / volumes.length;
  const volumeStd = Math.sqrt(volumes.reduce((sum, value) => sum + (value - volumeMean) ** 2, 0) / volumes.length) || 1;
  const tensor: number[][] = [[], [], [], [], []];
  selected.forEach((candle, index) => {
    const range = ranges[index]!;
    tensor[0]!.push((candle.close - candle.open) / range);
    tensor[1]!.push((candle.high - Math.max(candle.open, candle.close)) / range);
    tensor[2]!.push((Math.min(candle.open, candle.close) - candle.low) / range);
    tensor[3]!.push(Math.min(10, range / Math.max(medianRange, candle.close * 1e-8)));
    tensor[4]!.push(Math.max(-8, Math.min(8, (volumes[index]! - volumeMean) / volumeStd)));
  });
  return {
    schemaVersion: 'causal-candlestick-tensor-v1',
    symbol: symbol.trim().toUpperCase(),
    decisionTimestamp: new Date(decisionMs).toISOString(),
    sourceStart: new Date(timestamp(selected[0]!.timestamp)!).toISOString(),
    sourceEnd: new Date(timestamp(selected.at(-1)!.timestamp)!).toISOString(),
    shape: [5, length],
    channels: ['body', 'upper_wick', 'lower_wick', 'range', 'tick_volume_z'],
    normalization: 'past_window_only_range_and_volume_statistics',
    closedBarsOnly: true,
    pointInTimeSafe: true,
    tensorHash: sha256(JSON.stringify(tensor)),
    tensor
  };
}

export function validateVisionManifest(value: unknown): SpecialistShadowStatus {
  const manifest = value && typeof value === 'object' && !Array.isArray(value)
    ? value as Partial<CausalVisionTensorManifest>
    : null;
  const blockers: string[] = [];
  if (!manifest) blockers.push('CAUSAL_VISION_TENSOR_PROVENANCE_MISSING');
  if (
    manifest && (
      manifest.schemaVersion !== 'causal-candlestick-tensor-v1'
      || manifest.closedBarsOnly !== true
      || manifest.pointInTimeSafe !== true
      || manifest.normalization !== 'past_window_only_range_and_volume_statistics'
      || !/^[a-f0-9]{64}$/.test(manifest.tensorHash ?? '')
      || !Array.isArray(manifest.shape) || manifest.shape[0] !== 5
    )
  ) blockers.push('CAUSAL_VISION_TENSOR_PROVENANCE_INVALID');
  const evidence = manifest?.oosIncrementalValue;
  if (
    !evidence
    || !evidence.baselineModelVersion
    || evidence.pairedPurgedFolds < 3
    || evidence.pairedOosSamples < 500
    || evidence.netReturnDifference <= 0
    || evidence.confidenceIntervalLower <= 0
  ) blockers.push('VISION_OOS_INCREMENTAL_VALUE_NOT_PROVEN');
  return specialistStatus('candlestick_vision', blockers.length ? 'blocked' : 'ready', blockers, {
    tensorContract: manifest?.schemaVersion ?? null,
    tensorShape: manifest?.shape ?? null,
    baselineModelVersion: evidence?.baselineModelVersion ?? null,
    pairedPurgedFolds: evidence?.pairedPurgedFolds ?? 0,
    modelTrained: false,
    rawPixelsRequired: false
  });
}

export type L2Level = { price: number; quantity: number };
export type L2Snapshot = {
  symbol: string;
  eventTime: string;
  receivedAt: string;
  sequence: number;
  bids: L2Level[];
  asks: L2Level[];
  sourceKind: 'exchange_or_broker_true_l2';
};

export class TrueL2Collector {
  private readonly snapshots: L2Snapshot[] = [];
  private lastSequence: number | null = null;

  constructor(private readonly depth = 10, private readonly capacity = 4_096) {}

  append(snapshot: L2Snapshot): boolean {
    if (!validL2Snapshot(snapshot, this.depth)) return false;
    if (this.lastSequence !== null && snapshot.sequence <= this.lastSequence) return false;
    this.snapshots.push({
      ...snapshot,
      bids: snapshot.bids.slice(0, this.depth),
      asks: snapshot.asks.slice(0, this.depth)
    });
    this.lastSequence = snapshot.sequence;
    while (this.snapshots.length > this.capacity) this.snapshots.shift();
    return true;
  }

  readiness(): SpecialistShadowStatus {
    return validateL2Snapshots(this.snapshots, this.depth);
  }
}

export function validL2Snapshot(snapshot: L2Snapshot, depth = 10): boolean {
  if (
    snapshot.sourceKind !== 'exchange_or_broker_true_l2'
    || !snapshot.symbol.trim()
    || timestamp(snapshot.eventTime) === null
    || timestamp(snapshot.receivedAt) === null
    || timestamp(snapshot.receivedAt)! < timestamp(snapshot.eventTime)!
    || !Number.isInteger(snapshot.sequence) || snapshot.sequence < 0
    || snapshot.bids.length < depth || snapshot.asks.length < depth
  ) return false;
  const validLevels = (levels: L2Level[]): boolean => levels.slice(0, depth).every((level) =>
    finite(level.price) !== null && level.price > 0
    && finite(level.quantity) !== null && level.quantity >= 0
  );
  if (!validLevels(snapshot.bids) || !validLevels(snapshot.asks)) return false;
  for (let index = 1; index < depth; index += 1) {
    if (snapshot.bids[index]!.price >= snapshot.bids[index - 1]!.price) return false;
    if (snapshot.asks[index]!.price <= snapshot.asks[index - 1]!.price) return false;
  }
  return snapshot.bids[0]!.price < snapshot.asks[0]!.price;
}

export function validateL2Snapshots(
  snapshots: readonly L2Snapshot[],
  depth = 10
): SpecialistShadowStatus {
  const blockers: string[] = [];
  if (snapshots.length < 256) blockers.push('TRUE_MULTI_LEVEL_L2_SNAPSHOTS_BELOW_256');
  if (snapshots.some((snapshot) => !validL2Snapshot(snapshot, depth))) blockers.push('TRUE_L2_SCHEMA_OR_BOOK_GEOMETRY_INVALID');
  for (let index = 1; index < snapshots.length; index += 1) {
    if (snapshots[index]!.sequence <= snapshots[index - 1]!.sequence) {
      blockers.push('TRUE_L2_SEQUENCE_NOT_STRICTLY_INCREASING');
      break;
    }
  }
  return specialistStatus('tlob_lit', blockers.length ? 'blocked' : 'ready', blockers, {
    sourceRequired: 'exchange_or_broker_true_l2',
    candleProxyAccepted: false,
    tickCountProxyAccepted: false,
    depth,
    snapshots: snapshots.length,
    modelTrained: false,
    nextGate: blockers.length ? 'collect_true_l2' : 'purged_walk_forward_lob_transformer_test'
  });
}


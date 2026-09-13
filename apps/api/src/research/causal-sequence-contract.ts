export const CAUSAL_SEQUENCE_CONTRACT_VERSION = 'causal-sequence-v1';
export const CAUSAL_SEQUENCE_LENGTH = 64;
export const CAUSAL_SEQUENCE_CADENCE_MS = 60_000;

export type CausalSequenceSourceRow = Record<string, unknown> & {
  symbol?: unknown;
  timestamp?: unknown;
  availableTime?: unknown;
  sourceWindowId?: unknown;
  features?: unknown;
};

export type PreparedCausalSequenceRow = CausalSequenceSourceRow & {
  symbol: string;
  timestamp: string;
  availableTime: string;
  sourceWindowId: string;
  sequenceWindowId: string;
  features: number[];
};

export type CausalSequenceAnchor = {
  symbol: string;
  sequenceWindowId: string;
  startTimestamp: string;
  endTimestamp: string;
  decisionAt: string;
  sequenceLength: number;
};

export type CausalSequenceLane = {
  rows: PreparedCausalSequenceRow[];
  anchors: CausalSequenceAnchor[];
  contract: {
    version: typeof CAUSAL_SEQUENCE_CONTRACT_VERSION;
    kind: 'causal_sequence';
    layout: 'BTF';
    sequenceLength: number;
    cadenceSeconds: number;
    padding: 'none';
    symbolLocal: true;
    gapPolicy: 'exact_cadence_and_window_reset';
    availabilityPolicy: 'available_time_lte_step_decision_time';
    weekendPolicy: 'closed_session_rows_excluded';
  };
  diagnostics: {
    inputRows: number;
    acceptedRows: number;
    duplicateRows: number;
    invalidRows: number;
    futureAvailabilityRows: number;
    closedSessionRows: number;
    gapResets: number;
    windowResets: number;
    sequenceCount: number;
    shortRuns: number;
  };
};

const timestampMs = (value: unknown): number => {
  if (value instanceof Date) return value.getTime();
  return typeof value === 'string' ? new Date(value).getTime() : Number.NaN;
};

/**
 * The conservative shared Forex closure used by the inference coordinator.
 * Excluding these rows prevents a broker's synthetic weekend candles from
 * silently joining Friday and Sunday into one training sequence.
 */
export function isConservativeForexClosedAt(timestamp: number): boolean {
  if (!Number.isFinite(timestamp)) return true;
  const date = new Date(timestamp);
  const weekday = date.getUTCDay();
  const minuteOfDay = date.getUTCHours() * 60 + date.getUTCMinutes();
  return weekday === 6
    || (weekday === 5 && minuteOfDay >= 21 * 60)
    || (weekday === 0 && minuteOfDay < 22 * 60);
}

const finiteFeatures = (
  value: unknown,
  expectedFeatureCount: number
): number[] | null => {
  if (!Array.isArray(value) || value.length !== expectedFeatureCount) return null;
  if (value.some((item) => typeof item !== 'number' || !Number.isFinite(item))) {
    return null;
  }
  return value as number[];
};

/**
 * Validate and index a flat point-in-time lane without materializing the
 * overlapping 64xF tensors. Python receives these same flat rows and performs
 * the final fold-local sequence construction.
 */
export function prepareCausalSequenceLane(
  sourceRows: readonly CausalSequenceSourceRow[],
  expectedFeatureCount: number,
  sequenceLength = CAUSAL_SEQUENCE_LENGTH,
  cadenceMs = CAUSAL_SEQUENCE_CADENCE_MS
): CausalSequenceLane {
  if (
    !Number.isInteger(expectedFeatureCount)
    || expectedFeatureCount < 1
    || !Number.isInteger(sequenceLength)
    || sequenceLength < 2
    || !Number.isInteger(cadenceMs)
    || cadenceMs < 1
  ) throw new Error('INVALID_CAUSAL_SEQUENCE_CONTRACT');

  const diagnostics = {
    inputRows: sourceRows.length,
    acceptedRows: 0,
    duplicateRows: 0,
    invalidRows: 0,
    futureAvailabilityRows: 0,
    closedSessionRows: 0,
    gapResets: 0,
    windowResets: 0,
    sequenceCount: 0,
    shortRuns: 0
  };
  const candidates: Array<{
    row: CausalSequenceSourceRow;
    symbol: string;
    decisionMs: number;
    availableMs: number;
    sourceWindowId: string;
    features: number[];
  }> = [];

  for (const row of sourceRows) {
    const symbol = typeof row.symbol === 'string'
      ? row.symbol.trim().toUpperCase()
      : '';
    const decisionMs = timestampMs(row.timestamp);
    const availableMs = timestampMs(row.availableTime);
    const sourceWindowId = typeof row.sourceWindowId === 'string'
      ? row.sourceWindowId.trim()
      : '';
    const features = finiteFeatures(row.features, expectedFeatureCount);
    if (
      !symbol
      || !Number.isFinite(decisionMs)
      || !Number.isFinite(availableMs)
      || !sourceWindowId
      || !features
    ) {
      diagnostics.invalidRows += 1;
      continue;
    }
    if (availableMs > decisionMs) {
      diagnostics.futureAvailabilityRows += 1;
      continue;
    }
    if (isConservativeForexClosedAt(decisionMs)) {
      diagnostics.closedSessionRows += 1;
      continue;
    }
    candidates.push({
      row,
      symbol,
      decisionMs,
      availableMs,
      sourceWindowId,
      features
    });
  }

  candidates.sort((left, right) =>
    left.decisionMs - right.decisionMs
    || left.symbol.localeCompare(right.symbol)
    || left.sourceWindowId.localeCompare(right.sourceWindowId)
  );
  const deduplicated = new Map<string, typeof candidates[number]>();
  for (const candidate of candidates) {
    const key = `${candidate.symbol}\u001f${candidate.decisionMs}`;
    if (deduplicated.has(key)) {
      diagnostics.duplicateRows += 1;
      continue;
    }
    deduplicated.set(key, candidate);
  }

  const bySymbol = new Map<string, Array<typeof candidates[number]>>();
  for (const candidate of deduplicated.values()) {
    const rows = bySymbol.get(candidate.symbol) ?? [];
    rows.push(candidate);
    bySymbol.set(candidate.symbol, rows);
  }

  const accepted: PreparedCausalSequenceRow[] = [];
  const anchors: CausalSequenceAnchor[] = [];
  for (const [symbol, symbolRows] of bySymbol) {
    symbolRows.sort((left, right) => left.decisionMs - right.decisionMs);
    let run: PreparedCausalSequenceRow[] = [];
    let runIndex = 0;
    let previous: typeof symbolRows[number] | null = null;
    const finishRun = (): void => {
      if (!run.length) return;
      if (run.length < sequenceLength) diagnostics.shortRuns += 1;
      for (let end = sequenceLength - 1; end < run.length; end += 1) {
        const start = run[end - sequenceLength + 1];
        const terminal = run[end];
        anchors.push({
          symbol,
          sequenceWindowId: terminal.sequenceWindowId,
          startTimestamp: start.timestamp,
          endTimestamp: terminal.timestamp,
          decisionAt: terminal.timestamp,
          sequenceLength
        });
      }
      accepted.push(...run);
      run = [];
    };

    for (const candidate of symbolRows) {
      const sourceWindowChanged = previous !== null
        && candidate.sourceWindowId !== previous.sourceWindowId;
      const cadenceBroken = previous !== null
        && candidate.decisionMs - previous.decisionMs !== cadenceMs;
      if (sourceWindowChanged || cadenceBroken) {
        finishRun();
        runIndex += 1;
        if (sourceWindowChanged) diagnostics.windowResets += 1;
        if (cadenceBroken) diagnostics.gapResets += 1;
      }
      const sequenceWindowId =
        `${candidate.sourceWindowId}:contiguous:${runIndex}`;
      run.push({
        ...candidate.row,
        symbol,
        timestamp: new Date(candidate.decisionMs).toISOString(),
        availableTime: new Date(candidate.availableMs).toISOString(),
        sourceWindowId: candidate.sourceWindowId,
        sequenceWindowId,
        features: candidate.features
      });
      previous = candidate;
    }
    finishRun();
  }

  accepted.sort((left, right) =>
    timestampMs(left.timestamp) - timestampMs(right.timestamp)
    || left.symbol.localeCompare(right.symbol)
  );
  anchors.sort((left, right) =>
    timestampMs(left.endTimestamp) - timestampMs(right.endTimestamp)
    || left.symbol.localeCompare(right.symbol)
  );
  diagnostics.acceptedRows = accepted.length;
  diagnostics.sequenceCount = anchors.length;

  return {
    rows: accepted,
    anchors,
    contract: {
      version: CAUSAL_SEQUENCE_CONTRACT_VERSION,
      kind: 'causal_sequence',
      layout: 'BTF',
      sequenceLength,
      cadenceSeconds: cadenceMs / 1_000,
      padding: 'none',
      symbolLocal: true,
      gapPolicy: 'exact_cadence_and_window_reset',
      availabilityPolicy: 'available_time_lte_step_decision_time',
      weekendPolicy: 'closed_session_rows_excluded'
    },
    diagnostics
  };
}

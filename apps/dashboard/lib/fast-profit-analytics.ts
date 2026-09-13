import type { FastProfitTelemetry, UnifiedMarketAnalytics } from './api';
import type {
  HistoricalFastHistogram,
  HistoricalFastOpportunityTelemetry
} from './historical-fast-opportunity';

export type FastProfitPoint = {
  key: string;
  label: string;
  title: string;
  /** Lines may connect only observations that share this exact provenance. */
  continuityKey?: string;
  values: Record<string, number | null>;
};

export type FastProfitSeriesNode = {
  point: FastProfitPoint;
  index: number;
  value: number;
};

export type FastProfitHeatCell = {
  month: string;
  session: string;
  samples: number;
  targets: number;
  targetRate: number;
};

const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

const validClock = (value: unknown): string | null => {
  if (typeof value !== 'string') return null;
  const date = new Date(value);
  return Number.isFinite(date.getTime()) ? date.toISOString() : null;
};

const probability = (value: unknown): number | null => {
  const parsed = finite(value);
  return parsed !== null && parsed >= 0 && parsed <= 1 ? parsed : null;
};

const positiveInteger = (value: unknown): number | null => {
  const parsed = finite(value);
  return parsed !== null && Number.isInteger(parsed) && parsed > 0 ? parsed : null;
};

export function fastProfitCdfPoints(telemetry: FastProfitTelemetry | null | undefined): FastProfitPoint[] {
  if (telemetry?.availability?.fastProfitCdf?.available === false) return [];
  return (telemetry?.fastProfitCdf ?? []).flatMap((row) => {
    const bar = positiveInteger(row.bar);
    const actual = probability(row.cumulativeRate);
    const predicted = probability(row.predictedCumulativeRate);
    if (bar === null || (actual === null && predicted === null)) return [];
    return [{
      key: `cdf-${bar}`,
      label: String(bar),
      title: `کندل ${bar} | ${positiveInteger(row.cumulativeTargets) ?? 0} رخداد واقعی | ${positiveInteger(row.predictedSamples) ?? 0} پیش‌بینی ثبت‌شده`,
      values: { actual, predicted }
    }];
  }).sort((left, right) => Number(left.label) - Number(right.label));
}

export function cumulativeIncidencePoints(telemetry: FastProfitTelemetry | null | undefined): FastProfitPoint[] {
  if (telemetry?.availability?.cumulativeIncidence?.available === false) return [];
  return (telemetry?.cumulativeIncidence ?? []).flatMap((row) => {
    const bar = positiveInteger(row.bar);
    const target = probability(row.targetRate);
    const stop = probability(row.stopRate);
    if (bar === null || (target === null && stop === null)) return [];
    return [{
      key: `incidence-${bar}`,
      label: String(bar),
      title: `کندل ${bar} | هدف ${positiveInteger(row.targetCount) ?? 0} | استاپ ${positiveInteger(row.stopCount) ?? 0}`,
      values: { target, stop }
    }];
  }).sort((left, right) => Number(left.label) - Number(right.label));
}

export function predictedTimePoints(telemetry: FastProfitTelemetry | null | undefined): FastProfitPoint[] {
  if (telemetry?.availability?.predictedVsRealizedTime?.available === false) return [];
  return (telemetry?.predictedVsRealizedTime ?? []).flatMap((row, index) => {
    const timestamp = validClock(row.timestamp);
    const predicted = positiveInteger(row.predictedBars);
    const realized = positiveInteger(row.realizedBars);
    if (!timestamp || predicted === null || realized === null || predicted > 5 || realized > 5) return [];
    const symbol = typeof row.symbol === 'string' && row.symbol ? row.symbol : 'market';
    return [{
      key: `${timestamp}-${symbol}-${index}`,
      label: timestamp.slice(5, 16).replace('T', ' '),
      title: `${symbol} | ${timestamp}`,
      continuityKey: symbol,
      values: { predicted, realized }
    }];
  });
}

export function thresholdPoints(telemetry: FastProfitTelemetry | null | undefined): FastProfitPoint[] {
  if (telemetry?.availability?.thresholdCurve?.available === false) return [];
  return (telemetry?.thresholdCurve ?? []).flatMap((row) => {
    const threshold = probability(row.threshold);
    const precision = probability(row.precision);
    const coverage = probability(row.coverage);
    const lift = finite(row.lift);
    if (threshold === null || (precision === null && coverage === null && lift === null)) return [];
    return [{
      key: `threshold-${threshold}`,
      label: threshold.toFixed(2),
      title: `threshold ${threshold.toFixed(2)} | ${positiveInteger(row.selected) ?? 0} نمونه`,
      values: { threshold, precision, coverage, lift }
    }];
  }).sort((left, right) => (left.values.threshold ?? 0) - (right.values.threshold ?? 0));
}

export function calibrationPoints(telemetry: FastProfitTelemetry | null | undefined): FastProfitPoint[] {
  if (telemetry?.availability?.calibration?.available === false) return [];
  return (telemetry?.calibration ?? []).flatMap((row, index) => {
    const predicted = probability(row.meanPredicted);
    const observed = probability(row.observedTargetRate);
    const samples = positiveInteger(row.samples);
    if (predicted === null || observed === null || samples === null) return [];
    return [{
      key: `calibration-${index}-${predicted}`,
      label: predicted.toFixed(2),
      title: `${samples} نمونه در بازه ${finite(row.binStart)?.toFixed(1) ?? 'N/A'}–${finite(row.binEnd)?.toFixed(1) ?? 'N/A'}`,
      values: { predicted, observed, samples }
    }];
  }).sort((left, right) => (left.values.predicted ?? 0) - (right.values.predicted ?? 0));
}

export function heatmapCells(telemetry: FastProfitTelemetry | null | undefined): FastProfitHeatCell[] {
  if (telemetry?.availability?.sessionMonthHeatmap?.available === false) return [];
  return (telemetry?.sessionMonthHeatmap ?? []).flatMap((row) => {
    const month = typeof row.month === 'string' && /^\d{4}-\d{2}$/.test(row.month) ? row.month : null;
    const session = typeof row.session === 'string' && row.session ? row.session : null;
    const samples = positiveInteger(row.samples);
    const targets = finite(row.targets);
    const targetRate = probability(row.targetRate);
    if (!month || !session || samples === null || targets === null || targetRate === null) return [];
    return [{ month, session, samples, targets: Math.max(0, Math.trunc(targets)), targetRate }];
  }).sort((left, right) => left.month.localeCompare(right.month) || left.session.localeCompare(right.session));
}

export function excursionPoints(telemetry: FastProfitTelemetry | null | undefined): FastProfitPoint[] {
  if (telemetry?.availability?.excursionVelocity?.available === false) return [];
  return (telemetry?.excursionVelocity ?? []).flatMap((row, index) => {
    const timestamp = validClock(row.timestamp);
    const mfe = finite(row.maxFavorableR);
    const mae = finite(row.maxAdverseR);
    const velocity = finite(row.profitVelocityRPerBar);
    if (!timestamp || mfe === null || mae === null || velocity === null || mfe < 0 || mae < 0) return [];
    const symbol = typeof row.symbol === 'string' && row.symbol ? row.symbol : 'market';
    return [{
      key: `${timestamp}-${symbol}-${index}`,
      label: symbol,
      title: `${symbol} | ${timestamp}`,
      continuityKey: symbol,
      values: {
        mfe,
        mae,
        velocity,
        predictedMfe: finite(row.predictedMfeR),
        predictedMae: finite(row.predictedMaeR),
        barsTo1R: positiveInteger(row.barsTo1R)
      }
    }];
  });
}

export function stabilityPoints(
  telemetry: FastProfitTelemetry | null | undefined,
  axis: 'seed' | 'fold'
): FastProfitPoint[] {
  if (telemetry?.availability?.stability?.available === false) return [];
  return (telemetry?.stability ?? []).flatMap((row, index) => {
    if (row.axis !== axis) return [];
    const runId = typeof row.runId === 'string' && row.runId ? row.runId : null;
    const member = typeof row.member === 'string' && row.member ? row.member : null;
    if (!runId || !member) return [];
    const netReturn = finite(row.netReturn);
    const sharpe = finite(row.sharpe);
    const balancedAccuracy = probability(row.balancedAccuracy);
    const activeTrades = finite(row.activeTrades);
    if (netReturn === null && sharpe === null && balancedAccuracy === null && activeTrades === null) return [];
    const family = typeof row.family === 'string' && row.family ? row.family : 'unknown';
    return [{
      key: `${runId}-${axis}-${member}-${index}`,
      label: member,
      title: `${family} | ${runId} | ${axis} ${member}`,
      continuityKey: `${family}:${runId}:${axis}`,
      values: { netReturn, sharpe, balancedAccuracy, activeTrades }
    }];
  });
}

const normalizedEntropy = (probabilities: number[]): number | null => {
  if (probabilities.length < 2) return null;
  const sum = probabilities.reduce((total, value) => total + value, 0);
  if (!(sum > 0)) return null;
  const normalized = probabilities.map((value) => value / sum);
  const entropy = -normalized.reduce((total, value) => total + (value > 0 ? value * Math.log(value) : 0), 0);
  return entropy / Math.log(normalized.length);
};

export function modelAgreementPoints(analytics: UnifiedMarketAnalytics | null): FastProfitPoint[] {
  return (analytics?.decisions ?? []).flatMap((decision, index) => {
    const timestamp = validClock(decision.timestamp);
    if (!timestamp) return [];
    const heads = (decision.heads ?? []).flatMap((head) => {
      const prediction = finite(head.prediction);
      const pUp = probability(head.pUp);
      const pFlat = probability(head.pFlat);
      const pDown = probability(head.pDown);
      if (prediction === null || pUp === null || pFlat === null || pDown === null) return [];
      return [{ prediction, entropy: normalizedEntropy([pUp, pFlat, pDown]) }];
    });
    if (!heads.length) return [];
    const counts = new Map<number, number>();
    for (const head of heads) counts.set(head.prediction, (counts.get(head.prediction) ?? 0) + 1);
    const majority = Math.max(...counts.values());
    const entropies = heads.flatMap((head) => head.entropy === null ? [] : [head.entropy]);
    const symbol = typeof decision.symbol === 'string' && decision.symbol ? decision.symbol : 'market';
    return [{
      key: `${timestamp}-${symbol}-${index}`,
      label: timestamp.slice(5, 16).replace('T', ' '),
      title: `${symbol} | ${timestamp} | ${heads.length} head`,
      continuityKey: symbol,
      values: {
        agreement: majority / heads.length,
        disagreement: 1 - (majority / heads.length),
        uncertainty: entropies.length
          ? entropies.reduce((sum, value) => sum + value, 0) / entropies.length
          : null
      }
    }];
  });
}

/**
 * Returns provenance-safe SVG segments. A missing value breaks the line and
 * observations from different symbols/model families are never joined.
 */
export function fastProfitSeriesSegments(
  points: readonly FastProfitPoint[],
  valueKey: string
): FastProfitSeriesNode[][] {
  const groups = new Map<string, {
    segments: FastProfitSeriesNode[][];
    current: FastProfitSeriesNode[] | null;
  }>();
  points.forEach((point, index) => {
    const continuity = point.continuityKey ?? '__single_series__';
    const group = groups.get(continuity) ?? { segments: [], current: null };
    groups.set(continuity, group);
    const value = finite(point.values[valueKey]);
    if (value === null) {
      // A missing observation for this exact provenance is an evidence gap.
      // Keep other interleaved symbols/families continuous, but never bridge
      // this series across a value the backend did not record.
      group.current = null;
      return;
    }
    if (group.current === null) {
      group.current = [];
      group.segments.push(group.current);
    }
    group.current.push({ point, index, value });
  });
  return [...groups.values()].flatMap((group) => group.segments);
}

export function unavailableReason(
  telemetry: FastProfitTelemetry | null | undefined,
  key: string
): string | null {
  if (!telemetry) return 'FAST_PROFIT_TELEMETRY_UNAVAILABLE';
  const availability = telemetry.availability?.[key];
  return availability?.available === true ? null : availability?.reason ?? 'NO_RECORDED_EVIDENCE';
}

export function historicalCdfPoints(
  historical: HistoricalFastOpportunityTelemetry | null | undefined,
  barrier: 'oneR' | 'onePointFiveR' | 'twoR' = 'oneR'
): FastProfitPoint[] {
  const source = historical?.speedCdf[barrier];
  if (!source || source.eligibleRows <= 0) return [];
  return source.cumulative.flatMap((row) => {
    const rate = probability(row.rate);
    const bar = positiveInteger(row.bar);
    if (bar === null || bar > 5 || rate === null) return [];
    return [{
      key: `historical-${barrier}-${bar}`,
      label: String(bar),
      title: `${barrier} | bar ${bar} | ${row.count}/${source.eligibleRows}`,
      continuityKey: `historical:${barrier}`,
      values: { rate }
    }];
  });
}

export function historicalTargetRiskPoints(
  historical: HistoricalFastOpportunityTelemetry | null | undefined
): FastProfitPoint[] {
  if (!historical) return [];
  const labels = [
    ['oneR', '1R'],
    ['onePointFiveR', '1.5R'],
    ['twoR', '2R']
  ] as const;
  return labels.flatMap(([key, label]) => {
    const row = historical.targetVsStop[key];
    if (row.eligibleRows <= 0 || row.targetBeforeStopRate === null) return [];
    return [{
      key: `historical-risk-${key}`,
      label,
      title: `${label} | target ${row.targetBeforeStop}/${row.eligibleRows}`,
      values: {
        target: row.targetBeforeStopRate,
        stopOrNoTarget: 1 - row.targetBeforeStopRate
      }
    }];
  });
}

export function historicalHistogramPoints(
  histogram: HistoricalFastHistogram | null | undefined,
  valueKey = 'count'
): FastProfitPoint[] {
  if (!histogram || histogram.count <= 0) return [];
  return histogram.bins.flatMap((bin, index) => {
    if (!Number.isInteger(bin.count) || bin.count < 0) return [];
    return [{
      key: `histogram-${valueKey}-${index}-${bin.label}`,
      label: bin.label,
      title: `${bin.label} | ${bin.count}/${histogram.count}`,
      values: { [valueKey]: bin.count, rate: bin.count / histogram.count }
    }];
  });
}

export function historicalCohortPoints(
  historical: HistoricalFastOpportunityTelemetry | null | undefined,
  axis: 'bySession' | 'byRegime' | 'bySymbol' | 'byMonth'
): FastProfitPoint[] {
  return (historical?.cohorts[axis] ?? []).flatMap((row) => {
    if (row.rows <= 0 || probability(row.positiveRate) === null) return [];
    return [{
      key: `${axis}-${row.key}`,
      label: row.key,
      title: `${row.key} | ${row.positives}/${row.rows}`,
      continuityKey: axis === 'byMonth' ? row.key.split('|')[0] : row.key,
      values: {
        positiveRate: row.positiveRate,
        targetBeforeStop2RRate: row.targetBeforeStop2RRate,
        meanMfeR: row.meanMfeR,
        meanMaeR: row.meanMaeR,
        velocity: row.meanProfitVelocityRPerBar,
        samples: row.rows
      }
    }];
  });
}

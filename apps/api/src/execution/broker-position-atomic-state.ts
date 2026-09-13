type MongoExpression = Record<string, unknown> | string | number | boolean | Date | null;

export type AtomicBrokerMarkUpdate = {
  observedAt: Date;
  observedMinute: Date;
  currentR: number;
  unrealizedPnl: number;
  /** Values that describe the latest broker mark, rather than the whole path. */
  latestFields: Readonly<Record<string, unknown>>;
  /** Values sampled at most once for each broker-observation minute. */
  newMinuteFields?: Readonly<Record<string, unknown>>;
};

export type AtomicBrokerCloseUpdate = {
  closedAt: Date;
  currentR: number;
  realizedPnl: number;
  closeFields: Readonly<Record<string, unknown>>;
};

export type BrokerPathSnapshot = {
  currentR?: unknown;
  maxFavorableR?: unknown;
  maxAdverseR?: unknown;
  maxFavorableAt?: unknown;
  maxAdverseAt?: unknown;
  peakUnrealizedPnl?: unknown;
  troughUnrealizedPnl?: unknown;
  givebackR?: unknown;
  lastBrokerMarkAt?: unknown;
  lastExitRecommendationAt?: unknown;
};

export type BrokerPathExtrema = {
  currentR: number;
  maxFavorableR: number;
  maxAdverseR: number;
  maxFavorableAt: Date | null;
  maxAdverseAt: Date | null;
  peakUnrealizedPnl: number;
  troughUnrealizedPnl: number;
  givebackR: number;
  lastBrokerMarkAt: Date;
};

const EPOCH = new Date(0);
const RESERVED_PATH_FIELDS = new Set([
  'currentR',
  'maxFavorableR',
  'maxAdverseR',
  'maxFavorableAt',
  'maxAdverseAt',
  'peakUnrealizedPnl',
  'troughUnrealizedPnl',
  'givebackR',
  'lastBrokerMarkAt',
  'lastExitObservationAt',
  'lastExitObservedR',
  'exitIntervalHighR',
  'exitIntervalLowR',
  'barsHeld'
]);

const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;

const validDate = (value: unknown): Date | null => {
  const parsed = value instanceof Date ? value : new Date(String(value ?? ''));
  return Number.isNaN(parsed.getTime()) ? null : parsed;
};

const literal = (value: unknown): Record<string, unknown> => ({ $literal: value });
const storedNumber = (field: string, fallback = 0): Record<string, unknown> => ({
  $ifNull: [`$${field}`, fallback]
});
const storedDate = (field: string): Record<string, unknown> => ({
  $ifNull: [`$${field}`, EPOCH]
});

const strictHigh = (field: string, candidate: number): Record<string, unknown> => ({
  $gt: [literal(candidate), storedNumber(field)]
});
const strictLow = (field: string, candidate: number): Record<string, unknown> => ({
  $lt: [literal(candidate), storedNumber(field)]
});

const safeCandidateFields = (
  fields: Readonly<Record<string, unknown>>
): Array<[string, unknown]> => Object.entries(fields).filter(
  ([field, value]) => !RESERVED_PATH_FIELDS.has(field) && value !== undefined
);

const latestMarkExpression = (observedAt: Date): Record<string, unknown> => ({
  $or: [
    // Filled positions predate this hardening and initialize lastBrokerMarkAt
    // before any actual mark.  The recommendation clock is written by every
    // committed mark and is therefore the reliable first-mark sentinel.
    { $eq: [{ $type: '$lastExitRecommendationAt' }, 'missing'] },
    { $eq: ['$lastExitRecommendationAt', null] },
    { $lte: [storedDate('lastBrokerMarkAt'), literal(observedAt)] }
  ]
});

const pathExtremaStage = (
  currentR: number,
  pnl: number,
  extremeAt: Date
): Record<string, MongoExpression> => ({
  maxFavorableAt: {
    $cond: [
      strictHigh('maxFavorableR', currentR),
      literal(extremeAt),
      '$maxFavorableAt'
    ]
  },
  maxAdverseAt: {
    $cond: [
      strictLow('maxAdverseR', currentR),
      literal(extremeAt),
      '$maxAdverseAt'
    ]
  },
  maxFavorableR: { $max: [storedNumber('maxFavorableR'), literal(currentR)] },
  maxAdverseR: { $min: [storedNumber('maxAdverseR'), literal(currentR)] },
  peakUnrealizedPnl: {
    $max: [storedNumber('peakUnrealizedPnl'), literal(pnl)]
  },
  troughUnrealizedPnl: {
    $min: [storedNumber('troughUnrealizedPnl'), literal(pnl)]
  }
});

const givebackStage = (): Record<string, unknown> => ({
  $set: {
    givebackR: {
      $max: [
        0,
        { $subtract: [storedNumber('maxFavorableR'), storedNumber('currentR')] }
      ]
    }
  }
});

/**
 * Build one MongoDB aggregation update for a broker mark.
 *
 * Path extrema are merged independently of event order.  Fields representing
 * the current mark advance only with the broker observation clock.  This keeps
 * a delayed request useful for MFE/MAE without allowing it to roll current
 * position telemetry backwards.
 */
export function buildAtomicBrokerMarkPipeline(
  input: AtomicBrokerMarkUpdate
): Record<string, unknown>[] {
  const currentR = finite(input.currentR);
  const pnl = finite(input.unrealizedPnl);
  const latestMark = latestMarkExpression(input.observedAt);
  const newMinute = {
    $and: [
      latestMark,
      {
        $gt: [
          literal(input.observedMinute),
          storedDate('lastExitObservationAt')
        ]
      }
    ]
  };
  const sameMinute = {
    $and: [
      latestMark,
      { $eq: [literal(input.observedMinute), '$lastExitObservationAt'] }
    ]
  };
  const set: Record<string, unknown> = {
    ...pathExtremaStage(currentR, pnl, input.observedAt),
    currentR: { $cond: [latestMark, literal(currentR), '$currentR'] },
    lastBrokerMarkAt: {
      // Never regress the persisted clock, including the first mark after a
      // fill whose broker clock can be milliseconds behind API receipt time.
      $max: [storedDate('lastBrokerMarkAt'), literal(input.observedAt)]
    },
    barsHeld: {
      $cond: [
        newMinute,
        { $add: [storedNumber('barsHeld'), 1] },
        storedNumber('barsHeld')
      ]
    },
    lastExitObservationAt: {
      $cond: [newMinute, literal(input.observedMinute), '$lastExitObservationAt']
    },
    lastExitObservedR: {
      $cond: [newMinute, literal(currentR), '$lastExitObservedR']
    },
    exitIntervalHighR: {
      $cond: [
        newMinute,
        literal(currentR),
        {
          $cond: [
            sameMinute,
            { $max: [storedNumber('exitIntervalHighR', currentR), literal(currentR)] },
            '$exitIntervalHighR'
          ]
        }
      ]
    },
    exitIntervalLowR: {
      $cond: [
        newMinute,
        literal(currentR),
        {
          $cond: [
            sameMinute,
            { $min: [storedNumber('exitIntervalLowR', currentR), literal(currentR)] },
            '$exitIntervalLowR'
          ]
        }
      ]
    }
  };
  for (const [field, value] of safeCandidateFields(input.latestFields)) {
    set[field] = { $cond: [latestMark, literal(value), `$${field}`] };
  }
  for (const [field, value] of safeCandidateFields(input.newMinuteFields ?? {})) {
    set[field] = { $cond: [newMinute, literal(value), `$${field}`] };
  }
  return [{ $set: set }, givebackStage()];
}

/** Claim a close and fold the immutable broker result into the path in one write. */
export function buildAtomicBrokerClosePipeline(
  input: AtomicBrokerCloseUpdate
): Record<string, unknown>[] {
  const currentR = finite(input.currentR);
  const pnl = finite(input.realizedPnl);
  const set: Record<string, unknown> = {
    ...pathExtremaStage(currentR, pnl, input.closedAt),
    currentR: literal(currentR),
    lastBrokerMarkAt: {
      $max: [storedDate('lastBrokerMarkAt'), literal(input.closedAt)]
    }
  };
  for (const [field, value] of Object.entries(input.closeFields)) {
    if (!RESERVED_PATH_FIELDS.has(field) && value !== undefined) {
      set[field] = literal(value);
    }
  }
  return [{ $set: set }, givebackStage()];
}

/**
 * Pure reference merge used by focused tests and audit tooling.  It mirrors
 * the extrema/clock contract implemented by the MongoDB pipelines above.
 */
export function mergeBrokerPathExtrema(
  snapshot: BrokerPathSnapshot,
  candidate: { currentR: number; pnl: number; observedAt: Date; forceCurrent?: boolean }
): BrokerPathExtrema {
  const currentR = finite(candidate.currentR);
  const pnl = finite(candidate.pnl);
  const storedCurrentR = finite(snapshot.currentR);
  const storedHigh = finite(snapshot.maxFavorableR);
  const storedLow = finite(snapshot.maxAdverseR);
  const storedPeak = finite(snapshot.peakUnrealizedPnl);
  const storedTrough = finite(snapshot.troughUnrealizedPnl);
  const storedClock = validDate(snapshot.lastBrokerMarkAt) ?? EPOCH;
  const hasCommittedMark = validDate(snapshot.lastExitRecommendationAt) !== null;
  const isLatest = candidate.forceCurrent === true
    || !hasCommittedMark
    || candidate.observedAt.getTime() >= storedClock.getTime();
  const mergedCurrentR = isLatest ? currentR : storedCurrentR;
  const maxFavorableR = Math.max(storedHigh, currentR);
  const maxAdverseR = Math.min(storedLow, currentR);
  return {
    currentR: mergedCurrentR,
    maxFavorableR,
    maxAdverseR,
    maxFavorableAt: currentR > storedHigh
      ? new Date(candidate.observedAt)
      : validDate(snapshot.maxFavorableAt),
    maxAdverseAt: currentR < storedLow
      ? new Date(candidate.observedAt)
      : validDate(snapshot.maxAdverseAt),
    peakUnrealizedPnl: Math.max(storedPeak, pnl),
    troughUnrealizedPnl: Math.min(storedTrough, pnl),
    givebackR: Math.max(0, maxFavorableR - mergedCurrentR),
    lastBrokerMarkAt: new Date(Math.max(
      storedClock.getTime(),
      candidate.observedAt.getTime()
    ))
  };
}

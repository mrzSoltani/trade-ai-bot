type RecordDocument = Record<string, any>;

const finite = (value: unknown, fallback: number | null = null): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const record = (value: unknown): RecordDocument =>
  value && typeof value === 'object' && !Array.isArray(value) ? value as RecordDocument : {};
const values = (value: unknown): RecordDocument[] =>
  Array.isArray(value) ? value.filter((item) => item && typeof item === 'object') as RecordDocument[] : [];
const iso = (value: unknown): string | null => {
  const date = value instanceof Date ? value : new Date(String(value ?? ''));
  return Number.isFinite(date.getTime()) ? date.toISOString() : null;
};

export type DecisionJournalSources = {
  decisions: RecordDocument[];
  signals: RecordDocument[];
  orders: RecordDocument[];
  positions: RecordDocument[];
  trades: RecordDocument[];
  predictions: RecordDocument[];
};

export function normalizedDecisionCoreKey(value: unknown): string {
  return String(value ?? '')
    .trim()
    .replace(/^unified:/, '')
    .replace(/:(candidate_demo|candidate_paper|candidate_shadow|waiting)$/, '');
}

export function decisionSignalKeyCandidates(decision: RecordDocument): string[] {
  const key = String(decision.decisionKey ?? '').trim();
  const core = normalizedDecisionCoreKey(key);
  if (!core) return [];
  const stage = String(decision.executionStage ?? '');
  const stageSuffix = ['candidate_demo', 'candidate_paper', 'candidate_shadow'].includes(stage)
    ? `:${stage}`
    : '';
  return [...new Set([
    key,
    core,
    `unified:${core}`,
    `unified:${core}${stageSuffix}`,
    `unified:${core}:candidate_demo`,
    `unified:${core}:candidate_paper`,
    `unified:${core}:candidate_shadow`
  ].filter(Boolean))];
}

export function resolvedDecisionAction(
  decision: RecordDocument
): 'buy' | 'sell' | 'no_trade' | 'waiting' {
  const risk = record(decision.riskDecision);
  const raw = String(decision.action ?? risk.action ?? risk.proposedDecision ?? decision.decision ?? '');
  if (raw === 'buy' || raw === 'sell' || raw === 'waiting') return raw;
  return 'no_trade';
}

function cleanedHead(head: RecordDocument): Record<string, unknown> {
  return {
    horizonMinutes: finite(head.horizonMinutes, 0),
    modelVersion: typeof head.modelVersion === 'string' ? head.modelVersion : null,
    prediction: finite(head.prediction),
    confidence: finite(head.confidence, 0),
    pUp: finite(head.pUp, 0),
    pFlat: finite(head.pFlat, 0),
    pDown: finite(head.pDown, 0),
    status: head.status ?? 'unknown',
    detail: head.detail ?? null
  };
}

function cleanedPrediction(prediction: RecordDocument): Record<string, unknown> {
  const outcome = record(prediction.realizedOutcome);
  return {
    horizon: prediction.horizon ?? null,
    modelVersion: prediction.modelVersion ?? null,
    prediction: finite(prediction.prediction),
    probabilityUp: finite(prediction.probabilityUp, 0),
    probabilityNoTrade: finite(prediction.probabilityNoTrade, 0),
    probabilityDown: finite(prediction.probabilityDown, 0),
    feedbackStatus: outcome.status ?? 'pending',
    actualDirection: finite(outcome.actualDirection),
    correct: typeof outcome.correct === 'boolean' ? outcome.correct : null,
    rawReturn: finite(outcome.rawReturn),
    edgeReturn: finite(outcome.edgeReturn),
    directionalReturn: finite(outcome.directionalReturn),
    maturedAt: iso(outcome.maturedAt)
  };
}

function cleanSignal(signal: RecordDocument | undefined): Record<string, unknown> | null {
  if (!signal) return null;
  const lineage = record(signal.auditLineage);
  return {
    signalId: signal.signalId ?? null,
    decisionKey: signal.decisionKey ?? null,
    direction: signal.direction ?? null,
    confidence: finite(signal.confidence, 0),
    finalScore: finite(signal.finalScore, 0),
    riskStatus: signal.riskStatus ?? null,
    riskBlockReasons: Array.isArray(signal.riskBlockReasons) ? signal.riskBlockReasons : [],
    reasons: Array.isArray(signal.reason) ? signal.reason : [],
    decisionEvidenceAttached: Boolean(lineage.factorSnapshot),
    timestamp: iso(signal.timestamp)
  };
}

function cleanOrder(order: RecordDocument | undefined): Record<string, unknown> | null {
  if (!order) return null;
  const lineage = record(order.auditLineage);
  return {
    orderId: order.orderId ?? null,
    executionId: order.executionId ?? null,
    status: order.status ?? null,
    source: order.source ?? null,
    lot: finite(order.lot, 0),
    entryPrice: finite(order.entryPrice),
    stopLoss: finite(order.stopLoss),
    takeProfit: finite(order.takeProfit),
    spreadPoints: finite(order.spreadPoints),
    riskBudget: finite(order.riskBudget),
    estimatedStopRisk: finite(order.estimatedStopRisk),
    effectiveRiskReward: finite(order.effectiveRiskReward),
    brokerOrderTicket: finite(order.brokerOrderTicket),
    brokerDealTicket: finite(order.brokerDealTicket),
    blockReasons: Array.isArray(order.blockReasons) ? order.blockReasons : [],
    decisionEvidenceAttached: Boolean(lineage.factorSnapshot)
  };
}

function cleanPosition(position: RecordDocument | undefined): Record<string, unknown> | null {
  if (!position) return null;
  const lineage = record(position.auditLineage);
  return {
    positionId: position.positionId ?? null,
    status: position.status ?? null,
    brokerPositionTicket: finite(position.brokerPositionTicket),
    lot: finite(position.lot, 0),
    entryPrice: finite(position.entryPrice),
    stopLoss: finite(position.stopLoss),
    takeProfit: finite(position.takeProfit),
    unrealizedPnl: finite(position.unrealizedPnl, 0),
    decisionEvidenceAttached: Boolean(lineage.factorSnapshot),
    openedAt: iso(position.openedAt),
    closedAt: iso(position.closedAt)
  };
}

function cleanTrade(trade: RecordDocument | undefined): Record<string, unknown> | null {
  if (!trade) return null;
  const lineage = record(trade.auditLineage);
  return {
    tradeId: trade.tradeId ?? null,
    result: trade.result ?? null,
    source: trade.source ?? null,
    entryPrice: finite(trade.entryPrice),
    exitPrice: finite(trade.exitPrice),
    pnl: finite(trade.pnl, 0),
    rMultiple: finite(trade.rMultiple, 0),
    maxFavorableR: finite(trade.maxFavorableR),
    maxAdverseR: finite(trade.maxAdverseR),
    peakToExitGivebackR: finite(trade.peakToExitGivebackR),
    barsHeld: finite(trade.barsHeld),
    decisionEvidenceAttached: Boolean(lineage.factorSnapshot),
    exitReason: trade.reason ?? null,
    openedAt: iso(trade.openedAt),
    closedAt: iso(trade.closedAt)
  };
}

function executionStatus(
  signal: RecordDocument | undefined,
  order: RecordDocument | undefined,
  position: RecordDocument | undefined,
  trade: RecordDocument | undefined,
  decision: RecordDocument
): string {
  if (trade) return 'closed';
  if (position?.status === 'open') return 'open';
  if (order?.status) return String(order.status);
  if (signal?.riskStatus === 'blocked') return 'blocked';
  const snapshot = record(decision.executionSnapshot);
  return String(snapshot.status ?? 'not_attempted');
}

export function buildDecisionJournalEntries(
  sources: DecisionJournalSources
): Record<string, unknown>[] {
  const signalsByCore = new Map<string, RecordDocument>();
  for (const signal of sources.signals) {
    const core = normalizedDecisionCoreKey(signal.decisionKey);
    if (core && !signalsByCore.has(core)) signalsByCore.set(core, signal);
  }
  const orderBySignal = new Map(sources.orders.map((item) => [String(item.signalId ?? ''), item]));
  const positionBySignal = new Map(sources.positions.map((item) => [String(item.signalId ?? ''), item]));
  const tradeBySignal = new Map(sources.trades.map((item) => [String(item.signalId ?? ''), item]));
  // Index once by the exact point-in-time decision identity. The previous
  // implementation scanned every prediction for every decision and repeatedly
  // parsed timestamps (O(decisions * predictions)), blocking the API event
  // loop for tens of seconds. Arrays preserve source order, so the subsequent
  // stable horizon sort keeps output semantics unchanged.
  const predictionsByDecisionHead = new Map<string, Array<{
    prediction: RecordDocument;
    sourceIndex: number;
  }>>();
  for (const [sourceIndex, prediction] of sources.predictions.entries()) {
    const timestamp = iso(prediction.timestamp);
    const key = JSON.stringify([
      String(prediction.symbol ?? ''),
      timestamp,
      String(prediction.modelVersion ?? '')
    ]);
    const matches = predictionsByDecisionHead.get(key) ?? [];
    matches.push({ prediction, sourceIndex });
    predictionsByDecisionHead.set(key, matches);
  }

  return sources.decisions.map((decision) => {
    const action = resolvedDecisionAction(decision);
    const core = normalizedDecisionCoreKey(decision.decisionKey);
    const signal = signalsByCore.get(core);
    const signalId = String(signal?.signalId ?? decision.signalId ?? '');
    const order = signalId ? orderBySignal.get(signalId) : undefined;
    const position = signalId ? positionBySignal.get(signalId) : undefined;
    const trade = signalId ? tradeBySignal.get(signalId) : undefined;
    const heads = values(decision.heads);
    const headModelVersions = new Set(heads.map((head) => String(head.modelVersion ?? '')).filter(Boolean));
    const timestamp = iso(decision.timestamp);
    const predictions = [...headModelVersions]
      .flatMap((modelVersion) => predictionsByDecisionHead.get(JSON.stringify([
        String(decision.symbol ?? ''),
        timestamp,
        modelVersion
      ])) ?? [])
      .sort((left, right) =>
        (
          Number.parseInt(String(left.prediction.horizon ?? '0'), 10)
          - Number.parseInt(String(right.prediction.horizon ?? '0'), 10)
        ) || left.sourceIndex - right.sourceIndex
      )
      .map(({ prediction }) => cleanedPrediction(prediction));
    const fiveMinute = predictions.find((item) => item.horizon === '5m') ?? null;
    const actualDirection = fiveMinute ? finite(fiveMinute.actualDirection) : null;
    const factorSnapshot = record(decision.attribution);
    const risk = record(decision.riskDecision);
    const dominantDirection = decision.dominantDirection
      ?? factorSnapshot.direction
      ?? (action === 'sell' ? 'sell' : 'buy');
    const preferredDirectionValue = dominantDirection === 'sell' ? -1 : 1;
    const rawReturn = fiveMinute ? finite(fiveMinute.rawReturn) : null;
    const edgeReturn = fiveMinute ? finite(fiveMinute.edgeReturn, 0) : 0;
    const noTradeFeedback = action === 'no_trade' && actualDirection !== null
      ? {
          status: fiveMinute?.feedbackStatus,
          protectedFromNoise: actualDirection === 0,
          missedDirectionalMove: actualDirection !== 0,
          preferredDirectionCorrect: actualDirection === preferredDirectionValue,
          preferredDirectionalReturn: rawReturn === null
            ? null
            : (preferredDirectionValue * rawReturn) - (edgeReturn ?? 0),
          actualDirection,
          rawReturn,
          edgeReturn
        }
      : null;
    const directionalFeedback = (action === 'buy' || action === 'sell') && actualDirection !== null
      ? {
          status: fiveMinute?.feedbackStatus,
          correct: actualDirection === (action === 'buy' ? 1 : -1),
          actualDirection,
          rawReturn: fiveMinute?.rawReturn ?? null,
          edgeReturn: fiveMinute?.edgeReturn ?? null
      }
      : null;
    return {
      decisionId: decision.decisionId ?? decision.decisionKey,
      decisionKey: decision.decisionKey,
      schemaVersion: decision.decisionSchemaVersion ?? 'legacy-unified-decision',
      symbol: decision.symbol,
      timestamp,
      bundleId: decision.bundleId ?? null,
      lane: decision.executionStage ?? null,
      action,
      dominantDirection,
      confidence: finite(decision.confidence, 0),
      edgeR: finite(decision.edgeR, 0),
      directionalMass: finite(decision.directionalMass),
      conditionalConfidence: finite(decision.conditionalConfidence),
      probabilities: {
        buy: finite(record(decision.marketSnapshot).buyProbability),
        flat: finite(record(decision.marketSnapshot).flatProbability),
        sell: finite(record(decision.marketSnapshot).sellProbability)
      },
      heads: heads.map(cleanedHead),
      factorSnapshot,
      gateChecks: values(decision.gateChecks),
      gatePassed: risk.decisionGatePassed === true || (
        values(decision.gateChecks).length > 0
        && values(decision.gateChecks).every((gate) => gate.passed === true)
      ),
      blockingReasons: Array.isArray(risk.blockingReasons)
        ? risk.blockingReasons
        : Array.isArray(decision.reasons) ? decision.reasons : [],
      reasons: Array.isArray(decision.reasons) ? decision.reasons : [],
      marketSnapshot: record(decision.marketSnapshot),
      rlPolicyEvidence: record(decision.rlPolicyEvidence),
      featureSnapshot: {
        count: Array.isArray(decision.features) ? decision.features.length : 0,
        hash: decision.featureVectorHash ?? null,
        names: Array.isArray(decision.featureNames) ? decision.featureNames : [],
        values: Array.isArray(decision.features) ? decision.features : []
      },
      execution: {
        status: executionStatus(signal, order, position, trade, decision),
        signal: cleanSignal(signal),
        order: cleanOrder(order),
        position: cleanPosition(position),
        trade: cleanTrade(trade)
      },
      feedback: {
        heads: predictions,
        directional: directionalFeedback,
        noTrade: noTradeFeedback
      },
      contracts: {
        stateVersion: decision.stateVersion ?? null,
        labelContractVersion: decision.labelContractVersion ?? null,
        factorSnapshotVersion: factorSnapshot.schemaVersion ?? null,
        rlPolicyEvidenceVersion: record(decision.rlPolicyEvidence).schemaVersion ?? null
      }
    };
  });
}

export function summarizeDecisionJournal(
  entries: Record<string, unknown>[]
): Record<string, unknown> {
  const action = (entry: Record<string, unknown>): string => String(entry.action ?? '');
  const execution = (entry: Record<string, unknown>): RecordDocument => record(entry.execution);
  const feedback = (entry: Record<string, unknown>): RecordDocument => record(entry.feedback);
  const noTrade = entries.filter((entry) => action(entry) === 'no_trade');
  const directional = entries.filter((entry) => action(entry) === 'buy' || action(entry) === 'sell');
  const directionalLabeled = directional
    .map((entry) => record(feedback(entry).directional))
    .filter((item) => typeof item.correct === 'boolean');
  const noTradeLabeled = noTrade
    .map((entry) => record(feedback(entry).noTrade))
    .filter((item) => typeof item.protectedFromNoise === 'boolean');
  return {
    total: entries.length,
    buy: entries.filter((entry) => action(entry) === 'buy').length,
    sell: entries.filter((entry) => action(entry) === 'sell').length,
    noTrade: noTrade.length,
    waiting: entries.filter((entry) => action(entry) === 'waiting').length,
    executed: entries.filter((entry) => ['filled', 'open', 'closed'].includes(String(execution(entry).status ?? ''))).length,
    closed: entries.filter((entry) => execution(entry).status === 'closed').length,
    blocked: entries.filter((entry) => execution(entry).status === 'blocked').length,
    feedbackMatured: directionalLabeled.length + noTradeLabeled.length,
    directionalFeedbackSamples: directionalLabeled.length,
    directionalHitRate: directionalLabeled.length
      ? directionalLabeled.filter((item) => item.correct === true).length / directionalLabeled.length
      : null,
    noTradeFeedbackSamples: noTradeLabeled.length,
    noTradePreferredSideHitRate: noTradeLabeled.length
      ? noTradeLabeled.filter((item) => item.preferredDirectionCorrect === true).length / noTradeLabeled.length
      : null,
    noTradeNoiseProtectionRate: noTradeLabeled.length
      ? noTradeLabeled.filter((item) => item.protectedFromNoise === true).length / noTradeLabeled.length
      : null,
    noTradeMissedMoveRate: noTradeLabeled.length
      ? noTradeLabeled.filter((item) => item.missedDirectionalMove === true).length / noTradeLabeled.length
      : null
  };
}

export function enrichTradeWithDecisionSnapshot(
  trade: RecordDocument,
  signal: RecordDocument | undefined,
  decision: RecordDocument | undefined
): RecordDocument {
  const tradeLineage = record(trade.auditLineage);
  const signalLineage = record(signal?.auditLineage);
  const factorSnapshot = tradeLineage.factorSnapshot
    ?? signalLineage.factorSnapshot
    ?? decision?.attribution;
  if (!factorSnapshot) return trade;
  return {
    ...trade,
    auditLineage: {
      ...signalLineage,
      ...tradeLineage,
      decisionKey: signal?.decisionKey ?? decision?.decisionKey ?? tradeLineage.decisionKey,
      factorSnapshot
    }
  };
}
